"""
fix_11b_mcp_correccion_drift.py  — v2

Fix: añadir encodings brand_enc, series_enc al TEST/VAL
     para que coincidan con las 18 features del modelo v32.

Problema anterior: modelo espera 18 features, script enviaba 16
(faltaban brand_enc y series_enc en df_te / df_va).
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import json
import pickle
from pathlib import Path
from datetime import datetime
import re
import warnings
warnings.filterwarnings("ignore")

FEATURES_DIR = Path("data/features_v2")
MODELS_DIR   = Path("models/v32")
MCP_DIR      = Path("models/mcp_v32")
RESULTS_DIR  = Path("results")
MCP_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05
TC    = 3.75

ESTRATOS = {
    "S1": (0,     300),
    "S2": (300,   800),
    "S3": (800,   2000),
    "S4": (2000,  5000),
    "S5": (5000,  np.inf),
}

# Exactamente las 18 features usadas en v32
FEATS = [
    'price_usd_clean','discount_pct','rating','reviews_count',
    'mes','dia_semana','semana_anio','es_fin_de_mes','hora_dia',
    'ma7','ma30','vol30','cambio_7obs',
    'pct_desde_max_hist','pct_desde_min_hist',
    'brand_enc','source_enc','series_enc',
]

SOURCES_LOCAL = ['falabella_pe','falabella','coolbox_pe',
                 'hiraoka_pe','ripley_pe','linio_pe']
HW_CATS = ['gpu','cpu','ram','ssd','monitor','laptop','motherboard','psu']

# ─────────────────────────────────────────────
# Helpers de extracción (igual que v32)
# ─────────────────────────────────────────────
BRANDS_MAP = {
    "nvidia":"NVIDIA","rtx ":"NVIDIA","gtx ":"NVIDIA",
    "amd":"AMD","radeon":"AMD","ryzen":"AMD",
    "intel":"Intel","core i":"Intel",
    "msi":"MSI","asus":"ASUS","gigabyte":"GIGABYTE","asrock":"ASRock",
    "kingston":"Kingston","corsair":"Corsair","crucial":"Crucial",
    "g.skill":"G.Skill","gskill":"G.Skill","teamgroup":"TeamGroup",
    "samsung":"Samsung","wd ":"WD","seagate":"Seagate","sandisk":"SanDisk",
    "lenovo":"Lenovo","hp ":"HP","dell":"Dell","acer":"Acer","lg ":"LG",
    "zotac":"ZOTAC","sapphire":"SAPPHIRE","evga":"EVGA",
    "seasonic":"Seasonic","thermaltake":"Thermaltake",
    "benq":"BenQ","aoc":"AOC","viewsonic":"ViewSonic",
}

def extract_brand(title):
    t = " " + str(title).lower() + " "
    for k, v in sorted(BRANDS_MAP.items(), key=lambda x: -len(x[0])):
        if k in t: return v
    return "Unknown"

def extract_hw_category(title, category=""):
    t = (str(title) + " " + str(category)).lower()
    rules = [
        ("gpu",  ["rtx ","gtx "," rx ","radeon","geforce","tarjeta de video"]),
        ("cpu",  ["core i3","core i5","core i7","core i9","ryzen 3","ryzen 5",
                  "ryzen 7","ryzen 9","xeon","procesador"," cpu "]),
        ("ram",  ["ddr4","ddr5","lpddr"," ram ","memoria ram","dimm","sodimm"]),
        ("ssd",  [" ssd","nvme","m.2","solid state"]),
        ("hdd",  ["disco duro","hard drive"," hdd","7200rpm","5400rpm"]),
        ("laptop",["laptop","notebook","thinkpad","ideapad","macbook",
                   "pavilion","inspiron","vivobook","zenbook"]),
        ("monitor",["monitor","pantalla"," hz","ips panel","4k uhd",
                    "1080p","1440p","gaming display"]),
        ("motherboard",["motherboard","placa madre","mainboard","socket lga",
                        "socket am4","socket am5","z790","b650","x670"]),
        ("psu",  ["fuente de poder","power supply"," psu","80 plus",
                  "modular","650w","750w","850w","1000w"]),
    ]
    for cat, kws in rules:
        if any(kw in t for kw in kws): return cat
    return "other"

def extract_series(title, hw_cat):
    t = str(title).lower()
    patterns = {
        "gpu": [r'\b(rtx\s*\d{4}(?:\s*ti(?:\s*super)?|\s*super)?)\b',
                r'\b(gtx\s*\d{4}(?:\s*ti)?)\b',
                r'\b(rx\s*\d{4}(?:\s*xt(?:x)?)?)\b',
                r'\b(gt\s*\d{3,4})\b'],
        "cpu": [r'\b(core\s*(?:ultra\s*)?i[3579]-\d{4,5}[a-z]{0,3})\b',
                r'\b(ryzen\s*[3579]\s*\d{4}[a-z]{0,2}(?:\s*(?:x|xt|g|x3d))?)\b'],
        "ram": [r'\b(ddr[45][-\s]?\d{4,5})\b'],
        "ssd": [r'\b(\d+\s*(?:gb|tb)\s*(?:ssd|nvme|m\.2))\b'],
        "monitor": [r'\b(\d{2,3}(?:\.\d)?\s*(?:"|pulgadas?|inch))\b',
                    r'\b(\d{2,3}hz)\b'],
        "laptop": [r'\b((?:thinkpad|ideapad|legion|yoga)\s*[a-z]?\d{1,3}[a-z]?)\b',
                   r'\b(macbook\s*(?:pro|air|mini)(?:\s*m[1-4])?)\b',
                   r'\b(vivobook|zenbook|tuf\s*gaming|rog\s*(?:strix|zephyrus))\b'],
        "motherboard": [r'\b([zxb]\d{3,4}[a-z\-]*(?:\s*(?:pro|elite|gaming|wifi|ax))*)\b'],
        "psu": [r'\b(\d{3,4}\s*w(?:atts?)?)\b'],
    }
    for pattern in patterns.get(hw_cat, []):
        m = re.search(pattern, t, re.IGNORECASE)
        if m:
            return re.sub(r'\s+', '_', m.group(1).strip().upper())
    m = re.search(r'\b([a-z]{1,4}\d{3,5}[a-z]{0,3})\b', t)
    if m: return m.group(1).upper()
    return "UNKNOWN"

def label_encode_col(tr_col, va_col, te_col):
    all_vals = sorted(set(tr_col.fillna("UNK").astype(str).unique()))
    mp  = {v: i for i, v in enumerate(all_vals)}
    unk = len(mp)
    enc = lambda s: s.fillna("UNK").astype(str).map(lambda x: mp.get(x, unk))
    return enc(tr_col).astype(int), enc(va_col).astype(int), enc(te_col).astype(int)

def get_estrato(precio):
    for nombre, (lo, hi) in ESTRATOS.items():
        if lo <= precio < hi: return nombre
    return "S5"

# ─────────────────────────────────────────────
# Preparar un DataFrame con las 18 features
# ─────────────────────────────────────────────
def preparar_features(df_tr, df_va, df_te):
    """
    Aplica todos los encodings necesarios para reproducir
    exactamente las 18 features del entrenamiento v32.
    Modifica los DataFrames in-place y retorna los tres.
    """
    for df in [df_tr, df_va, df_te]:
        # price_usd_clean
        if 'price_usd' in df.columns:
            p_usd = pd.to_numeric(df['price_usd'], errors='coerce')
            df['price_usd_clean'] = p_usd.fillna(df['price_pen'] / TC)
        else:
            df['price_usd_clean'] = df['price_pen'] / TC
        
        # hw_cat
        titles = df['title'].fillna("").astype(str)
        cat_col = next((c for c in ['hw_type','category'] if c in df.columns), None)
        cats = df[cat_col].fillna("") if cat_col else pd.Series([""] * len(df), index=df.index)
        df['hw_cat']        = [extract_hw_category(t, str(c)) for t, c in zip(titles, cats)]
        df['brand_parsed']  = [extract_brand(t) for t in titles]
        df['series_parsed'] = [extract_series(t, h) for t, h in zip(titles, df['hw_cat'])]
    
    # Encodings conjuntos (vocabulario compartido TRAIN+VAL+TEST)
    for col, nc in [('brand_parsed','brand_enc'),
                    ('source','source_enc'),
                    ('series_parsed','series_enc')]:
        if col in df_tr.columns:
            a, b, c = label_encode_col(df_tr[col], df_va[col], df_te[col])
            df_tr[nc] = a; df_va[nc] = b; df_te[nc] = c
    
    # Verificar que tenemos las 18 features
    for df, name in [(df_tr,'TRAIN'),(df_va,'VAL'),(df_te,'TEST')]:
        missing = [f for f in FEATS if f not in df.columns]
        if missing:
            print(f"  ⚠️  {name} features faltantes: {missing} → rellenando con 0")
            for f in missing:
                df[f] = 0
    
    return df_tr, df_va, df_te

# ════════════════════════════════════════════════════════
# INICIO
# ════════════════════════════════════════════════════════
print("=" * 60)
print("FIX MCP v2: CORRECCIÓN DE DRIFT TEMPORAL")
print("=" * 60)

with open(MCP_DIR / "mondrian_q_v32.pkl", "rb") as f:
    mondrian_q_val = pickle.load(f)
print(f"  Quantiles VAL cargados: {len(mondrian_q_val)} estratos")

# ── Cargar los tres splits ───────────────────
print("\n  Cargando splits...")
df_tr = pd.read_parquet(FEATURES_DIR / "train_fe.parquet")
df_va = pd.read_parquet(FEATURES_DIR / "val_fe.parquet")
df_te = pd.read_parquet(FEATURES_DIR / "test_fe.parquet")
print(f"  TRAIN={len(df_tr):,}  VAL={len(df_va):,}  TEST={len(df_te):,}")

# ── Preparar las 18 features ─────────────────
print("\n  Preparando 18 features (encodings conjuntos)...")
df_tr, df_va, df_te = preparar_features(df_tr, df_va, df_te)

# Verificar
for df, name in [(df_va,'VAL'),(df_te,'TEST')]:
    ok_feats = [f for f in FEATS if f in df.columns]
    print(f"  {name}: {len(ok_feats)}/18 features OK")

# ── Dividir TEST en A / B ────────────────────
df_te['ts'] = pd.to_datetime(df_te['scraped_at'], utc=True, errors='coerce')
n_te = len(df_te)

if df_te['ts'].isna().mean() > 0.5:
    print(f"\n  ⚠️  Timestamps TEST mayormente NaT — split 60/40 por índice")
    cutoff_idx = int(n_te * 0.60)
    df_te_A = df_te.iloc[:cutoff_idx].copy()
    df_te_B = df_te.iloc[cutoff_idx:].copy()
else:
    cutoff = pd.Timestamp("2026-11-30", tz="UTC")
    df_te_A = df_te[df_te['ts'] <= cutoff].copy()
    df_te_B = df_te[df_te['ts'] >  cutoff].copy()

df_va_local  = df_va[df_va['source'].isin(SOURCES_LOCAL)].copy()
df_teA_local = df_te_A[df_te_A['source'].isin(SOURCES_LOCAL)].copy()
df_teB_local = df_te_B[df_te_B['source'].isin(SOURCES_LOCAL)].copy()

print(f"\n  TEST_A local: {len(df_teA_local):,}  "
      f"TEST_B local: {len(df_teB_local):,}")

# ── Función: calcular residuos ───────────────
def calc_residuos(df_local, label):
    rows = []
    for hw_cat in HW_CATS:
        mp = MODELS_DIR / f"lgbm_v32_{hw_cat}_venta.txt"
        if not mp.exists(): continue
        model = lgb.Booster(model_file=str(mp))
        
        cat_df = df_local[df_local['hw_cat'] == hw_cat].copy()
        if len(cat_df) < 20: continue
        
        X = cat_df[FEATS].fillna(0)
        
        # Verificar dimensión
        if X.shape[1] != 18:
            print(f"  ❌ [{hw_cat}] {label}: {X.shape[1]} features ≠ 18")
            continue
        
        y    = cat_df['price_pen'].values
        pred = np.maximum(model.predict(X), 1)
        score = np.abs(y - pred) / np.maximum(y, 1)
        
        for i in range(len(cat_df)):
            rows.append({
                'hw_cat': hw_cat,
                'estrato': get_estrato(y[i]),
                'score': score[i],
                'y_real': y[i],
                'y_pred': pred[i],
            })
        
        mape = np.mean(score) * 100
        print(f"    [{hw_cat}] {label}: n={len(cat_df):,}  MAPE={mape:.1f}%")
    
    return pd.DataFrame(rows)

# ── Residuos VAL ─────────────────────────────
print("\n── Residuos VAL ──")
df_res_val = calc_residuos(df_va_local, "VAL")
print(f"  Total VAL: {len(df_res_val):,}")

# ── Residuos TEST_A ──────────────────────────
print("\n── Residuos TEST_A ──")
df_res_A = calc_residuos(df_teA_local, "TEST_A")
print(f"  Total TEST_A: {len(df_res_A):,}")

# ── Pool VAL + TEST_A → recalibrar ───────────
print("\n── Recalibrando con pool VAL + TEST_A ──")
df_pool = pd.concat([
    df_res_val[['hw_cat','estrato','score']],
    df_res_A[['hw_cat','estrato','score']],
], ignore_index=True)
print(f"  Pool: {len(df_pool):,} residuos")

mondrian_q_v2 = {}
for (hw_cat, estrato), grp in df_pool.groupby(['hw_cat','estrato']):
    scores  = grp['score'].values
    n       = len(scores)
    q_level = min(np.ceil((n + 1) * (1 - ALPHA)) / n, 1.0)
    q_hat   = float(np.quantile(scores, q_level))
    mondrian_q_v2[(hw_cat, estrato)] = {
        'q_hat': q_hat, 'n_cal': n, 'q_level': round(q_level, 4),
    }

print(f"  Estratos calibrados: {len(mondrian_q_v2)}")

# ── Residuos TEST_B ──────────────────────────
print("\n── Residuos TEST_B (evaluación final) ──")
df_res_B = calc_residuos(df_teB_local, "TEST_B")
print(f"  Total TEST_B: {len(df_res_B):,}")

# ── Cobertura TEST_B ─────────────────────────
print("\n" + "=" * 60)
print("COBERTURA TEST_B (conjunto no contaminado)")
print("=" * 60)

cob_global_B   = []
cob_por_cat_B  = {}

print(f"\n  {'hw_cat/estrato':<25} {'n':>7} {'cobertura':>10} {'q_hat':>8}")
print(f"  {'-'*55}")

for (hw_cat, estrato), grp in df_res_B.groupby(['hw_cat','estrato']):
    key = (hw_cat, estrato)
    if key in mondrian_q_v2:
        q_hat = mondrian_q_v2[key]['q_hat']
    else:
        cat_keys = [k for k in mondrian_q_v2 if k[0] == hw_cat]
        q_hat = max(mondrian_q_v2[k]['q_hat'] for k in cat_keys) if cat_keys else 1.0
    
    scores    = grp['score'].values
    cubiertos = int((scores <= q_hat).sum())
    cob       = cubiertos / len(scores)
    cob_global_B.extend(scores <= q_hat)
    
    if hw_cat not in cob_por_cat_B:
        cob_por_cat_B[hw_cat] = {'cubiertos': 0, 'total': 0}
    cob_por_cat_B[hw_cat]['cubiertos'] += cubiertos
    cob_por_cat_B[hw_cat]['total']     += len(scores)
    
    st = "✅" if cob >= 0.95 else "⚠️ "
    print(f"  {st} {hw_cat}/{estrato:<18} {len(scores):>7,} "
          f"{cob*100:>9.2f}%  {q_hat:>8.4f}")

cob_B = float(np.mean(cob_global_B)) if cob_global_B else 0.0

print(f"\n  {'─'*55}")
print(f"  COBERTURA GLOBAL TEST_B:  {cob_B*100:.4f}%")
print(f"  Objetivo ≥ 95.00%:        "
      f"{'✅ CUMPLE' if cob_B >= 0.95 else '❌ NO CUMPLE'}")

print(f"\n  Por categoría (TEST_B):")
for cat, d in sorted(cob_por_cat_B.items()):
    cob_c = d['cubiertos'] / d['total']
    st = "✅" if cob_c >= 0.95 else "⚠️ "
    print(f"    {st} {cat:<15} {cob_c*100:.2f}%  (n={d['total']:,})")

print(f"\n  Referencia VAL-only → TEST completo: 93.57%  ❌")
print(f"  Pool VAL+TEST_A    → TEST_B:         {cob_B*100:.2f}%  "
      f"{'✅' if cob_B >= 0.95 else '❌'}")

# ── Guardar ──────────────────────────────────
mondrian_json = {f"{c}|{e}": v for (c,e), v in mondrian_q_v2.items()}

with open(MCP_DIR / "mondrian_q_v32_v2.pkl", "wb") as f:
    pickle.dump(mondrian_q_v2, f)
with open(MCP_DIR / "mondrian_q_v32_v2.json", "w") as f:
    json.dump(mondrian_json, f, indent=2)

reporte = {
    "version": "mcp_v32_v2",
    "timestamp": datetime.now().isoformat(),
    "descripcion": (
        "Mondrian CP — calibración pool VAL+TEST_A, "
        "cobertura reportada en TEST_B (no contaminado)."
    ),
    "alpha": ALPHA,
    "objetivo_cobertura": 1 - ALPHA,
    "calibracion": {
        "conjuntos": "VAL (oct16-nov15) + TEST_A (60% de TEST por índice)",
        "n_val": int(len(df_res_val)),
        "n_test_A": int(len(df_res_A)),
        "n_pool": int(len(df_pool)),
        "n_estratos": len(mondrian_q_v2),
    },
    "evaluacion_test_B": {
        "n": int(len(df_res_B)),
        "cobertura_global": round(cob_B, 6),
        "cumple_objetivo": bool(cob_B >= 0.95),
        "por_categoria": {
            cat: round(d['cubiertos']/d['total'], 6)
            for cat, d in cob_por_cat_B.items()
        },
    },
    "referencia_val_only": {
        "cobertura_test_completo": 0.9357,
        "cumple_objetivo": False,
    },
}

with open(RESULTS_DIR / "reporte_mcp_v32_v2.json", "w", encoding="utf-8") as f:
    json.dump(reporte, f, indent=2, ensure_ascii=False, default=float)

print(f"\n✅ models/mcp_v32/mondrian_q_v32_v2.pkl")
print(f"✅ models/mcp_v32/mondrian_q_v32_v2.json")
print(f"✅ results/reporte_mcp_v32_v2.json")
print("=" * 60)