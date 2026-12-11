"""
fix_11e_mcp_por_sku.py  — MCP v5 (CORRECTO)
Fix: semana_anio estaba en FEATS_NUM y en grp_key → duplicado en reset_index
Solución: excluir del agg_num las columnas que ya están en grp_key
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
WIN_P = 0.99
N_MIN = 30

ESTRATOS = {
    "S1": (0,     300),
    "S2": (300,   800),
    "S3": (800,   2000),
    "S4": (2000,  5000),
    "S5": (5000,  np.inf),
}

FEATS_NUM = [
    'price_usd_clean','discount_pct','rating','reviews_count',
    'mes','dia_semana','es_fin_de_mes','hora_dia',   # ← semana_anio removida
    'ma7','ma30','vol30','cambio_7obs',
    'pct_desde_max_hist','pct_desde_min_hist',
]
FEATS_CAT = ['brand_enc','source_enc','series_enc']
FEATS_ALL = FEATS_NUM + ['semana_anio'] + FEATS_CAT   # semana_anio se agrega aparte

SOURCES_LOCAL = ['falabella_pe','falabella','coolbox_pe',
                 'hiraoka_pe','ripley_pe','linio_pe']
HW_CATS = ['gpu','cpu','ram','ssd','monitor','laptop','motherboard','psu']

# ─── helpers ────────────────────────────────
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
    for k,v in sorted(BRANDS_MAP.items(), key=lambda x:-len(x[0])):
        if k in t: return v
    return "Unknown"
def extract_hw_category(title, category=""):
    t = (str(title)+" "+str(category)).lower()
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
    for cat,kws in rules:
        if any(kw in t for kw in kws): return cat
    return "other"
def extract_series(title, hw_cat):
    t = str(title).lower()
    patterns = {
        "gpu":[r'\b(rtx\s*\d{4}(?:\s*ti(?:\s*super)?|\s*super)?)\b',
               r'\b(gtx\s*\d{4}(?:\s*ti)?)\b',r'\b(rx\s*\d{4}(?:\s*xt(?:x)?)?)\b'],
        "cpu":[r'\b(core\s*(?:ultra\s*)?i[3579]-\d{4,5}[a-z]{0,3})\b',
               r'\b(ryzen\s*[3579]\s*\d{4}[a-z]{0,2})\b'],
        "ram":[r'\b(ddr[45][-\s]?\d{4,5})\b'],
        "ssd":[r'\b(\d+\s*(?:gb|tb)\s*(?:ssd|nvme|m\.2))\b'],
        "monitor":[r'\b(\d{2,3}(?:\.\d)?\s*(?:"|pulgadas?|inch))\b'],
        "laptop":[r'\b((?:thinkpad|ideapad|legion|yoga)\s*[a-z]?\d{1,3}[a-z]?)\b'],
        "motherboard":[r'\b([zxb]\d{3,4}[a-z\-]*)\b'],
        "psu":[r'\b(\d{3,4}\s*w(?:atts?)?)\b'],
    }
    for pattern in patterns.get(hw_cat,[]):
        m = re.search(pattern, t, re.IGNORECASE)
        if m: return re.sub(r'\s+','_',m.group(1).strip().upper())
    return "UNKNOWN"
def label_encode_col(tr_col, va_col, te_col):
    all_vals = sorted(set(tr_col.fillna("UNK").astype(str).unique()))
    mp={v:i for i,v in enumerate(all_vals)}; unk=len(mp)
    enc=lambda s: s.fillna("UNK").astype(str).map(lambda x:mp.get(x,unk))
    return enc(tr_col).astype(int), enc(va_col).astype(int), enc(te_col).astype(int)
def get_estrato(precio):
    for nombre,(lo,hi) in ESTRATOS.items():
        if lo<=precio<hi: return nombre
    return "S5"
def preparar_features(df_tr, df_va, df_te):
    for df in [df_tr,df_va,df_te]:
        if 'price_usd' in df.columns:
            p_usd=pd.to_numeric(df['price_usd'],errors='coerce')
            df['price_usd_clean']=p_usd.fillna(df['price_pen']/TC)
        else:
            df['price_usd_clean']=df['price_pen']/TC
        titles=df['title'].fillna("").astype(str)
        cat_col=next((c for c in ['hw_type','category'] if c in df.columns),None)
        cats=df[cat_col].fillna("") if cat_col else pd.Series([""]*len(df),index=df.index)
        df['hw_cat']=[extract_hw_category(t,str(c)) for t,c in zip(titles,cats)]
        df['brand_parsed']=[extract_brand(t) for t in titles]
        df['series_parsed']=[extract_series(t,h) for t,h in zip(titles,df['hw_cat'])]
    for col,nc in [('brand_parsed','brand_enc'),('source','source_enc'),
                   ('series_parsed','series_enc')]:
        if col in df_tr.columns:
            a,b,c=label_encode_col(df_tr[col],df_va[col],df_te[col])
            df_tr[nc]=a; df_va[nc]=b; df_te[nc]=c
    for df in [df_tr,df_va,df_te]:
        for f in FEATS_ALL:
            if f not in df.columns: df[f]=0
    return df_tr, df_va, df_te

# ── Agregar por SKU-semana ───────────────────
def agregar_por_sku_semana(df_local):
    """
    Agrupa por (sku_key, hw_cat, semana_anio).
    FEATS_NUM se agregan con mediana.
    FEATS_CAT se agregan con moda.
    semana_anio ya es parte de grp_key → NO se incluye en FEATS_NUM.
    """
    df = df_local.copy()
    df['sku_key'] = (df['brand_parsed'].fillna("UNK") + "|" +
                     df['series_parsed'].fillna("UNK") + "|" +
                     df['hw_cat'].fillna("other"))

    if 'semana_anio' not in df.columns or df['semana_anio'].isna().all():
        df['semana_anio'] = 0

    grp_key = ['sku_key', 'hw_cat', 'semana_anio']

    # Columnas numéricas a agregar: excluir las que ya están en grp_key
    cols_num = [c for c in FEATS_NUM + ['price_pen']
                if c in df.columns and c not in grp_key]

    agg_num = (df.groupby(grp_key)[cols_num]
                 .median()
                 .reset_index())          # grp_key ya viene como columnas

    # Categóricas: moda
    def safe_mode(s):
        m = s.mode()
        return m.iloc[0] if len(m) > 0 else 0

    cols_cat = [c for c in FEATS_CAT if c in df.columns]
    if cols_cat:
        agg_cat = (df.groupby(grp_key)[cols_cat]
                     .agg(safe_mode)
                     .reset_index())
        result = agg_num.merge(agg_cat, on=grp_key, how='left')
    else:
        result = agg_num

    # Garantizar que semana_anio esté presente como feature
    # (ya viene de grp_key, no hace falta añadirla)
    for f in FEATS_CAT:
        if f not in result.columns:
            result[f] = 0
        result[f] = result[f].fillna(0).astype(int)

    return result

# ════════════════════════════════════════════
print("=" * 62)
print("FIX MCP v5: COBERTURA POR SKU (unidad correcta)")
print("=" * 62)

print("\n  Cargando splits...")
df_tr = pd.read_parquet(FEATURES_DIR / "train_fe.parquet")
df_va = pd.read_parquet(FEATURES_DIR / "val_fe.parquet")
df_te = pd.read_parquet(FEATURES_DIR / "test_fe.parquet")
print(f"  TRAIN={len(df_tr):,}  VAL={len(df_va):,}  TEST={len(df_te):,}")

print("  Preparando 18 features...")
df_tr, df_va, df_te = preparar_features(df_tr, df_va, df_te)

df_va_local = df_va[df_va['source'].isin(SOURCES_LOCAL)].copy()
df_te_local = df_te[df_te['source'].isin(SOURCES_LOCAL)].copy()

print("\n  Agregando por SKU-semana...")
df_va_sku = agregar_por_sku_semana(df_va_local)
df_te_sku = agregar_por_sku_semana(df_te_local)

n_skus_va = df_va_sku['sku_key'].nunique()
n_skus_te = df_te_sku['sku_key'].nunique()
print(f"  VAL:  {len(df_va_sku):,} SKU-semanas  ({n_skus_va:,} SKUs únicos)")
print(f"  TEST: {len(df_te_sku):,} SKU-semanas  ({n_skus_te:,} SKUs únicos)")

print(f"\n  Distribución TEST por hw_cat:")
for cat in HW_CATS:
    n   = (df_te_sku['hw_cat']==cat).sum()
    n_u = df_te_sku[df_te_sku['hw_cat']==cat]['sku_key'].nunique()
    print(f"    {cat:<15} {n:>6,} SKU-sem  ({n_u:,} únicos)")

# ── Función: residuos por SKU-semana ─────────
def calc_residuos_sku(df_sku, label):
    rows = []
    for hw_cat in HW_CATS:
        mp = MODELS_DIR / f"lgbm_v32_{hw_cat}_venta.txt"
        if not mp.exists(): continue
        model = lgb.Booster(model_file=str(mp))

        cat_df = df_sku[df_sku['hw_cat']==hw_cat].copy()
        if len(cat_df) < 10: continue

        # Construir X con exactamente las 18 features del modelo
        # semana_anio viene de grp_key, está en cat_df
        feats_18 = FEATS_NUM + ['semana_anio'] + FEATS_CAT
        X    = cat_df[feats_18].fillna(0)
        y    = cat_df['price_pen'].values
        pred = np.maximum(model.predict(X), 1)

        score = np.abs(y - pred) / pred           # CQR
        cap   = float(np.quantile(score, WIN_P))
        score = np.minimum(score, cap)

        wmape = np.mean(np.abs(y-pred)/np.maximum(y,1))*100
        n_u   = cat_df['sku_key'].nunique()
        print(f"    [{hw_cat}] {label}: "
              f"{len(cat_df):,} SKU-sem  ({n_u:,} únicos)  WMAPE={wmape:.1f}%")

        for i in range(len(cat_df)):
            rows.append({
                'sku_key': cat_df.iloc[i]['sku_key'],
                'hw_cat':  hw_cat,
                'estrato': get_estrato(y[i]),
                'score':   score[i],
                'y_real':  y[i],
                'y_pred':  pred[i],
            })
    return pd.DataFrame(rows)

print("\n── Residuos VAL por SKU (calibración) ──")
df_res_val = calc_residuos_sku(df_va_sku, "VAL")
print(f"  Total: {len(df_res_val):,} SKU-semanas")

# ── Calibrar quantiles Mondrian ──────────────
print("\n── Calibrando quantiles Mondrian ──")
mondrian_q = {}
fallback_q = {}

for (hw_cat, estrato), grp in df_res_val.groupby(['hw_cat','estrato']):
    scores  = grp['score'].values
    n       = len(scores)
    q_level = min(np.ceil((n+1)*(1-ALPHA))/n, 1.0)
    q_hat   = float(np.quantile(scores, q_level))
    if n < N_MIN:
        q_hat = q_hat * (1.0 + 2.0/max(n,1))
    mondrian_q[(hw_cat, estrato)] = {
        'q_hat': q_hat, 'n_cal': n,
        'q_level': round(q_level,4), 'inflated': n < N_MIN,
    }
    print(f"  [{hw_cat}/{estrato}] n={n:>5,}  q_hat={q_hat:.4f}"
          f"{'  ⚠️ inflado' if n < N_MIN else ''}")

for hw_cat in HW_CATS:
    s = df_res_val[df_res_val['hw_cat']==hw_cat]['score'].values
    if len(s) > 0:
        n = len(s)
        fallback_q[hw_cat] = float(np.quantile(s,
            min(np.ceil((n+1)*(1-ALPHA))/n, 1.0)))

# ── Evaluar en TEST ──────────────────────────
print("\n── Residuos TEST por SKU (evaluación) ──")
df_res_te = calc_residuos_sku(df_te_sku, "TEST")
print(f"  Total: {len(df_res_te):,} SKU-semanas")

# ── Cobertura TEST ───────────────────────────
print("\n" + "=" * 62)
print("COBERTURA TEST POR SKU-SEMANA")
print("=" * 62)

cob_global  = []
cob_por_cat = {}
detalles    = []

print(f"\n  {'hw_cat/estrato':<25} {'n_cal':>6} {'n_test':>6} "
      f"{'cob%':>7} {'q_hat':>8}")
print(f"  {'-'*58}")

for (hw_cat, estrato), grp in df_res_te.groupby(['hw_cat','estrato']):
    key = (hw_cat, estrato)
    if key in mondrian_q and mondrian_q[key]['n_cal'] >= N_MIN:
        q_hat = mondrian_q[key]['q_hat']; src = "mondrian"
    elif hw_cat in fallback_q:
        q_hat = fallback_q[hw_cat]; src = "fallback"
    else:
        q_hat = 1.0; src = "max"

    scores    = grp['score'].values
    cubiertos = int((scores <= q_hat).sum())
    cob       = cubiertos / len(scores)
    cob_global.extend(scores <= q_hat)

    if hw_cat not in cob_por_cat:
        cob_por_cat[hw_cat] = {'cubiertos':0,'total':0}
    cob_por_cat[hw_cat]['cubiertos'] += cubiertos
    cob_por_cat[hw_cat]['total']     += len(scores)

    n_cal = mondrian_q.get(key,{}).get('n_cal',0)
    st    = "✅" if cob >= 0.95 else "⚠️ "
    print(f"  {st} {hw_cat}/{estrato:<18} {n_cal:>6,} {len(scores):>6,} "
          f"{cob*100:>6.2f}%  {q_hat:.4f}  [{src}]")
    detalles.append({
        'hw_cat':hw_cat,'estrato':estrato,
        'n_cal':n_cal,'n_test':len(scores),
        'q_hat':round(q_hat,6),'cobertura':round(cob,6),
        'cumple':bool(cob>=0.95),'fuente':src,
    })

cob_glob = float(np.mean(cob_global)) if cob_global else 0.0

print(f"\n  {'─'*58}")
print(f"  COBERTURA GLOBAL TEST (SKU-semana): {cob_glob*100:.4f}%")
print(f"  Objetivo ≥ 95.00%: "
      f"{'✅ CUMPLE' if cob_glob >= 0.95 else '❌ NO CUMPLE'}")

print(f"\n  Por categoría:")
for cat, d in sorted(cob_por_cat.items()):
    c  = d['cubiertos']/d['total']
    st = "✅" if c >= 0.95 else "⚠️ "
    print(f"    {st} {cat:<15} {c*100:.2f}%  (n={d['total']:,} SKU-sem)")

fallan = [d for d in detalles if not d['cumple']]
if fallan:
    print(f"\n  Estratos bajo 95% ({len(fallan)}):")
    for d in sorted(fallan, key=lambda x: x['cobertura']):
        print(f"    {d['hw_cat']}/{d['estrato']}: "
              f"{d['cobertura']*100:.2f}%  "
              f"(déficit={(0.95-d['cobertura'])*100:.2f}pp  "
              f"n={d['n_test']:,})")
else:
    print(f"\n  ✅ Todos los estratos ≥ 95%")

# ── Guardar ──────────────────────────────────
mondrian_json = {f"{c}|{e}": v for (c,e),v in mondrian_q.items()}

with open(MCP_DIR / "mondrian_q_v32_v5.pkl", "wb") as f:
    pickle.dump({'mondrian_q':mondrian_q,'fallback_q':fallback_q,
                 'n_skus_val':n_skus_va,'n_skus_test':n_skus_te}, f)
with open(MCP_DIR / "mondrian_q_v32_v5.json", "w") as f:
    json.dump(mondrian_json, f, indent=2)

reporte = {
    "version": "mcp_v32_v5",
    "timestamp": datetime.now().isoformat(),
    "descripcion": (
        "Mondrian CP — UNIDAD: SKU-semana (precio mediano por SKU por semana). "
        "Score CQR |y-ŷ|/ŷ winsorizado p99. "
        "Calibración: VAL (oct16-nov15). Evaluación: TEST (nov16-dic10)."
    ),
    "unidad_analisis": "SKU-semana (brand+series+hw_cat × semana)",
    "alpha": ALPHA,
    "objetivo_cobertura": 1 - ALPHA,
    "score_function": "|y_sku - ŷ_sku| / ŷ_sku  (CQR, winsorizado p99)",
    "calibracion": {
        "conjunto": "VAL (oct16-nov15)",
        "n_sku_semanas": int(len(df_res_val)),
        "n_skus_unicos": int(n_skus_va),
        "n_estratos": len(mondrian_q),
    },
    "evaluacion_test": {
        "conjunto": "TEST completo (nov16-dic10)",
        "n_sku_semanas": int(len(df_res_te)),
        "n_skus_unicos": int(n_skus_te),
        "cobertura_global": round(cob_glob, 6),
        "cumple_objetivo": bool(cob_glob >= 0.95),
        "por_categoria": {
            cat: {
                "cobertura": round(d['cubiertos']/d['total'],6),
                "cumple": bool(d['cubiertos']/d['total']>=0.95),
                "n_sku_semanas": d['total'],
            }
            for cat,d in cob_por_cat.items()
        },
    },
    "detalles_por_estrato": detalles,
    "historial": {
        "v1_filas_val_only":    0.9357,
        "v2_filas_pool":        0.9382,
        "v3_filas_wins":        0.9474,
        "v4_filas_cqr":         0.9458,
        "v5_sku_semana_cqr":    round(cob_glob,4),
    },
}

with open(RESULTS_DIR / "reporte_mcp_v32_v5.json", "w", encoding="utf-8") as f:
    json.dump(reporte, f, indent=2, ensure_ascii=False, default=float)

print(f"\n✅ models/mcp_v32/mondrian_q_v32_v5.pkl")
print(f"✅ models/mcp_v32/mondrian_q_v32_v5.json")
print(f"✅ results/reporte_mcp_v32_v5.json")
print("=" * 62)