"""
fix_11_mcp_recalibrar_v32.py

1. Excluye INTEL|CORE_I5_6500T del ROI FINAL (mezcla componente/sistema)
2. Recalibra Mondrian Conformal Prediction con residuos de modelos v32
   usando VAL como conjunto de calibración (correcto: no toca TEST)
3. Calcula cobertura en TEST con alpha=0.05

Mondrian CP por estrato de precio:
  S1: precio < S/300
  S2: S/300 – S/800
  S3: S/800 – S/2,000
  S4: S/2,000 – S/5,000
  S5: precio > S/5,000
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import json
import pickle
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

FEATURES_DIR = Path("data/features_v2")
MODELS_DIR   = Path("models/v32")
RESULTS_DIR  = Path("results")
MCP_DIR      = Path("models/mcp_v32")
MCP_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05   # nivel de significancia → cobertura objetivo ≥ 95%

# Estratos Mondrian por precio de venta (S/.)
ESTRATOS = {
    "S1": (0,     300),
    "S2": (300,   800),
    "S3": (800,   2000),
    "S4": (2000,  5000),
    "S5": (5000,  np.inf),
}

FEATS = [
    'price_usd_clean', 'discount_pct', 'rating', 'reviews_count',
    'mes', 'dia_semana', 'semana_anio', 'es_fin_de_mes', 'hora_dia',
    'ma7', 'ma30', 'vol30', 'cambio_7obs',
    'pct_desde_max_hist', 'pct_desde_min_hist',
    'brand_enc', 'source_enc', 'series_enc',
]

SOURCES_LOCAL = ['falabella_pe', 'falabella', 'coolbox_pe',
                 'hiraoka_pe', 'ripley_pe', 'linio_pe']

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

import re

def extract_brand(title):
    t = " " + str(title).lower() + " "
    for k, v in sorted(BRANDS_MAP.items(), key=lambda x: -len(x[0])):
        if k in t: return v
    return "Unknown"

def extract_hw_category(title, category=""):
    t = (str(title) + " " + str(category)).lower()
    rules = [
        ("gpu",["rtx ","gtx "," rx ","radeon","geforce","tarjeta de video"]),
        ("cpu",["core i3","core i5","core i7","core i9","ryzen 3","ryzen 5",
                "ryzen 7","ryzen 9","xeon","procesador"," cpu "]),
        ("ram",["ddr4","ddr5","lpddr"," ram ","memoria ram","dimm","sodimm"]),
        ("ssd",[" ssd","nvme","m.2","solid state"]),
        ("hdd",["disco duro","hard drive"," hdd","7200rpm","5400rpm"]),
        ("laptop",["laptop","notebook","thinkpad","ideapad","macbook",
                   "pavilion","inspiron","vivobook","zenbook"]),
        ("monitor",["monitor","pantalla"," hz","ips panel","4k uhd",
                    "1080p","1440p","gaming display"]),
        ("motherboard",["motherboard","placa madre","mainboard","socket lga",
                        "socket am4","socket am5","z790","b650","x670"]),
        ("psu",["fuente de poder","power supply"," psu","80 plus",
                "modular","650w","750w","850w","1000w"]),
    ]
    for cat, kws in rules:
        if any(kw in t for kw in kws): return cat
    return "other"

def label_encode_col(tr_col, va_col, te_col):
    all_vals = sorted(set(tr_col.fillna("UNK").astype(str).unique()))
    mp = {v: i for i, v in enumerate(all_vals)}
    unk = len(mp)
    enc = lambda s: s.fillna("UNK").astype(str).map(lambda x: mp.get(x, unk))
    return enc(tr_col).astype(int), enc(va_col).astype(int), enc(te_col).astype(int)

def get_estrato(precio):
    for nombre, (lo, hi) in ESTRATOS.items():
        if lo <= precio < hi:
            return nombre
    return "S5"

# ════════════════════════════════════════════════════════
# PASO 1: Excluir i5-6500T del ROI FINAL
# ════════════════════════════════════════════════════════
print("=" * 60)
print("PASO 1: Excluir i5-6500T del ROI FINAL")
print("=" * 60)

roi = pd.read_parquet(RESULTS_DIR / "roi_por_sku_FINAL.parquet")
print(f"  SKUs antes: {len(roi)}")

# Excluir i5-6500T: mezcla CPU solo (S/280) + PC completa (S/1,300-1,500)
excluir = ["INTEL|CORE_I5_6500T|CPU"]
roi_final = roi[~roi['sku_key'].isin(excluir)].copy()
print(f"  Excluidos: {excluir}")
print(f"  SKUs finales: {len(roi_final)}")
print(f"  ROI mediano: {roi_final['roi_pred_pct'].median():.1f}%")

roi_final.to_parquet(RESULTS_DIR / "roi_por_sku_FINAL_v2.parquet", index=False)
roi_final.to_csv(RESULTS_DIR / "roi_por_sku_FINAL_v2.csv", index=False)
print(f"  ✅ Guardado: roi_por_sku_FINAL_v2.parquet ({len(roi_final)} SKUs)")

# ════════════════════════════════════════════════════════
# PASO 2: Cargar datos y modelos v32
# ════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PASO 2: Cargar datos y modelos v32 para MCP")
print("=" * 60)

print("  Cargando features_v2...")
df_va = pd.read_parquet(FEATURES_DIR / "val_fe.parquet")
df_te = pd.read_parquet(FEATURES_DIR / "test_fe.parquet")
df_tr = pd.read_parquet(FEATURES_DIR / "train_fe.parquet")
print(f"  VAL={len(df_va):,}  TEST={len(df_te):,}")

# Añadir price_usd_clean
TC = 3.75
for df in [df_tr, df_va, df_te]:
    if 'price_usd' in df.columns:
        p_usd = pd.to_numeric(df['price_usd'], errors='coerce')
        df['price_usd_clean'] = p_usd.fillna(df['price_pen'] / TC)
    else:
        df['price_usd_clean'] = df['price_pen'] / TC

# Añadir hw_cat
for df in [df_tr, df_va, df_te]:
    titles = df['title'].fillna("").astype(str)
    cat_col = next((c for c in ['hw_type','category'] if c in df.columns), None)
    cats = df[cat_col].fillna("") if cat_col else pd.Series([""] * len(df), index=df.index)
    df['hw_cat'] = [extract_hw_category(t, str(c)) for t, c in zip(titles, cats)]
    df['brand_parsed'] = [extract_brand(t) for t in titles]

# Encodings
for col, nc in [('brand_parsed','brand_enc'),('source','source_enc'),('hw_cat','hw_cat_enc')]:
    if col in df_tr.columns:
        a, b, c = label_encode_col(df_tr[col], df_va[col], df_te[col])
        df_tr[nc]=a; df_va[nc]=b; df_te[nc]=c

# series_enc — si no existe, crear dummy
if 'series_enc' not in df_va.columns:
    df_tr['series_enc'] = 0
    df_va['series_enc'] = 0
    df_te['series_enc'] = 0

# Filtrar fuentes locales para precio de venta
df_va_local = df_va[df_va['source'].isin(SOURCES_LOCAL)].copy()
df_te_local = df_te[df_te['source'].isin(SOURCES_LOCAL)].copy()

print(f"  VAL local={len(df_va_local):,}  TEST local={len(df_te_local):,}")

# ════════════════════════════════════════════════════════
# PASO 3: Calcular residuos en VAL (calibración)
# ════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PASO 3: Calcular residuos en VAL (calibración MCP)")
print("=" * 60)

HW_CATS = ['gpu','cpu','ram','ssd','monitor','laptop','motherboard','psu']

residuos_cal = []   # para calibración (VAL)
residuos_test = []  # para evaluación (TEST)

for hw_cat in HW_CATS:
    model_path = MODELS_DIR / f"lgbm_v32_{hw_cat}_venta.txt"
    if not model_path.exists():
        print(f"  [{hw_cat}] modelo venta no encontrado — skip")
        continue
    
    model = lgb.Booster(model_file=str(model_path))
    
    # VAL
    va_cat = df_va_local[df_va_local['hw_cat'] == hw_cat].copy()
    if len(va_cat) < 50:
        print(f"  [{hw_cat}] VAL insuficiente ({len(va_cat)}) — skip")
        continue
    
    feats_ok = [f for f in FEATS if f in va_cat.columns]
    X_va = va_cat[feats_ok].fillna(0)
    y_va = va_cat['price_pen'].values
    pred_va = np.maximum(model.predict(X_va), 1)
    
    # Residuo absoluto normalizado (score conformal)
    score_va = np.abs(y_va - pred_va) / np.maximum(y_va, 1)
    
    # Estrato Mondrian
    estrato_va = [get_estrato(p) for p in y_va]
    
    for i in range(len(va_cat)):
        residuos_cal.append({
            'hw_cat': hw_cat,
            'estrato': estrato_va[i],
            'score': score_va[i],
            'y_real': y_va[i],
            'y_pred': pred_va[i],
        })
    
    # TEST
    te_cat = df_te_local[df_te_local['hw_cat'] == hw_cat].copy()
    if len(te_cat) < 10:
        continue
    
    X_te = te_cat[[f for f in FEATS if f in te_cat.columns]].fillna(0)
    y_te = te_cat['price_pen'].values
    pred_te = np.maximum(model.predict(X_te), 1)
    score_te = np.abs(y_te - pred_te) / np.maximum(y_te, 1)
    estrato_te = [get_estrato(p) for p in y_te]
    
    for i in range(len(te_cat)):
        residuos_test.append({
            'hw_cat': hw_cat,
            'estrato': estrato_te[i],
            'score': score_te[i],
            'y_real': y_te[i],
            'y_pred': pred_te[i],
        })
    
    print(f"  [{hw_cat}] cal={len(va_cat):,}  test={len(te_cat):,}  "
          f"MAPE_cal={np.mean(score_va)*100:.1f}%  "
          f"MAPE_test={np.mean(score_te)*100:.1f}%")

df_cal  = pd.DataFrame(residuos_cal)
df_test_res = pd.DataFrame(residuos_test)
print(f"\n  Total calibración: {len(df_cal):,} residuos")
print(f"  Total test:        {len(df_test_res):,} residuos")

# ════════════════════════════════════════════════════════
# PASO 4: Calibrar quantiles Mondrian por (hw_cat, estrato)
# ════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PASO 4: Calibrar quantiles Mondrian")
print("=" * 60)

mondrian_q = {}   # {(hw_cat, estrato): q_hat}

for (hw_cat, estrato), grp in df_cal.groupby(['hw_cat','estrato']):
    scores = grp['score'].values
    n = len(scores)
    # Quantil conformal: ceil((n+1)(1-alpha)) / n
    q_level = np.ceil((n + 1) * (1 - ALPHA)) / n
    q_level = min(q_level, 1.0)
    q_hat = float(np.quantile(scores, q_level))
    mondrian_q[(hw_cat, estrato)] = {
        'q_hat': q_hat,
        'n_cal': n,
        'q_level': round(q_level, 4),
        'score_median': float(np.median(scores)),
    }
    print(f"  [{hw_cat}/{estrato}] n={n:>6,}  q_hat={q_hat:.4f}  "
          f"→ intervalo ±{q_hat*100:.1f}%")

# ════════════════════════════════════════════════════════
# PASO 5: Evaluar cobertura en TEST
# ════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PASO 5: Cobertura en TEST (alpha=0.05, objetivo ≥ 95%)")
print("=" * 60)

cobertura_global = []
cobertura_por_cat = {}

for (hw_cat, estrato), grp in df_test_res.groupby(['hw_cat','estrato']):
    key = (hw_cat, estrato)
    if key not in mondrian_q:
        # Fallback: usar estrato global de esa categoría
        cat_keys = [k for k in mondrian_q if k[0] == hw_cat]
        if not cat_keys:
            continue
        q_hat = max(mondrian_q[k]['q_hat'] for k in cat_keys)
    else:
        q_hat = mondrian_q[key]['q_hat']
    
    scores = grp['score'].values
    cubiertos = (scores <= q_hat).sum()
    cobertura = cubiertos / len(scores)
    
    cobertura_global.extend(scores <= q_hat)
    
    if hw_cat not in cobertura_por_cat:
        cobertura_por_cat[hw_cat] = {'cubiertos': 0, 'total': 0}
    cobertura_por_cat[hw_cat]['cubiertos'] += cubiertos
    cobertura_por_cat[hw_cat]['total']     += len(scores)
    
    status = "✅" if cobertura >= 0.95 else "⚠️ "
    print(f"  {status} [{hw_cat}/{estrato}] n={len(scores):>6,}  "
          f"cobertura={cobertura*100:.2f}%  q_hat={q_hat:.4f}")

cob_global = np.mean(cobertura_global) if cobertura_global else 0
print(f"\n  ══ COBERTURA GLOBAL TEST: {cob_global*100:.4f}% ══")
print(f"  Objetivo: ≥ 95.00%  →  {'✅ CUMPLE' if cob_global >= 0.95 else '❌ NO CUMPLE'}")

print(f"\n  Por categoría:")
for cat, d in sorted(cobertura_por_cat.items()):
    cob = d['cubiertos'] / d['total']
    status = "✅" if cob >= 0.95 else "⚠️ "
    print(f"  {status} {cat:<15} {cob*100:.2f}%  (n={d['total']:,})")

# ════════════════════════════════════════════════════════
# PASO 6: Calcular MAPE e intervalos representativos
# ════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PASO 6: Métricas de intervalo")
print("=" * 60)

mape_global = float(np.mean(df_test_res['score']) * 100)

# Ancho medio de intervalo por estrato
print(f"  MAPE global TEST: {mape_global:.4f}%")
print(f"\n  Ancho medio de intervalo [ŷ·(1-q), ŷ·(1+q)] por estrato:")

for estrato, (lo, hi) in ESTRATOS.items():
    precio_rep = (lo + min(hi, 5000)) / 2
    # Quantil promedio para ese estrato
    qs = [mondrian_q[(cat, estrato)]['q_hat']
          for cat in HW_CATS
          if (cat, estrato) in mondrian_q]
    if not qs:
        continue
    q_med = np.median(qs)
    ancho = 2 * q_med * precio_rep
    print(f"    {estrato} (precio rep. S/{precio_rep:.0f}): "
          f"±{q_med*100:.1f}%  →  intervalo ≈ S/{ancho:.0f}")

# ════════════════════════════════════════════════════════
# PASO 7: Guardar
# ════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PASO 7: Guardando artefactos MCP v32")
print("=" * 60)

# Guardar quantiles como JSON (serializable)
mondrian_q_json = {
    f"{cat}|{est}": v
    for (cat, est), v in mondrian_q.items()
}

with open(MCP_DIR / "mondrian_q_v32.json", "w") as f:
    json.dump(mondrian_q_json, f, indent=2)

# Guardar como pkl para uso en producción
with open(MCP_DIR / "mondrian_q_v32.pkl", "wb") as f:
    pickle.dump(mondrian_q, f)

# Reporte completo
reporte_mcp = {
    "version": "mcp_v32",
    "timestamp": datetime.now().isoformat(),
    "descripcion": "Mondrian CP calibrado con VAL (oct16-nov15), evaluado en TEST (nov16-dic10)",
    "alpha": ALPHA,
    "objetivo_cobertura": 1 - ALPHA,
    "modelos_base": "LightGBM v32 por hw_category",
    "score_function": "|y - ŷ| / max(y, 1)  (error relativo absoluto)",
    "estratos_mondrian": {k: list(v) for k, v in ESTRATOS.items()
                          if v[1] != np.inf},
    "n_calibracion": len(df_cal),
    "n_test": len(df_test_res),
    "cobertura_global_test": round(float(cob_global), 6),
    "cumple_objetivo": bool(cob_global >= 0.95),
    "mape_test": round(mape_global, 4),
    "cobertura_por_categoria": {
        cat: round(d['cubiertos'] / d['total'], 6)
        for cat, d in cobertura_por_cat.items()
    },
    "quantiles_mondrian": mondrian_q_json,
    "roi_final": {
        "n_skus": int(len(roi_final)),
        "roi_mediano": float(roi_final['roi_pred_pct'].median()),
        "skus_excluidos_paso1": excluir,
    }
}

with open(RESULTS_DIR / "reporte_mcp_v32.json", "w", encoding="utf-8") as f:
    json.dump(reporte_mcp, f, indent=2, ensure_ascii=False, default=float)

print(f"  ✅ models/mcp_v32/mondrian_q_v32.json")
print(f"  ✅ models/mcp_v32/mondrian_q_v32.pkl")
print(f"  ✅ results/reporte_mcp_v32.json")
print(f"  ✅ results/roi_por_sku_FINAL_v2.parquet  ({len(roi_final)} SKUs)")
print("\n" + "=" * 60)
print(f"RESUMEN FINAL")
print(f"  ROI FINAL: {len(roi_final)} SKUs | mediana={roi_final['roi_pred_pct'].median():.1f}%")
print(f"  MCP cobertura TEST: {cob_global*100:.4f}%  "
      f"({'✅ ≥95%' if cob_global >= 0.95 else '❌ <95%'})")
print(f"  MAPE TEST: {mape_global:.4f}%")
print("=" * 60)