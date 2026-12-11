"""
fix_12_roi_correcto.py

Problema: roi_por_sku_FINAL_v2 calcula ROI como margen entre fuentes
locales (compra Hiraoka vs venta Falabella) — no es dropshipping.

Corrección: separar explícitamente
  - precio_compra = mediana de fuentes INTERNACIONALES (AliExpress, Amazon)
    en USD, predicho por modelo lgbm_v32_{cat}_compra.txt
  - precio_venta  = mediana de fuentes LOCALES (Falabella, Hiraoka, etc.)
    en PEN, predicho por modelo lgbm_v32_{cat}_venta.txt

ROI = (venta_PEN - compra_USD * TC * (1+arancel)) / 
      (compra_USD * TC * (1+arancel)) * 100

SKU = brand_parsed + series_parsed + hw_cat
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from pathlib import Path
import re
import warnings
warnings.filterwarnings("ignore")

FEATURES_DIR = Path("data/features_v2")
MODELS_DIR   = Path("models/v32")
RESULTS_DIR  = Path("results")

TC       = 3.75
ARANCEL  = 0.12   # 12% arancel + costos importación estimados
N_MIN    = 5      # mínimo de observaciones por SKU

SOURCES_INTL  = ['aliexpress','amazon','ebay','newegg','amazon_us']
SOURCES_LOCAL = ['falabella_pe','falabella','coolbox_pe',
                 'hiraoka_pe','ripley_pe','linio_pe']
HW_CATS = ['gpu','cpu','ram','ssd','monitor','laptop','motherboard','psu']

FEATS = [
    'price_usd_clean','discount_pct','rating','reviews_count',
    'mes','dia_semana','semana_anio','es_fin_de_mes','hora_dia',
    'ma7','ma30','vol30','cambio_7obs',
    'pct_desde_max_hist','pct_desde_min_hist',
    'brand_enc','source_enc','series_enc',
]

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
        for f in FEATS:
            if f not in df.columns: df[f]=0
    return df_tr, df_va, df_te

# ════════════════════════════════════════════
print("=" * 62)
print("FIX 12: ROI CORRECTO (compra USD intl vs venta PEN local)")
print("=" * 62)

print("\n  Cargando splits...")
df_tr = pd.read_parquet(FEATURES_DIR / "train_fe.parquet")
df_va = pd.read_parquet(FEATURES_DIR / "val_fe.parquet")
df_te = pd.read_parquet(FEATURES_DIR / "test_fe.parquet")
print(f"  TRAIN={len(df_tr):,}  VAL={len(df_va):,}  TEST={len(df_te):,}")

print("  Preparando features...")
df_tr, df_va, df_te = preparar_features(df_tr, df_va, df_te)

# ── Separar fuentes en TEST ──────────────────
df_te_intl  = df_te[df_te['source'].isin(SOURCES_INTL)].copy()
df_te_local = df_te[df_te['source'].isin(SOURCES_LOCAL)].copy()

print(f"\n  TEST internacional: {len(df_te_intl):,} filas "
      f"(fuentes: {df_te_intl['source'].value_counts().to_dict()})")
print(f"  TEST local:         {len(df_te_local):,} filas "
      f"(fuentes: {df_te_local['source'].value_counts().to_dict()})")

if len(df_te_intl) == 0:
    print("\n  ADVERTENCIA: No hay fuentes internacionales en TEST.")
    print("  Usando TRAIN para precios de compra internacionales.")
    df_tr_intl = df_tr[df_tr['source'].isin(SOURCES_INTL)].copy()
    print(f"  TRAIN internacional: {len(df_tr_intl):,} filas")
    fuente_compra = df_tr_intl
    fuente_compra_label = "TRAIN-intl"
else:
    fuente_compra = df_te_intl
    fuente_compra_label = "TEST-intl"

# ── Construir SKU key ────────────────────────
for df in [fuente_compra, df_te_local]:
    df['sku_key'] = (df['brand_parsed'].fillna("UNK") + "|" +
                     df['series_parsed'].fillna("UNK") + "|" +
                     df['hw_cat'].fillna("other"))

# ── Predecir y agregar por SKU ───────────────
print("\n" + "=" * 62)
print("PASO 1: Precio de COMPRA (USD, fuentes internacionales)")
print("=" * 62)

compra_rows = []
for hw_cat in HW_CATS:
    mp = MODELS_DIR / f"lgbm_v32_{hw_cat}_compra.txt"
    if not mp.exists():
        print(f"  [{hw_cat}] modelo compra no encontrado — skip")
        continue
    model = lgb.Booster(model_file=str(mp))
    cat_df = fuente_compra[fuente_compra['hw_cat']==hw_cat].copy()
    if len(cat_df) < N_MIN:
        print(f"  [{hw_cat}] n={len(cat_df)} < {N_MIN} — skip")
        continue
    X    = cat_df[FEATS].fillna(0)
    pred = np.maximum(model.predict(X), 0.1)   # USD
    cat_df = cat_df.copy()
    cat_df['pred_usd'] = pred
    # Precio real: price_usd_clean (ya en USD para fuentes intl)
    cat_df['real_usd'] = cat_df['price_usd_clean']
    
    # Agregar por SKU
    agg = (cat_df.groupby('sku_key')
                 .agg(pred_compra_usd=('pred_usd','median'),
                      real_compra_usd=('real_usd','median'),
                      n_compra=('pred_usd','count'))
                 .reset_index())
    agg['hw_cat'] = hw_cat
    compra_rows.append(agg)
    
    wmape = np.mean(np.abs(pred - cat_df['real_usd'].values) /
                    np.maximum(cat_df['real_usd'].values, 0.1)) * 100
    print(f"  [{hw_cat}] n={len(cat_df):,}  SKUs={agg['sku_key'].nunique()}  "
          f"WMAPE={wmape:.1f}%  "
          f"precio_pred mediana=USD {agg['pred_compra_usd'].median():.1f}")

if not compra_rows:
    print("\n  ERROR: No se pudo calcular precios de compra.")
    print("  Verifica que existan fuentes internacionales en los datos.")
    exit(1)

df_compra = pd.concat(compra_rows, ignore_index=True)
print(f"\n  Total SKUs con precio compra: {len(df_compra)}")

print("\n" + "=" * 62)
print("PASO 2: Precio de VENTA (PEN, fuentes locales)")
print("=" * 62)

venta_rows = []
for hw_cat in HW_CATS:
    mp = MODELS_DIR / f"lgbm_v32_{hw_cat}_venta.txt"
    if not mp.exists():
        print(f"  [{hw_cat}] modelo venta no encontrado — skip")
        continue
    model = lgb.Booster(model_file=str(mp))
    cat_df = df_te_local[df_te_local['hw_cat']==hw_cat].copy()
    if len(cat_df) < N_MIN:
        print(f"  [{hw_cat}] n={len(cat_df)} < {N_MIN} — skip")
        continue
    X    = cat_df[FEATS].fillna(0)
    pred = np.maximum(model.predict(X), 1.0)   # PEN
    cat_df = cat_df.copy()
    cat_df['pred_pen'] = pred
    cat_df['real_pen'] = cat_df['price_pen']
    
    agg = (cat_df.groupby('sku_key')
                 .agg(pred_venta_pen=('pred_pen','median'),
                      real_venta_pen=('real_pen','median'),
                      n_venta=('pred_pen','count'))
                 .reset_index())
    agg['hw_cat'] = hw_cat
    venta_rows.append(agg)
    
    wmape = np.mean(np.abs(pred - cat_df['real_pen'].values) /
                    np.maximum(cat_df['real_pen'].values, 1)) * 100
    print(f"  [{hw_cat}] n={len(cat_df):,}  SKUs={agg['sku_key'].nunique()}  "
          f"WMAPE={wmape:.1f}%  "
          f"precio_pred mediana=PEN {agg['pred_venta_pen'].median():.0f}")

df_venta = pd.concat(venta_rows, ignore_index=True)
print(f"\n  Total SKUs con precio venta: {len(df_venta)}")

# ── Merge compra + venta por SKU ─────────────
print("\n" + "=" * 62)
print("PASO 3: Calcular ROI por SKU")
print("=" * 62)

df_roi = df_compra.merge(df_venta[['sku_key','pred_venta_pen',
                                    'real_venta_pen','n_venta']],
                          on='sku_key', how='inner')

print(f"  SKUs con compra Y venta: {len(df_roi)}")

# Costo landed = compra_USD * TC * (1 + arancel)
df_roi['costo_landed_pen'] = df_roi['pred_compra_usd'] * TC * (1 + ARANCEL)
df_roi['costo_landed_real_pen'] = df_roi['real_compra_usd'] * TC * (1 + ARANCEL)

# ROI predicho
df_roi['roi_pred_pct'] = ((df_roi['pred_venta_pen'] - df_roi['costo_landed_pen']) /
                           df_roi['costo_landed_pen'] * 100)
# ROI real (observado)
df_roi['roi_real_pct'] = ((df_roi['real_venta_pen'] - df_roi['costo_landed_real_pen']) /
                           df_roi['costo_landed_real_pen'] * 100)

# TC implícito para verificación
df_roi['tc_implicito'] = df_roi['pred_venta_pen'] / df_roi['pred_compra_usd']

# Filtros de calidad
df_roi['compra_ok'] = df_roi['n_compra'] >= N_MIN
df_roi['venta_ok']  = df_roi['n_venta']  >= N_MIN
df_roi['tc_ok']     = df_roi['tc_implicito'].between(2.0, 12.0)
df_roi['roi_ok']    = df_roi['roi_pred_pct'].between(-50, 500)

df_valido = df_roi[df_roi['compra_ok'] & df_roi['venta_ok'] &
                   df_roi['tc_ok'] & df_roi['roi_ok']].copy()

print(f"\n  SKUs totales:         {len(df_roi)}")
print(f"  SKUs válidos:         {len(df_valido)}")
print(f"  Excluidos (tc<2):     {(~df_roi['tc_ok']).sum()}")
print(f"  Excluidos (n<{N_MIN}):    "
      f"{(~(df_roi['compra_ok'] & df_roi['venta_ok'])).sum()}")

print(f"\n  Distribución ROI predicho (SKUs válidos):")
print(df_valido['roi_pred_pct'].describe().round(1).to_string())

print(f"\n  TC implícito (verificación — esperado ~{TC*(1+0.3):.2f} con margen 30%):")
print(f"    mediana: {df_valido['tc_implicito'].median():.3f}")
print(f"    media:   {df_valido['tc_implicito'].mean():.3f}")
print(f"    rango:   {df_valido['tc_implicito'].min():.2f} – "
      f"{df_valido['tc_implicito'].max():.2f}")

print(f"\n  Top 15 SKUs por ROI predicho:")
cols_show = ['sku_key','hw_cat','pred_compra_usd','costo_landed_pen',
             'pred_venta_pen','roi_pred_pct','roi_real_pct',
             'n_compra','n_venta','tc_implicito']
print(df_valido[cols_show].sort_values('roi_pred_pct', ascending=False)
                           .head(15).round(1).to_string())

print(f"\n  Bottom 10 SKUs por ROI predicho:")
print(df_valido[cols_show].sort_values('roi_pred_pct')
                           .head(10).round(1).to_string())

# ── Guardar ──────────────────────────────────
df_valido_out = df_valido[['sku_key','hw_cat',
                            'pred_compra_usd','real_compra_usd','n_compra',
                            'pred_venta_pen','real_venta_pen','n_venta',
                            'costo_landed_pen','tc_implicito',
                            'roi_pred_pct','roi_real_pct',
                            'compra_ok','venta_ok','tc_ok','roi_ok']].copy()

df_valido_out.to_parquet(RESULTS_DIR / "roi_por_sku_v3.parquet", index=False)
df_valido_out.to_csv(RESULTS_DIR / "roi_por_sku_v3.csv", index=False)

# También guardar todos (incluyendo excluidos) para auditoría
df_roi.to_parquet(RESULTS_DIR / "roi_por_sku_v3_full.parquet", index=False)

print(f"\n  Fuente compra: {fuente_compra_label}")
print(f"  TC usado: {TC}  |  Arancel: {ARANCEL*100:.0f}%")
print(f"\n  ✅ results/roi_por_sku_v3.parquet  ({len(df_valido_out)} SKUs)")
print(f"  ✅ results/roi_por_sku_v3.csv")
print(f"  ✅ results/roi_por_sku_v3_full.parquet  (todos, para auditoría)")
print("=" * 62)