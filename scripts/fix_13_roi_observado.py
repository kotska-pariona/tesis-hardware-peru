"""
fix_13_roi_observado.py

Corrección definitiva del ROI de dropshipping:

- precio_compra = OBSERVADO en AliExpress/Newegg (TEST, price_usd real)
                  NO predicho (modelo entrenado en eBay es inválido)
- precio_venta  = PREDICHO por lgbm_v32_{cat}_venta.txt sobre fuentes
                  locales (Falabella, Coolbox, Hiraoka) — WMAPE 7-11%
- SKU           = brand_parsed + series_parsed + hw_cat
                  Solo SKUs con series != UNKNOWN y brand != Unknown

ROI = (pred_venta_PEN - compra_USD_obs * TC * (1+arancel))
      / (compra_USD_obs * TC * (1+arancel)) * 100

TC=3.75, arancel=12%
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

TC      = 3.75
ARANCEL = 0.12
N_MIN_COMPRA = 3    # mínimo obs AliExpress por SKU
N_MIN_VENTA  = 5    # mínimo obs locales por SKU

SOURCES_INTL  = ['aliexpress', 'newegg']
SOURCES_LOCAL = ['falabella_pe', 'falabella', 'coolbox_pe',
                 'hiraoka_pe', 'ripley_pe']
HW_CATS = ['gpu','cpu','ram','ssd','monitor','laptop','motherboard','psu']

FEATS = [
    'price_usd_clean','discount_pct','rating','reviews_count',
    'mes','dia_semana','semana_anio','es_fin_de_mes','hora_dia',
    'ma7','ma30','vol30','cambio_7obs',
    'pct_desde_max_hist','pct_desde_min_hist',
    'brand_enc','source_enc','series_enc',
]

# ─── parsers ────────────────────────────────
BRANDS_MAP = {
    "nvidia":"NVIDIA","rtx ":"NVIDIA","gtx ":"NVIDIA",
    "amd":"AMD","radeon":"AMD","ryzen":"AMD",
    "intel":"Intel","core i":"Intel","core ultra":"Intel",
    "msi":"MSI","asus":"ASUS","gigabyte":"GIGABYTE","asrock":"ASRock",
    "kingston":"Kingston","corsair":"Corsair","crucial":"Crucial",
    "g.skill":"G.Skill","gskill":"G.Skill","teamgroup":"TeamGroup",
    "samsung":"Samsung","wd ":"WD","seagate":"Seagate","sandisk":"SanDisk",
    "lenovo":"Lenovo","hp ":"HP","dell":"Dell","acer":"Acer","lg ":"LG",
    "zotac":"ZOTAC","sapphire":"SAPPHIRE","evga":"EVGA",
    "seasonic":"Seasonic","thermaltake":"Thermaltake","cooler master":"CoolerMaster",
    "benq":"BenQ","aoc":"AOC","viewsonic":"ViewSonic","msi ":"MSI",
}
def extract_brand(title):
    t = " " + str(title).lower() + " "
    for k,v in sorted(BRANDS_MAP.items(), key=lambda x: -len(x[0])):
        if k in t: return v
    return "Unknown"

def extract_hw_category(title, category=""):
    t = (str(title) + " " + str(category)).lower()
    rules = [
        ("gpu",         ["rtx ","gtx "," rx ","radeon","geforce","tarjeta de video",
                         "graphics card","video card"]),
        ("cpu",         ["core i3","core i5","core i7","core i9","core ultra",
                         "ryzen 3","ryzen 5","ryzen 7","ryzen 9","xeon",
                         "procesador"," cpu ","processor","lga 1700","lga1700",
                         "am4","am5","lga 1200"]),
        ("ram",         ["ddr4","ddr5","lpddr"," ram ","memoria ram",
                         "dimm","sodimm","memory module"]),
        ("ssd",         [" ssd","nvme","m.2","solid state","m2 drive"]),
        ("hdd",         ["disco duro","hard drive"," hdd","7200rpm","5400rpm"]),
        ("laptop",      ["laptop","notebook","thinkpad","ideapad","macbook",
                         "pavilion","inspiron","vivobook","zenbook","gaming laptop"]),
        ("monitor",     ["monitor","pantalla"," hz ","ips panel","4k uhd",
                         "1080p","1440p","gaming display","curved monitor"]),
        ("motherboard", ["motherboard","placa madre","mainboard","socket lga",
                         "socket am4","socket am5","z790","b650","x670",
                         "z890","b760","x870"]),
        ("psu",         ["fuente de poder","power supply"," psu","80 plus",
                         "modular","650w","750w","850w","1000w","watt"]),
    ]
    for cat, kws in rules:
        if any(kw in t for kw in kws): return cat
    return "other"

def extract_series(title, hw_cat):
    t = str(title).lower()
    patterns = {
        "gpu": [
            r'\b(rtx\s*\d{4}(?:\s*ti(?:\s*super)?|\s*super)?)\b',
            r'\b(gtx\s*\d{4}(?:\s*ti)?)\b',
            r'\b(rx\s*\d{3,4}(?:\s*xt(?:x)?)?)\b',
        ],
        "cpu": [
            r'\b(core\s*(?:ultra\s*)?i[3579]-\d{4,5}[a-z]{0,3})\b',
            r'\b(ryzen\s*[3579]\s*\d{4}[a-z0-9]{0,4})\b',
            r'\b(xeon\s*[a-z0-9\-]+)\b',
        ],
        "ram": [
            r'\b(\d+\s*gb\s*ddr[45][-\s]?\d{4,5})\b',
            r'\b(ddr[45][-\s]?\d{4,5})\b',
        ],
        "ssd": [
            r'\b(\d+\s*(?:gb|tb)\s*(?:ssd|nvme|m\.2|m2))\b',
            r'\b(\d+\s*(?:gb|tb))\b',
        ],
        "monitor": [
            r'\b(\d{2,3}(?:\.\d)?\s*(?:"|pulgadas?|inch|in\b))\b',
            r'\b(\d{3,4}p)\b',
        ],
        "laptop": [
            r'\b((?:thinkpad|ideapad|legion|yoga|vivobook|zenbook)\s*[a-z]?\d{1,3}[a-z]?)\b',
        ],
        "motherboard": [
            r'\b([zxb]\d{3,4}[a-z\-]*(?:\s*plus|\s*pro|\s*wifi)?)\b',
        ],
        "psu": [
            r'\b(\d{3,4}\s*w(?:atts?)?)\b',
        ],
    }
    for pattern in patterns.get(hw_cat, []):
        m = re.search(pattern, t, re.IGNORECASE)
        if m:
            return re.sub(r'\s+', '_', m.group(1).strip().upper())
    return "UNKNOWN"

def label_encode_col(tr_col, va_col, te_col):
    all_vals = sorted(set(tr_col.fillna("UNK").astype(str).unique()))
    mp = {v: i for i, v in enumerate(all_vals)}
    unk = len(mp)
    enc = lambda s: s.fillna("UNK").astype(str).map(lambda x: mp.get(x, unk))
    return enc(tr_col).astype(int), enc(va_col).astype(int), enc(te_col).astype(int)

# ════════════════════════════════════════════
print("=" * 64)
print("FIX 13: ROI DROPSHIPPING — precio compra OBSERVADO (AliExpress)")
print("=" * 64)

print("\n  Cargando splits...")
df_tr = pd.read_parquet(FEATURES_DIR / "train_fe.parquet")
df_va = pd.read_parquet(FEATURES_DIR / "val_fe.parquet")
df_te = pd.read_parquet(FEATURES_DIR / "test_fe.parquet")
print(f"  TRAIN={len(df_tr):,}  VAL={len(df_va):,}  TEST={len(df_te):,}")

# ── Parsear SKU en TEST ──────────────────────
print("\n  Parseando SKU en TEST...")
for df in [df_tr, df_va, df_te]:
    titles = df['title'].fillna("").astype(str)
    cat_col = next((c for c in ['hw_type','category'] if c in df.columns), None)
    cats = df[cat_col].fillna("") if cat_col else pd.Series([""] * len(df), index=df.index)
    df['hw_cat_parsed']   = [extract_hw_category(t, str(c)) for t, c in zip(titles, cats)]
    df['brand_parsed']    = [extract_brand(t) for t in titles]
    df['series_parsed']   = [extract_series(t, h)
                              for t, h in zip(titles, df['hw_cat_parsed'])]
    df['sku_key'] = (df['brand_parsed'] + "|" +
                     df['series_parsed'] + "|" +
                     df['hw_cat_parsed'])

# Encodings para features del modelo de venta
for col, nc in [('brand_parsed','brand_enc'),
                ('source','source_enc'),
                ('series_parsed','series_enc')]:
    if col in df_tr.columns:
        a, b, c = label_encode_col(df_tr[col], df_va[col], df_te[col])
        df_tr[nc] = a; df_va[nc] = b; df_te[nc] = c

# price_usd_clean para features
for df in [df_tr, df_va, df_te]:
    if 'price_usd' in df.columns:
        p = pd.to_numeric(df['price_usd'], errors='coerce')
        df['price_usd_clean'] = p.fillna(
            pd.to_numeric(df['price_pen'], errors='coerce') / TC)
    else:
        df['price_usd_clean'] = pd.to_numeric(df['price_pen'], errors='coerce') / TC
    for f in FEATS:
        if f not in df.columns: df[f] = 0

# ── Separar fuentes ──────────────────────────
df_te_intl  = df_te[df_te['source'].isin(SOURCES_INTL)].copy()
df_te_local = df_te[df_te['source'].isin(SOURCES_LOCAL)].copy()

print(f"\n  TEST internacional : {len(df_te_intl):,} filas")
print(f"  TEST local         : {len(df_te_local):,} filas")

# ════════════════════════════════════════════
print("\n" + "=" * 64)
print("PASO 1: Precio de COMPRA — OBSERVADO en AliExpress/Newegg (USD)")
print("=" * 64)

# Usar price_usd observado directamente
df_te_intl['compra_usd_obs'] = pd.to_numeric(df_te_intl['price_usd'], errors='coerce')

# Solo filas con precio válido
df_te_intl = df_te_intl[df_te_intl['compra_usd_obs'].notna() &
                         (df_te_intl['compra_usd_obs'] > 0)].copy()
print(f"  Filas con price_usd válido: {len(df_te_intl):,}")

# Excluir SKUs con UNKNOWN en brand o series
df_te_intl_clean = df_te_intl[
    (df_te_intl['brand_parsed'] != 'Unknown') &
    (df_te_intl['series_parsed'] != 'UNKNOWN') &
    (df_te_intl['hw_cat_parsed'] != 'other')
].copy()
print(f"  Filas con SKU identificado (sin UNKNOWN): {len(df_te_intl_clean):,}")

# Agregar por SKU: mediana del precio observado
compra_agg = (df_te_intl_clean
              .groupby(['sku_key','hw_cat_parsed'])
              .agg(
                  compra_usd_med  = ('compra_usd_obs', 'median'),
                  compra_usd_p25  = ('compra_usd_obs', lambda x: x.quantile(0.25)),
                  compra_usd_p75  = ('compra_usd_obs', lambda x: x.quantile(0.75)),
                  n_compra        = ('compra_usd_obs', 'count'),
                  fuentes_compra  = ('source', lambda x: '|'.join(sorted(x.unique()))),
              )
              .reset_index()
              .rename(columns={'hw_cat_parsed':'hw_cat'}))

compra_agg = compra_agg[compra_agg['n_compra'] >= N_MIN_COMPRA]
print(f"  SKUs con n_compra >= {N_MIN_COMPRA}: {len(compra_agg)}")

print(f"\n  Distribución precio compra USD (observado):")
print(compra_agg['compra_usd_med'].describe().round(1).to_string())

# ════════════════════════════════════════════
print("\n" + "=" * 64)
print("PASO 2: Precio de VENTA — PREDICHO por modelo local (PEN)")
print("=" * 64)

# Excluir UNKNOWN también en local
df_te_local_clean = df_te_local[
    (df_te_local['brand_parsed'] != 'Unknown') &
    (df_te_local['series_parsed'] != 'UNKNOWN') &
    (df_te_local['hw_cat_parsed'] != 'other')
].copy()
print(f"  Filas locales con SKU identificado: {len(df_te_local_clean):,}")

venta_rows = []
for hw_cat in HW_CATS:
    mp = MODELS_DIR / f"lgbm_v32_{hw_cat}_venta.txt"
    if not mp.exists():
        print(f"  [{hw_cat}] modelo venta no encontrado — skip")
        continue
    model  = lgb.Booster(model_file=str(mp))
    cat_df = df_te_local_clean[df_te_local_clean['hw_cat_parsed'] == hw_cat].copy()
    if len(cat_df) < N_MIN_VENTA:
        print(f"  [{hw_cat}] n={len(cat_df)} < {N_MIN_VENTA} — skip")
        continue

    X    = cat_df[FEATS].fillna(0)
    pred = np.maximum(model.predict(X), 1.0)
    cat_df = cat_df.copy()
    cat_df['pred_pen'] = pred
    cat_df['real_pen'] = pd.to_numeric(cat_df['price_pen'], errors='coerce')

    agg = (cat_df.groupby('sku_key')
                 .agg(
                     pred_venta_med = ('pred_pen', 'median'),
                     pred_venta_p25 = ('pred_pen', lambda x: x.quantile(0.25)),
                     pred_venta_p75 = ('pred_pen', lambda x: x.quantile(0.75)),
                     real_venta_med = ('real_pen', 'median'),
                     n_venta        = ('pred_pen', 'count'),
                 )
                 .reset_index())
    agg['hw_cat'] = hw_cat

    # WMAPE solo sobre filas con real válido
    real_vals = pd.to_numeric(cat_df['price_pen'], errors='coerce')
    mask_valid = real_vals.notna() & (real_vals > 0)
    if mask_valid.sum() > 0:
        wmape = (np.abs(pred[mask_valid] - real_vals[mask_valid].values) /
                 real_vals[mask_valid].values).mean() * 100
    else:
        wmape = float('nan')

    venta_rows.append(agg)
    print(f"  [{hw_cat}] n={len(cat_df):,}  SKUs={agg['sku_key'].nunique()}  "
          f"WMAPE={wmape:.1f}%  "
          f"venta mediana=PEN {agg['pred_venta_med'].median():.0f}")

df_venta = pd.concat(venta_rows, ignore_index=True)
df_venta = df_venta[df_venta['n_venta'] >= N_MIN_VENTA]
print(f"\n  SKUs con n_venta >= {N_MIN_VENTA}: {len(df_venta)}")

# ════════════════════════════════════════════
print("\n" + "=" * 64)
print("PASO 3: Merge y cálculo de ROI")
print("=" * 64)

df_roi = compra_agg.merge(
    df_venta[['sku_key','hw_cat','pred_venta_med','pred_venta_p25',
              'pred_venta_p75','real_venta_med','n_venta']],
    on=['sku_key','hw_cat'], how='inner')

print(f"  SKUs con compra Y venta: {len(df_roi)}")

# Costo landed en PEN
df_roi['costo_landed_pen'] = df_roi['compra_usd_med'] * TC * (1 + ARANCEL)
df_roi['costo_landed_p25'] = df_roi['compra_usd_p25'] * TC * (1 + ARANCEL)
df_roi['costo_landed_p75'] = df_roi['compra_usd_p75'] * TC * (1 + ARANCEL)

# ROI con precio de venta predicho (mediana)
df_roi['roi_pred_pct'] = ((df_roi['pred_venta_med'] - df_roi['costo_landed_pen']) /
                           df_roi['costo_landed_pen'] * 100)

# ROI con precio de venta real observado (para validación)
df_roi['roi_real_pct'] = ((df_roi['real_venta_med'] - df_roi['costo_landed_pen']) /
                           df_roi['costo_landed_pen'] * 100)

# Intervalo ROI usando percentiles de compra
df_roi['roi_pct_p25'] = ((df_roi['pred_venta_med'] - df_roi['costo_landed_p75']) /
                          df_roi['costo_landed_p75'] * 100)
df_roi['roi_pct_p75'] = ((df_roi['pred_venta_med'] - df_roi['costo_landed_p25']) /
                          df_roi['costo_landed_p25'] * 100)

# TC implícito para verificación
df_roi['tc_implicito'] = df_roi['pred_venta_med'] / df_roi['compra_usd_med']

# ── Filtros de calidad ───────────────────────
# TC esperado: 3.75 * (1 + margen) donde margen razonable 0-200%
# → TC entre 3.75 y 11.25
df_roi['tc_ok']   = df_roi['tc_implicito'].between(3.5, 12.0)
df_roi['roi_ok']  = df_roi['roi_pred_pct'].between(-60, 300)
df_roi['n_ok']    = (df_roi['n_compra'] >= N_MIN_COMPRA) & \
                    (df_roi['n_venta']  >= N_MIN_VENTA)

df_valido = df_roi[df_roi['tc_ok'] & df_roi['roi_ok'] & df_roi['n_ok']].copy()

print(f"\n  SKUs totales:              {len(df_roi)}")
print(f"  SKUs válidos:              {len(df_valido)}")
print(f"  Excluidos tc fuera rango:  {(~df_roi['tc_ok']).sum()}")
print(f"  Excluidos roi fuera rango: {(~df_roi['roi_ok']).sum()}")

print(f"\n  Distribución ROI predicho (SKUs válidos):")
print(df_valido['roi_pred_pct'].describe().round(1).to_string())

print(f"\n  TC implícito (esperado 3.75–11.25):")
print(f"    mediana: {df_valido['tc_implicito'].median():.3f}")
print(f"    rango:   {df_valido['tc_implicito'].min():.2f} – "
      f"{df_valido['tc_implicito'].max():.2f}")

# ── Reporte final ────────────────────────────
print(f"\n  {'SKU':<35} {'cat':<12} {'compra_USD':>10} {'venta_PEN':>10} "
      f"{'ROI_pred%':>10} {'ROI_real%':>10} {'TC':>6} {'n_c':>5} {'n_v':>6}")
print("  " + "-" * 110)
for _, r in df_valido.sort_values('roi_pred_pct', ascending=False).iterrows():
    print(f"  {r['sku_key']:<35} {r['hw_cat']:<12} "
          f"{r['compra_usd_med']:>10.1f} {r['pred_venta_med']:>10.0f} "
          f"{r['roi_pred_pct']:>10.1f} {r['roi_real_pct']:>10.1f} "
          f"{r['tc_implicito']:>6.2f} {int(r['n_compra']):>5} {int(r['n_venta']):>6}")

# ── Guardar ──────────────────────────────────
cols_out = ['sku_key','hw_cat',
            'compra_usd_med','compra_usd_p25','compra_usd_p75','n_compra','fuentes_compra',
            'pred_venta_med','pred_venta_p25','pred_venta_p75','real_venta_med','n_venta',
            'costo_landed_pen','tc_implicito',
            'roi_pred_pct','roi_real_pct','roi_pct_p25','roi_pct_p75',
            'tc_ok','roi_ok','n_ok']

df_valido[cols_out].to_parquet(RESULTS_DIR / "roi_por_sku_v4.parquet", index=False)
df_valido[cols_out].to_csv(RESULTS_DIR / "roi_por_sku_v4.csv", index=False)
df_roi[cols_out].to_parquet(RESULTS_DIR / "roi_por_sku_v4_full.parquet", index=False)

print(f"\n  TC usado: {TC}  |  Arancel: {ARANCEL*100:.0f}%")
print(f"  Fuente compra: AliExpress/Newegg observado (TEST)")
print(f"  Fuente venta:  modelo lgbm_v32 sobre Falabella/Coolbox/Hiraoka (TEST)")
print(f"\n  ✅ results/roi_por_sku_v4.parquet  ({len(df_valido)} SKUs válidos)")
print(f"  ✅ results/roi_por_sku_v4.csv")
print(f"  ✅ results/roi_por_sku_v4_full.parquet  (todos para auditoría)")
print("=" * 64)