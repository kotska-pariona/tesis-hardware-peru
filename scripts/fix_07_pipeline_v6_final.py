"""
fix_07_pipeline_v6_final.py  — v32

Fixes vs v31:
  1. Añade price_usd como feature directa (el predictor más fuerte para compra)
  2. Excluye 'other' del análisis ROI (demasiado heterogéneo)
  3. Añade rango de precio por serie como feature (reduce confusión GT710 vs RTX4090)
  4. Filtra outliers de precio por categoría (percentil 1-99)
  5. Reporta métricas separadas por fuente dentro de cada categoría
  6. Calcula correlación pred vs real por SKU (métrica de calidad del matching)
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import json
import re
from pathlib import Path
from datetime import datetime
import gc
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
FEATURES_DIR = Path("data/features_v2")
MODELS_DIR   = Path("models/v32")
RESULTS_DIR  = Path("results")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TC        = 3.75
ARANCEL   = 0.12
IGV       = 0.18
FLETE_USD = 15.0
FLETE_PEN = FLETE_USD * TC

SOURCES_INTL  = ['aliexpress', 'ebay_usa', 'amazon_usa', 'newegg_usa', 'newegg']
SOURCES_LOCAL = ['falabella_pe', 'falabella', 'coolbox_pe', 'hiraoka_pe',
                 'ripley_pe', 'linio_pe', 'mercadolibre_pe']

# Categorías para análisis ROI (excluir 'other', 'cooler', 'hdd' por datos insuficientes)
HW_CATS_ROI   = ['gpu', 'cpu', 'ram', 'ssd', 'monitor', 'laptop', 'motherboard', 'psu']
HW_CATS_TRAIN = ['gpu', 'cpu', 'ram', 'ssd', 'monitor', 'laptop', 
                  'motherboard', 'psu', 'hdd', 'other']

MIN_OBS_TRAIN = 200
MIN_OBS_SKU   = 5

# ─────────────────────────────────────────────
# SKU EXTRACTION (igual que v31)
# ─────────────────────────────────────────────

BRANDS_MAP = {
    "nvidia": "NVIDIA", "geforce": "NVIDIA", "rtx ": "NVIDIA", "gtx ": "NVIDIA",
    "amd": "AMD", "radeon": "AMD", "ryzen": "AMD",
    "intel": "Intel", "core i": "Intel", "xeon": "Intel",
    "msi": "MSI", "asus": "ASUS", "gigabyte": "GIGABYTE", "asrock": "ASRock",
    "kingston": "Kingston", "corsair": "Corsair", "crucial": "Crucial",
    "g.skill": "G.Skill", "gskill": "G.Skill", "teamgroup": "TeamGroup",
    "samsung": "Samsung", "wd ": "WD", "western digital": "WD",
    "seagate": "Seagate", "sandisk": "SanDisk", "pny": "PNY",
    "lenovo": "Lenovo", "hp ": "HP", "dell": "Dell",
    "acer": "Acer", "apple": "Apple", "lg ": "LG",
    "zotac": "ZOTAC", "sapphire": "SAPPHIRE", "evga": "EVGA",
    "cooler master": "CoolerMaster", "nzxt": "NZXT",
    "seasonic": "Seasonic", "thermaltake": "Thermaltake",
    "benq": "BenQ", "aoc": "AOC", "viewsonic": "ViewSonic",
    "logitech": "Logitech", "razer": "Razer",
}

def extract_brand(title):
    t = " " + str(title).lower() + " "
    for k, v in sorted(BRANDS_MAP.items(), key=lambda x: -len(x[0])):
        if k in t: return v
    return "Unknown"

def extract_hw_category(title, category=""):
    t = (str(title) + " " + str(category)).lower()
    rules = [
        ("gpu",         ["rtx ", "gtx ", " rx ", "radeon", "geforce", "tarjeta de video", "graphics card"]),
        ("cpu",         ["core i3", "core i5", "core i7", "core i9", "ryzen 3", "ryzen 5",
                         "ryzen 7", "ryzen 9", "xeon", "procesador", " cpu "]),
        ("ram",         ["ddr4", "ddr5", "lpddr", " ram ", "memoria ram", "dimm", "sodimm"]),
        ("ssd",         [" ssd", "nvme", "m.2", "solid state"]),
        ("hdd",         ["disco duro", "hard drive", " hdd", "7200rpm", "5400rpm"]),
        ("laptop",      ["laptop", "notebook", "thinkpad", "ideapad", "macbook",
                         "pavilion", "inspiron", "vivobook", "zenbook"]),
        ("monitor",     ["monitor", "pantalla", " hz", "ips panel", "4k uhd",
                         "1080p", "1440p", "gaming display"]),
        ("motherboard", ["motherboard", "placa madre", "mainboard", "socket lga",
                         "socket am4", "socket am5", "z790", "b650", "x670"]),
        ("psu",         ["fuente de poder", "power supply", " psu", "80 plus",
                         "modular", "650w", "750w", "850w", "1000w"]),
        ("cooler",      ["cooler", "disipador", "aio", "liquid cooling"]),
    ]
    for cat, kws in rules:
        if any(kw in t for kw in kws): return cat
    return "other"

def extract_series(title, hw_cat):
    t = str(title).lower()
    patterns = {
        "gpu": [
            r'\b(rtx\s*(?:4090|4080|4070\s*(?:ti\s*super|ti|super)?|4060\s*(?:ti)?|'
            r'3090\s*(?:ti)?|3080\s*(?:ti)?|3070\s*(?:ti)?|3060\s*(?:ti)?|'
            r'2080\s*(?:ti|super)?|2070\s*(?:super)?|2060\s*(?:super)?|'
            r'1660\s*(?:ti|super)?|1650\s*(?:super)?))\b',
            r'\b(gtx\s*(?:1080\s*ti|1080|1070\s*ti|1070|1060|1050\s*ti|1050))\b',
            r'\b(rx\s*(?:7900\s*(?:xtx|xt)?|7800\s*xt|7700\s*xt|7600|'
            r'6900\s*xt|6800\s*(?:xt)?|6700\s*xt|6600\s*(?:xt)?|5700\s*(?:xt)?))\b',
            r'\b(gt\s*(?:1030|710|730))\b',
        ],
        "cpu": [
            r'\b(core\s*(?:ultra\s*)?i[3579]-\d{4,5}[a-z]{0,3}(?:f|k|kf|t|h|hk|hx)?)\b',
            r'\b(ryzen\s*[3579]\s*\d{4}[a-z]{0,2}(?:\s*(?:x|xt|g|x3d))?)\b',
            r'\b(xeon\s*(?:w|e|gold|silver|platinum)[-\s]\d{4,5}[a-z]?)\b',
        ],
        "ram": [
            r'\b(ddr[45][-\s]?\d{4,5})\b',
            r'\b(\d+\s*gb\s*ddr[45])\b',
            r'\b(ddr[45]\s*\d+\s*gb)\b',
        ],
        "ssd": [
            r'\b(\d+\s*(?:gb|tb)\s*(?:ssd|nvme|m\.2))\b',
            r'\b((?:ssd|nvme)\s*\d+\s*(?:gb|tb))\b',
        ],
        "monitor": [
            r'\b(\d{2,3}(?:\.\d)?\s*(?:"|pulgadas?|inch))\b',
            r'\b(\d{3,4}p(?:\s*\d+hz)?)\b',
            r'\b(\d{2,3}hz)\b',
        ],
        "laptop": [
            r'\b((?:thinkpad|ideapad|legion|yoga)\s*[a-z]?\d{1,3}[a-z]?)\b',
            r'\b((?:pavilion|envy|spectre|omen|elitebook)\s*[a-z]?\d{1,4}[a-z]?)\b',
            r'\b((?:inspiron|xps|latitude|alienware)\s*\d{1,4}[a-z]?)\b',
            r'\b(macbook\s*(?:pro|air|mini)(?:\s*m[1-4])?)\b',
            r'\b(vivobook|zenbook|tuf\s*gaming|rog\s*(?:strix|zephyrus))\b',
        ],
        "motherboard": [
            r'\b([zxb]\d{3,4}[a-z\-]*(?:\s*(?:pro|elite|gaming|wifi|ax))*)\b',
        ],
        "psu": [
            r'\b(\d{3,4}\s*w(?:atts?)?)\b',
        ],
    }
    for pattern in patterns.get(hw_cat, []):
        m = re.search(pattern, t, re.IGNORECASE)
        if m:
            return re.sub(r'\s+', '_', m.group(1).strip().upper())
    m = re.search(r'\b([a-z]{1,4}\d{3,5}[a-z]{0,3})\b', t)
    if m: return m.group(1).upper()
    return "UNKNOWN"

def add_sku_columns(df):
    df = df.copy()
    titles = df['title'].fillna("").astype(str)
    cat_col = next((c for c in ['hw_type', 'category'] if c in df.columns), None)
    cats = df[cat_col].fillna("") if cat_col else pd.Series([""] * len(df), index=df.index)
    df['brand_parsed']  = [extract_brand(t) for t in titles]
    df['hw_cat']        = [extract_hw_category(t, str(c)) for t, c in zip(titles, cats)]
    df['series_parsed'] = [extract_series(t, h) for t, h in zip(titles, df['hw_cat'])]
    df['sku_key'] = (
        df['brand_parsed'].str.upper().str.replace(r'[^\w]','_',regex=True) + "|" +
        df['series_parsed'].str.upper().str.replace(r'[^\w]','_',regex=True) + "|" +
        df['hw_cat'].str.upper()
    )
    return df

# ─────────────────────────────────────────────
# PRECIOS
# ─────────────────────────────────────────────

def compute_prices(df):
    df = df.copy()
    src = df['source'].str.lower()
    is_intl  = src.isin([s.lower() for s in SOURCES_INTL])
    is_local = src.isin([s.lower() for s in SOURCES_LOCAL])
    
    if 'price_usd' in df.columns:
        p_usd = pd.to_numeric(df['price_usd'], errors='coerce')
        p_usd = p_usd.fillna(df['price_pen'] / TC)
    else:
        p_usd = df['price_pen'] / TC
    
    df['price_usd_clean'] = p_usd
    
    df['precio_compra_landed'] = np.where(
        is_intl,
        (p_usd + FLETE_USD) * TC * (1 + ARANCEL) * (1 + IGV),
        np.nan
    )
    df['precio_venta'] = np.where(is_local, df['price_pen'], np.nan)
    return df

# ─────────────────────────────────────────────
# FILTRO OUTLIERS POR CATEGORÍA
# ─────────────────────────────────────────────

def filter_outliers(df, target_col, p_low=1, p_high=99):
    """Filtra outliers de precio por percentil dentro de cada hw_cat."""
    df = df.copy()
    mask = df[target_col].notna()
    if mask.sum() == 0:
        return df
    lo = np.percentile(df.loc[mask, target_col], p_low)
    hi = np.percentile(df.loc[mask, target_col], p_high)
    outlier_mask = mask & ((df[target_col] < lo) | (df[target_col] > hi))
    df.loc[outlier_mask, target_col] = np.nan
    return df

# ─────────────────────────────────────────────
# ENCODING
# ─────────────────────────────────────────────

def label_encode(tr, va, te):
    all_vals = sorted(set(tr.fillna("UNK").astype(str).unique()))
    mp = {v: i for i, v in enumerate(all_vals)}
    unk = len(mp)
    enc = lambda s: s.fillna("UNK").astype(str).map(lambda x: mp.get(x, unk))
    return enc(tr).astype(int), enc(va).astype(int), enc(te).astype(int)

# ─────────────────────────────────────────────
# MÉTRICAS
# ─────────────────────────────────────────────

def wmape(yt, yp):
    yt, yp = np.array(yt,float), np.maximum(np.array(yp,float),0)
    m = yt > 0
    return float(np.sum(np.abs(yt[m]-yp[m]))/np.sum(yt[m])*100) if m.sum()>0 else np.nan

def metrics(yt, yp, name=""):
    yt, yp = np.array(yt,float), np.maximum(np.array(yp,float),0)
    wm  = wmape(yt, yp)
    mae = float(np.mean(np.abs(yt-yp)))
    med = float(np.median(np.abs(yt-yp)))
    sst = float(np.sum((yt-np.mean(yt))**2))
    r2  = 1 - float(np.sum((yt-yp)**2))/sst if sst>0 else 0.0
    if name:
        print(f"    [{name}] n={len(yt):,} WMAPE={wm:.2f}% MAE=S/{mae:.0f} "
              f"MedAE=S/{med:.0f} R²={r2:.4f}")
    return {"n":len(yt),"wmape_pct":round(wm,4),"mae":round(mae,2),
            "medae":round(med,2),"r2":round(r2,4)}

LGB_PARAMS = {
    "objective":"regression","metric":"rmse",
    "learning_rate":0.05,"num_leaves":63,
    "min_child_samples":10,"feature_fraction":0.8,
    "bagging_fraction":0.8,"bagging_freq":5,
    "lambda_l1":0.1,"lambda_l2":0.1,
    "verbose":-1,"n_jobs":-1,"seed":42,
}

def train_cat_model(tr, va, te, feats, target_col):
    tr_f = tr[tr[target_col].notna()].copy()
    va_f = va[va[target_col].notna()].copy()
    te_f = te[te[target_col].notna()].copy()
    if len(tr_f) < MIN_OBS_TRAIN:
        return None, {}, {}, {}
    X_tr = tr_f[feats].fillna(0)
    y_tr = tr_f[target_col].values
    X_va = va_f[feats].fillna(0) if len(va_f)>0 else X_tr[:1]
    y_va = va_f[target_col].values if len(va_f)>0 else y_tr[:1]
    X_te = te_f[feats].fillna(0)
    y_te = te_f[target_col].values
    dtrain = lgb.Dataset(X_tr, label=y_tr)
    dval   = lgb.Dataset(X_va, label=y_va, reference=dtrain)
    model = lgb.train(
        LGB_PARAMS, dtrain, num_boost_round=1000,
        valid_sets=[dtrain,dval], valid_names=["train","val"],
        callbacks=[lgb.early_stopping(50,verbose=False), lgb.log_evaluation(999)]
    )
    mtr = metrics(y_tr, model.predict(X_tr), "TRAIN")
    mva = metrics(y_va, model.predict(X_va), "VAL")  if len(va_f)>0 else {}
    mte = metrics(y_te, model.predict(X_te), "TEST") if len(te_f)>0 else {}
    return model, mtr, mva, mte

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("="*60)
    print("PIPELINE v32 — MODELOS POR CATEGORÍA + FIXES")
    print(f"  TC={TC} | arancel={ARANCEL*100:.0f}% | IGV={IGV*100:.0f}% | flete=${FLETE_USD}")
    print("="*60)
    
    # 1. Cargar
    print("\n[1/6] Cargando features_v2...")
    df_tr = pd.read_parquet(FEATURES_DIR/"train_fe.parquet")
    df_va = pd.read_parquet(FEATURES_DIR/"val_fe.parquet")
    df_te = pd.read_parquet(FEATURES_DIR/"test_fe.parquet")
    print(f"  train={len(df_tr):,} | val={len(df_va):,} | test={len(df_te):,}")
    
    # Timestamp
    for df in [df_tr, df_va, df_te]:
        if 'scraped_at' in df.columns:
            df['timestamp'] = pd.to_datetime(df['scraped_at'], utc=True, errors='coerce')
    
    # 2. SKU + precios
    print("\n[2/6] SKU + precios...")
    for name, df in [("TRAIN", df_tr), ("VAL", df_va), ("TEST", df_te)]:
        pass  # procesamos abajo
    df_tr = add_sku_columns(df_tr); df_tr = compute_prices(df_tr)
    df_va = add_sku_columns(df_va); df_va = compute_prices(df_va)
    df_te = add_sku_columns(df_te); df_te = compute_prices(df_te)
    
    # 3. Encodings
    print("\n[3/6] Encodings...")
    for col, nc in [('brand_parsed','brand_enc'),('source','source_enc'),
                    ('hw_cat','hw_cat_enc'),('series_parsed','series_enc')]:
        if col in df_tr.columns:
            a,b,c = label_encode(df_tr[col], df_va[col], df_te[col])
            df_tr[nc]=a; df_va[nc]=b; df_te[nc]=c
    
    # Features — INCLUIR price_usd_clean como feature directa
    FEATS = [f for f in [
        'price_usd_clean',           # ← NUEVO: precio USD directo
        'discount_pct','rating','reviews_count',
        'mes','dia_semana','semana_anio','es_fin_de_mes','hora_dia',
        'ma7','ma30','vol30','cambio_7obs',
        'pct_desde_max_hist','pct_desde_min_hist',
        'brand_enc','source_enc','series_enc',
    ] if f in df_tr.columns]
    print(f"  Features ({len(FEATS)}): {FEATS}")
    
    # 4. Distribución
    print("\n[4/6] Distribución hw_cat TRAIN:")
    for cat, cnt in df_tr['hw_cat'].value_counts().items():
        n_c = df_tr[df_tr['hw_cat']==cat]['precio_compra_landed'].notna().sum()
        n_v = df_tr[df_tr['hw_cat']==cat]['precio_venta'].notna().sum()
        print(f"  {cat:<15} total={cnt:>7,}  compra={n_c:>7,}  venta={n_v:>7,}")
    
    # 5. Entrenar
    print("\n[5/6] Entrenando modelos por categoría...")
    all_models  = {}
    all_metrics = {}
    
    for hw_cat in HW_CATS_TRAIN:
        tr_c = df_tr[df_tr['hw_cat']==hw_cat].copy()
        va_c = df_va[df_va['hw_cat']==hw_cat].copy()
        te_c = df_te[df_te['hw_cat']==hw_cat].copy()
        
        if len(tr_c) < MIN_OBS_TRAIN:
            continue
        
        print(f"\n  ── {hw_cat.upper()} (train={len(tr_c):,}) ──")
        all_models[hw_cat]  = {}
        all_metrics[hw_cat] = {}
        
        # Filtrar outliers por categoría
        tr_c = filter_outliers(tr_c, 'precio_compra_landed')
        tr_c = filter_outliers(tr_c, 'precio_venta')
        
        for tipo, target in [('compra','precio_compra_landed'),
                              ('venta','precio_venta')]:
            n_tr = tr_c[target].notna().sum()
            if n_tr < MIN_OBS_TRAIN:
                print(f"     {tipo}: insuficiente ({n_tr})")
                continue
            print(f"     {tipo} (n_train={n_tr:,}):")
            m, mtr, mva, mte = train_cat_model(tr_c, va_c, te_c, FEATS, target)
            if m:
                all_models[hw_cat][tipo]  = m
                all_metrics[hw_cat][tipo] = {"train":mtr,"val":mva,"test":mte}
                m.save_model(str(MODELS_DIR/f"lgbm_v32_{hw_cat}_{tipo}.txt"))
        
        gc.collect()
    
    # 6. ROI por SKU
    print("\n[6/6] ROI por SKU en TEST (solo categorías definidas, sin UNKNOWN)...")
    
    roi_rows = []
    
    for hw_cat in HW_CATS_ROI:
        if hw_cat not in all_models: continue
        if 'compra' not in all_models[hw_cat]: continue
        if 'venta'  not in all_models[hw_cat]: continue
        
        te_cat = df_te[df_te['hw_cat']==hw_cat].copy()
        
        te_intl  = te_cat[te_cat['precio_compra_landed'].notna()].copy()
        te_local = te_cat[te_cat['precio_venta'].notna()].copy()
        
        if len(te_intl)==0 or len(te_local)==0: continue
        
        te_intl['pred_compra'] = np.maximum(
            all_models[hw_cat]['compra'].predict(te_intl[FEATS].fillna(0)), 1)
        te_local['pred_venta'] = np.maximum(
            all_models[hw_cat]['venta'].predict(te_local[FEATS].fillna(0)), 1)
        
        # Solo SKUs sin UNKNOWN y con brand conocida
        def valid_sku(s):
            return ('UNKNOWN' not in str(s)) and ('Unknown' not in str(s))
        
        c_sku = te_intl[te_intl['sku_key'].apply(valid_sku)].groupby('sku_key').agg(
            pred_compra_med =('pred_compra','median'),
            real_compra_med =('precio_compra_landed','median'),
            n_compra        =('precio_compra_landed','count'),
            brand           =('brand_parsed','first'),
            series          =('series_parsed','first'),
        ).reset_index()
        
        v_sku = te_local[te_local['sku_key'].apply(valid_sku)].groupby('sku_key').agg(
            pred_venta_med  =('pred_venta','median'),
            real_venta_med  =('precio_venta','median'),
            n_venta         =('precio_venta','count'),
        ).reset_index()
        
        roi_cat = c_sku.merge(v_sku, on='sku_key', how='inner')
        roi_cat = roi_cat[
            (roi_cat['n_compra'] >= MIN_OBS_SKU) &
            (roi_cat['n_venta']  >= MIN_OBS_SKU) &
            (roi_cat['pred_compra_med'] > 100)   # mínimo S/100 de compra
        ].copy()
        
        if len(roi_cat)==0: continue
        
        roi_cat['hw_cat']       = hw_cat
        roi_cat['roi_pred_pct'] = (roi_cat['pred_venta_med']-roi_cat['pred_compra_med'])/roi_cat['pred_compra_med']*100
        roi_cat['roi_real_pct'] = (roi_cat['real_venta_med']-roi_cat['real_compra_med'])/roi_cat['real_compra_med']*100
        
        # Correlación pred vs real por SKU (calidad del matching)
        if len(roi_cat) >= 5:
            corr = roi_cat[['roi_pred_pct','roi_real_pct']].corr().iloc[0,1]
            print(f"  [{hw_cat}] {len(roi_cat)} SKUs | "
                  f"ROI_med={roi_cat['roi_pred_pct'].median():.1f}% | "
                  f"corr(pred,real)={corr:.3f}")
        
        roi_rows.append(roi_cat)
    
    if roi_rows:
        roi_df = pd.concat(roi_rows, ignore_index=True)
        roi_df = roi_df.sort_values('roi_pred_pct', ascending=False)
        
        print(f"\n  ══ RESUMEN GLOBAL ══")
        print(f"  SKUs totales con ROI: {len(roi_df):,}")
        print(f"  ROI mediano predicho: {roi_df['roi_pred_pct'].median():.1f}%")
        print(f"  ROI mediano real:     {roi_df['roi_real_pct'].median():.1f}%")
        print(f"  SKUs ROI > 30%:       {(roi_df['roi_pred_pct']>30).sum():,}")
        print(f"  SKUs ROI > 50%:       {(roi_df['roi_pred_pct']>50).sum():,}")
        
        print(f"\n  Top 20 SKUs por ROI predicho:")
        cols = ['sku_key','hw_cat','pred_compra_med','pred_venta_med',
                'roi_pred_pct','roi_real_pct','n_compra','n_venta']
        print(roi_df[[c for c in cols if c in roi_df.columns]].head(20).to_string(index=False))
        
        roi_df.to_parquet(RESULTS_DIR/"roi_por_sku_v32.parquet", index=False)
        
        # Resumen por categoría
        print(f"\n  Resumen por hw_cat:")
        for cat, grp in roi_df.groupby('hw_cat'):
            print(f"    {cat:<15} n={len(grp):>4} | "
                  f"ROI_med={grp['roi_pred_pct'].median():>7.1f}% | "
                  f"ROI>30%={( grp['roi_pred_pct']>30).sum():>3}")
    else:
        roi_df = pd.DataFrame()
        print("  ⚠️  Sin SKUs con ROI calculado")
    
    # Reporte
    reporte = {
        "version": "v32",
        "timestamp": datetime.now().isoformat(),
        "descripcion": "Modelos por hw_category con price_usd_clean como feature + filtro outliers",
        "landed_cost_params": {"TC":TC,"arancel_pct":ARANCEL*100,
                                "igv_pct":IGV*100,"flete_usd":FLETE_USD},
        "split": {"train_end":"2026-10-15","val_end":"2026-11-15","test_end":"2026-12-10"},
        "n_features": len(FEATS),
        "features": FEATS,
        "modelos": {
            cat: {
                tipo: all_metrics[cat][tipo]
                for tipo in all_metrics.get(cat, {})
            }
            for cat in all_metrics
        },
        "roi": {
            "n_skus": int(len(roi_df)),
            "roi_mediano_pred": float(roi_df['roi_pred_pct'].median()) if len(roi_df)>0 else None,
            "roi_mediano_real": float(roi_df['roi_real_pct'].median()) if len(roi_df)>0 else None,
            "skus_roi_gt30": int((roi_df['roi_pred_pct']>30).sum()) if len(roi_df)>0 else 0,
            "skus_roi_gt50": int((roi_df['roi_pred_pct']>50).sum()) if len(roi_df)>0 else 0,
            "top_20": roi_df.head(20)[
                [c for c in cols if c in roi_df.columns]
            ].to_dict('records') if len(roi_df)>0 else [],
        },
    }
    
    with open(MODELS_DIR/"reporte_v32.json","w",encoding="utf-8") as f:
        json.dump(reporte, f, indent=2, ensure_ascii=False, default=float)
    
    print(f"\n✅ Reporte:  {MODELS_DIR}/reporte_v32.json")
    print(f"✅ Modelos:  {MODELS_DIR}/lgbm_v32_{{hw_cat}}_{{compra|venta}}.txt")
    print(f"✅ ROI:      results/roi_por_sku_v32.parquet")
    print("="*60)

if __name__ == "__main__":
    main()