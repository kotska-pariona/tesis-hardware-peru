"""
fix_05_pipeline_completo_v4.py
Pipeline completo corregido para predicción de precio COMPRA y VENTA.

Correcciones vs v29:
  1. Lee desde data/features_v2/ (nuevo split con timestamps correctos)
  2. Extrae SKU de los nuevos datos
  3. Define precio_compra_landed = precio_aliexpress * (1 + arancel) * (1 + igv) + flete_pen
  4. Define precio_venta = precio mercado local Perú
  5. Entrena UN SOLO modelo que predice precio_pen dado source+sku
  6. Calcula ROI por SKU comparando fuentes

Parámetros landed cost:
  TC      = 3.75  (tipo de cambio USD→PEN)
  arancel = 0.12  (12%)
  igv     = 0.18  (18%)
  flete   = $15 USD por unidad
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
SKU_DIR      = Path("data/features_v2")   # guardaremos SKU aquí
MODELS_DIR   = Path("models/v30")
RESULTS_DIR  = Path("results")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Landed cost parameters
TC      = 3.75
ARANCEL = 0.12
IGV     = 0.18
FLETE_USD = 15.0
FLETE_PEN = FLETE_USD * TC  # S/56.25

# Fuentes internacionales (precio de referencia de compra en USD)
SOURCES_INTL = ['aliexpress', 'ebay_usa', 'amazon_usa', 'newegg_usa', 'newegg']
# Fuentes locales Perú (precio de venta)
SOURCES_LOCAL = ['falabella_pe', 'falabella', 'coolbox_pe', 'hiraoka_pe', 
                 'ripley_pe', 'linio_pe', 'mercadolibre_pe']

MIN_OBS_SKU = 5

# ─────────────────────────────────────────────
# DICCIONARIOS SKU (simplificado para velocidad)
# ─────────────────────────────────────────────

BRANDS_MAP = {
    "nvidia": "NVIDIA", "geforce": "NVIDIA", "rtx": "NVIDIA", "gtx": "NVIDIA",
    "amd": "AMD", "radeon": "AMD", "ryzen": "AMD", "rx ": "AMD",
    "intel": "Intel", "core i": "Intel", "xeon": "Intel",
    "msi": "MSI", "asus": "ASUS", "gigabyte": "GIGABYTE", "asrock": "ASRock",
    "kingston": "Kingston", "corsair": "Corsair", "crucial": "Crucial",
    "g.skill": "G.Skill", "gskill": "G.Skill",
    "samsung": "Samsung", "wd": "WD", "western digital": "WD",
    "seagate": "Seagate", "sandisk": "SanDisk",
    "lenovo": "Lenovo", "hp": "HP", "dell": "Dell",
    "acer": "Acer", "apple": "Apple", "lg": "LG",
    "zotac": "ZOTAC", "sapphire": "SAPPHIRE", "evga": "EVGA",
    "cooler master": "CoolerMaster", "nzxt": "NZXT",
    "seasonic": "Seasonic", "thermaltake": "Thermaltake",
}

def extract_brand(title: str) -> str:
    t = str(title).lower()
    for k, v in sorted(BRANDS_MAP.items(), key=lambda x: -len(x[0])):
        if k in t:
            return v
    return "Unknown"

def extract_hw_category(title: str, category: str = "") -> str:
    t = (str(title) + " " + str(category)).lower()
    if any(k in t for k in ["rtx", "gtx", "rx ", "radeon", "geforce", "gpu", "tarjeta de video"]):
        return "gpu"
    if any(k in t for k in ["core i", "ryzen", "xeon", "procesador", "cpu", "i3-", "i5-", "i7-", "i9-"]):
        return "cpu"
    if any(k in t for k in ["ddr4", "ddr5", "lpddr", "ram", "memoria ram", "dimm"]):
        return "ram"
    if any(k in t for k in ["ssd", "nvme", "m.2", "solid state"]):
        return "ssd"
    if any(k in t for k in ["hdd", "disco duro", "hard drive"]):
        return "hdd"
    if any(k in t for k in ["laptop", "notebook", "thinkpad", "macbook", "pavilion"]):
        return "laptop"
    if any(k in t for k in ["monitor", "pantalla", "hz", "ips", "4k", "1080p"]):
        return "monitor"
    if any(k in t for k in ["motherboard", "placa madre", "mainboard", "socket"]):
        return "motherboard"
    if any(k in t for k in ["fuente", "psu", "power supply", "watts", "80 plus"]):
        return "psu"
    return "other"

def extract_series(title: str, hw_cat: str) -> str:
    t = str(title).lower()
    patterns = {
        "gpu": [
            r'\b(rtx\s*(?:4090|4080|4070\s*(?:ti\s*super|ti|super)?|4060\s*(?:ti)?|3090\s*(?:ti)?|3080\s*(?:ti)?|3070\s*(?:ti)?|3060\s*(?:ti)?|2080\s*(?:ti|super)?|2070\s*(?:super)?|2060\s*(?:super)?))\b',
            r'\b(gtx\s*(?:1080\s*(?:ti)?|1070\s*(?:ti)?|1060|1050\s*(?:ti)?))\b',
            r'\b(rx\s*(?:7900\s*(?:xtx|xt)?|7800\s*xt|7700\s*xt|7600|6900\s*xt|6800\s*(?:xt)?|6700\s*xt|6600\s*(?:xt)?|6500\s*xt|5700\s*(?:xt)?))\b',
        ],
        "cpu": [
            r'\b(core\s*(?:ultra\s*)?i[3579]-\d{4,5}[a-z]{0,3})\b',
            r'\b(ryzen\s*\d\s*\d{4}[a-z]{0,2}(?:\s*(?:x|xt|g|x3d))?)\b',
            r'\b(xeon\s*(?:w|e|gold|silver)[-\s]\d{4,5})\b',
        ],
        "ram": [
            r'\b(ddr[45][-\s]?\d{4,5})\b',
            r'\b(\d+\s*gb\s*ddr[45])\b',
        ],
        "ssd": [
            r'\b(\d+\s*(?:gb|tb)\s*(?:ssd|nvme|m\.2))\b',
            r'\b(nvme\s*(?:gen\s*[345])?)\b',
        ],
        "monitor": [
            r'\b(\d{2,3}(?:\.\d)?\s*(?:hz))\b',
            r'\b(4k|2k|1080p|1440p|uhd|fhd|qhd)\b',
        ],
    }
    for pattern in patterns.get(hw_cat, []):
        m = re.search(pattern, t, re.IGNORECASE)
        if m:
            return re.sub(r'\s+', '_', m.group(1).strip().upper())
    # Fallback numérico
    m = re.search(r'\b([a-z]*\d{3,5}[a-z]*)\b', t)
    if m:
        return m.group(1).upper()
    return "UNKNOWN"

def build_sku_key(brand, series, hw_cat):
    b = re.sub(r'[^\w]', '_', str(brand).upper())
    s = re.sub(r'[^\w]', '_', str(series).upper())
    c = re.sub(r'[^\w]', '_', str(hw_cat).upper())
    return f"{b}|{s}|{c}"

def add_sku_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    titles = df['title'].fillna("").astype(str)
    cat_col = next((c for c in ['hw_type', 'category'] if c in df.columns), None)
    cats = df[cat_col].fillna("").astype(str) if cat_col else pd.Series([""] * len(df))
    
    df['brand_parsed']       = [extract_brand(t) for t in titles]
    df['hw_category_parsed'] = [extract_hw_category(t, c) for t, c in zip(titles, cats)]
    df['series_parsed']      = [extract_series(t, h) for t, h in zip(titles, df['hw_category_parsed'])]
    df['sku_key']            = [build_sku_key(b, s, h) 
                                 for b, s, h in zip(df['brand_parsed'], 
                                                     df['series_parsed'],
                                                     df['hw_category_parsed'])]
    return df

# ─────────────────────────────────────────────
# CALCULAR PRECIO LANDED COST
# ─────────────────────────────────────────────

def compute_landed_cost(df: pd.DataFrame) -> pd.DataFrame:
    """
    Para fuentes internacionales: calcula precio_compra_landed en PEN.
    precio_compra_landed = (price_pen + flete_pen) * (1 + arancel) * (1 + igv)
    
    Nota: price_pen ya tiene el TC aplicado (price_usd * TC).
    """
    df = df.copy()
    
    is_intl = df['source'].str.lower().isin([s.lower() for s in SOURCES_INTL])
    
    # Para fuentes internacionales: aplicar landed cost
    df['precio_compra_landed'] = np.where(
        is_intl,
        (df['price_pen'] + FLETE_PEN) * (1 + ARANCEL) * (1 + IGV),
        np.nan
    )
    
    # Para fuentes locales: precio de venta directo
    is_local = df['source'].str.lower().isin([s.lower() for s in SOURCES_LOCAL])
    df['precio_venta_local'] = np.where(
        is_local,
        df['price_pen'],
        np.nan
    )
    
    return df

# ─────────────────────────────────────────────
# LABEL ENCODING
# ─────────────────────────────────────────────

def label_encode_col(train_vals, val_vals, test_vals):
    """Label encoding robusto con manejo de valores nuevos."""
    all_vals = set(train_vals.dropna().astype(str).unique())
    mapping = {v: i for i, v in enumerate(sorted(all_vals))}
    unk_id = len(mapping)
    
    def encode(series):
        return series.fillna("UNKNOWN").astype(str).map(
            lambda x: mapping.get(x, unk_id)
        ).astype(int)
    
    return encode(train_vals), encode(val_vals), encode(test_vals)

# ─────────────────────────────────────────────
# MÉTRICAS
# ─────────────────────────────────────────────

def wmape(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    mask = y_true > 0
    if mask.sum() == 0:
        return np.nan
    return float(np.sum(np.abs(y_true[mask] - y_pred[mask])) / np.sum(y_true[mask]) * 100)

def eval_metrics(y_true, y_pred, name):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.maximum(np.array(y_pred, dtype=float), 0)
    wm   = wmape(y_true, y_pred)
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    med  = float(np.median(np.abs(y_true - y_pred)))
    ss_r = float(np.sum((y_true - y_pred)**2))
    ss_t = float(np.sum((y_true - np.mean(y_true))**2))
    r2   = 1 - ss_r/ss_t if ss_t > 0 else 0.0
    print(f"  [{name}] n={len(y_true):,} | WMAPE={wm:.2f}% | MAE=S/{mae:.0f} | MedAE=S/{med:.0f} | R²={r2:.4f}")
    return {"n": len(y_true), "wmape_pct": round(wm,4), "mae": round(mae,2),
            "medae": round(med,2), "r2": round(r2,4)}

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("PIPELINE v30 — COMPRA + VENTA por SKU (corregido)")
    print(f"  Landed cost: TC={TC}, arancel={ARANCEL*100:.0f}%, IGV={IGV*100:.0f}%, flete=${FLETE_USD}")
    print("=" * 60)
    
    # ── 1. Cargar datos nuevos ─────────────────
    print("\n[1/7] Cargando features_v2...")
    df_tr = pd.read_parquet(FEATURES_DIR / "train_fe.parquet")
    df_va = pd.read_parquet(FEATURES_DIR / "val_fe.parquet")
    df_te = pd.read_parquet(FEATURES_DIR / "test_fe.parquet")
    print(f"  train={len(df_tr):,} | val={len(df_va):,} | test={len(df_te):,}")
    
    # Asegurar timestamp
    for df in [df_tr, df_va, df_te]:
        if 'scraped_at' in df.columns and 'timestamp' not in df.columns:
            df['timestamp'] = pd.to_datetime(df['scraped_at'], utc=True, errors='coerce')
        elif 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='coerce')
    
    # ── 2. Extraer SKU ─────────────────────────
    print("\n[2/7] Extrayendo SKU (brand|series|hw_category)...")
    df_tr = add_sku_columns(df_tr)
    df_va = add_sku_columns(df_va)
    df_te = add_sku_columns(df_te)
    
    print(f"  SKUs únicos TRAIN: {df_tr['sku_key'].nunique():,}")
    print(f"  SKUs únicos TEST:  {df_te['sku_key'].nunique():,}")
    print(f"  Brands conocidos TRAIN: {(df_tr['brand_parsed']!='Unknown').mean()*100:.1f}%")
    
    # ── 3. Calcular landed cost ────────────────
    print("\n[3/7] Calculando landed cost y precio venta...")
    df_tr = compute_landed_cost(df_tr)
    df_va = compute_landed_cost(df_va)
    df_te = compute_landed_cost(df_te)
    
    # Estadísticas de cobertura
    for name, df in [("TRAIN", df_tr), ("VAL", df_va), ("TEST", df_te)]:
        n_compra = df['precio_compra_landed'].notna().sum()
        n_venta  = df['precio_venta_local'].notna().sum()
        print(f"  [{name}] compra={n_compra:,} ({100*n_compra/len(df):.1f}%)  "
              f"venta={n_venta:,} ({100*n_venta/len(df):.1f}%)")
    
    # ── 4. Encodings ───────────────────────────
    print("\n[4/7] Encodings categóricos...")
    
    for col, new_col in [
        ('brand_parsed',       'brand_enc'),
        ('source',             'source_enc'),
        ('hw_category_parsed', 'hw_cat_enc'),
        ('series_parsed',      'series_enc'),
    ]:
        if col in df_tr.columns:
            tr_enc, va_enc, te_enc = label_encode_col(
                df_tr[col], df_va[col], df_te[col]
            )
            df_tr[new_col] = tr_enc
            df_va[new_col] = va_enc
            df_te[new_col] = te_enc
    
    # ── 5. Features ────────────────────────────
    FEATURES = [
        'discount_pct', 'rating', 'reviews_count',
        'mes', 'dia_semana', 'semana_anio', 'es_fin_de_mes', 'hora_dia',
        'ma7', 'ma30', 'vol30', 'cambio_7obs',
        'pct_desde_max_hist', 'pct_desde_min_hist',
        'brand_enc', 'source_enc', 'hw_cat_enc', 'series_enc',
    ]
    feats = [f for f in FEATURES if f in df_tr.columns]
    print(f"\n  Features disponibles: {len(feats)} → {feats}")
    
    lgb_params = {
        "objective":        "regression",
        "metric":           "rmse",
        "learning_rate":    0.05,
        "num_leaves":       127,
        "min_child_samples": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq":     5,
        "lambda_l1":        0.1,
        "lambda_l2":        0.1,
        "verbose":          -1,
        "n_jobs":           -1,
        "seed":             42,
    }
    
    results = {}
    
    # ── 6a. MODELO COMPRA (precio landed cost) ─
    print("\n[5/7] MODELO COMPRA — precio landed cost en PEN...")
    
    tr_c = df_tr[df_tr['precio_compra_landed'].notna()].copy()
    va_c = df_va[df_va['precio_compra_landed'].notna()].copy()
    te_c = df_te[df_te['precio_compra_landed'].notna()].copy()
    
    # Filtrar SKUs con suficientes obs en TRAIN
    sku_cnt = tr_c['sku_key'].value_counts()
    valid_skus = sku_cnt[sku_cnt >= MIN_OBS_SKU].index
    tr_c = tr_c[tr_c['sku_key'].isin(valid_skus)]
    
    print(f"  COMPRA — train={len(tr_c):,} | val={len(va_c):,} | test={len(te_c):,}")
    print(f"  SKUs válidos: {len(valid_skus):,}")
    print(f"  Precio compra landed mediana TRAIN: S/{tr_c['precio_compra_landed'].median():.0f}")
    
    X_tr_c = tr_c[feats].fillna(0)
    y_tr_c = tr_c['precio_compra_landed'].values
    X_va_c = va_c[feats].fillna(0)
    y_va_c = va_c['precio_compra_landed'].values
    X_te_c = te_c[feats].fillna(0)
    y_te_c = te_c['precio_compra_landed'].values
    
    dtrain_c = lgb.Dataset(X_tr_c, label=y_tr_c)
    dval_c   = lgb.Dataset(X_va_c, label=y_va_c, reference=dtrain_c)
    
    model_compra = lgb.train(
        lgb_params, dtrain_c, num_boost_round=2000,
        valid_sets=[dtrain_c, dval_c], valid_names=["train", "val"],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(500)]
    )
    
    metrics_compra = {
        "train": eval_metrics(y_tr_c, model_compra.predict(X_tr_c), "TRAIN"),
        "val":   eval_metrics(y_va_c, model_compra.predict(X_va_c), "VAL"),
        "test":  eval_metrics(y_te_c, model_compra.predict(X_te_c), "TEST"),
    }
    model_compra.save_model(str(MODELS_DIR / "lgbm_v30_compra.txt"))
    
    # ── 6b. MODELO VENTA (precio local Perú) ──
    print("\n[6/7] MODELO VENTA — precio mercado local Perú...")
    
    tr_v = df_tr[df_tr['precio_venta_local'].notna()].copy()
    va_v = df_va[df_va['precio_venta_local'].notna()].copy()
    te_v = df_te[df_te['precio_venta_local'].notna()].copy()
    
    sku_cnt_v = tr_v['sku_key'].value_counts()
    valid_skus_v = sku_cnt_v[sku_cnt_v >= MIN_OBS_SKU].index
    tr_v = tr_v[tr_v['sku_key'].isin(valid_skus_v)]
    
    print(f"  VENTA — train={len(tr_v):,} | val={len(va_v):,} | test={len(te_v):,}")
    print(f"  SKUs válidos: {len(valid_skus_v):,}")
    print(f"  Precio venta mediana TRAIN: S/{tr_v['precio_venta_local'].median():.0f}")
    
    X_tr_v = tr_v[feats].fillna(0)
    y_tr_v = tr_v['precio_venta_local'].values
    X_va_v = va_v[feats].fillna(0)
    y_va_v = va_v['precio_venta_local'].values
    X_te_v = te_v[feats].fillna(0)
    y_te_v = te_v['precio_venta_local'].values
    
    dtrain_v = lgb.Dataset(X_tr_v, label=y_tr_v)
    dval_v   = lgb.Dataset(X_va_v, label=y_va_v, reference=dtrain_v)
    
    model_venta = lgb.train(
        lgb_params, dtrain_v, num_boost_round=2000,
        valid_sets=[dtrain_v, dval_v], valid_names=["train", "val"],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(500)]
    )
    
    metrics_venta = {
        "train": eval_metrics(y_tr_v, model_venta.predict(X_tr_v), "TRAIN"),
        "val":   eval_metrics(y_va_v, model_venta.predict(X_va_v), "VAL"),
        "test":  eval_metrics(y_te_v, model_venta.predict(X_te_v), "TEST"),
    }
    model_venta.save_model(str(MODELS_DIR / "lgbm_v30_venta.txt"))
    
    # ── 7. ROI por SKU ─────────────────────────
    print("\n[7/7] Análisis ROI por SKU en TEST...")
    
    te_c_pred = te_c.copy()
    te_c_pred['pred_compra'] = np.maximum(model_compra.predict(X_te_c), 1)
    
    te_v_pred = te_v.copy()
    te_v_pred['pred_venta'] = np.maximum(model_venta.predict(X_te_v), 1)
    
    # Agrupar por SKU
    compra_sku = te_c_pred.groupby('sku_key').agg(
        pred_compra_med=('pred_compra', 'median'),
        real_compra_med=('precio_compra_landed', 'median'),
        n_compra=('precio_compra_landed', 'count'),
        brand=('brand_parsed', 'first'),
        hw_cat=('hw_category_parsed', 'first'),
    ).reset_index()
    
    venta_sku = te_v_pred.groupby('sku_key').agg(
        pred_venta_med=('pred_venta', 'median'),
        real_venta_med=('precio_venta_local', 'median'),
        n_venta=('precio_venta_local', 'count'),
    ).reset_index()
    
    roi_df = compra_sku.merge(venta_sku, on='sku_key', how='inner')
    roi_df = roi_df[
        (roi_df['n_compra'] >= 3) &
        (roi_df['n_venta'] >= 3) &
        (roi_df['pred_compra_med'] > 50)
    ].copy()
    
    roi_df['roi_pred_pct'] = (
        (roi_df['pred_venta_med'] - roi_df['pred_compra_med'])
        / roi_df['pred_compra_med'] * 100
    )
    roi_df['roi_real_pct'] = (
        (roi_df['real_venta_med'] - roi_df['real_compra_med'])
        / roi_df['real_compra_med'] * 100
    )
    roi_df = roi_df.sort_values('roi_pred_pct', ascending=False)
    
    print(f"\n  SKUs con ROI calculado: {len(roi_df):,}")
    if len(roi_df) > 0:
        print(f"  ROI mediano predicho:   {roi_df['roi_pred_pct'].median():.1f}%")
        print(f"  SKUs con ROI > 30%:     {(roi_df['roi_pred_pct'] > 30).sum():,}")
        print(f"\n  Top 15 SKUs por ROI predicho:")
        cols_show = ['sku_key', 'hw_cat', 'pred_compra_med', 'pred_venta_med', 
                     'roi_pred_pct', 'roi_real_pct', 'n_compra', 'n_venta']
        cols_show = [c for c in cols_show if c in roi_df.columns]
        print(roi_df[cols_show].head(15).to_string(index=False))
    
    roi_df.to_parquet(RESULTS_DIR / "roi_por_sku_v30.parquet", index=False)
    
    # ── Reporte ────────────────────────────────
    reporte = {
        "version": "v30",
        "timestamp": datetime.now().isoformat(),
        "descripcion": "Predicción precio COMPRA (landed cost) y VENTA (local Perú) por SKU",
        "landed_cost_params": {
            "TC": TC, "arancel_pct": ARANCEL*100,
            "igv_pct": IGV*100, "flete_usd": FLETE_USD,
        },
        "split": {
            "train_end": "2026-10-15",
            "val_end":   "2026-11-15",
            "test_end":  "2026-12-10",
        },
        "modelo_compra": {
            "fuentes": SOURCES_INTL,
            "target": "precio_compra_landed = (price_pen + flete_pen) * (1+arancel) * (1+igv)",
            "n_features": len(feats),
            "metricas": metrics_compra,
        },
        "modelo_venta": {
            "fuentes": SOURCES_LOCAL,
            "target": "precio_venta_local = price_pen",
            "n_features": len(feats),
            "metricas": metrics_venta,
        },
        "roi_analisis": {
            "n_skus": int(len(roi_df)),
            "roi_mediano_pct": float(roi_df['roi_pred_pct'].median()) if len(roi_df) > 0 else None,
            "skus_roi_gt30": int((roi_df['roi_pred_pct'] > 30).sum()) if len(roi_df) > 0 else 0,
            "top_15": roi_df.head(15)[['sku_key', 'pred_compra_med', 'pred_venta_med', 
                                        'roi_pred_pct', 'roi_real_pct']].to_dict('records') if len(roi_df) > 0 else [],
        },
    }
    
    rpt_path = MODELS_DIR / "reporte_v30.json"
    with open(rpt_path, "w", encoding="utf-8") as f:
        json.dump(reporte, f, indent=2, ensure_ascii=False, default=float)
    
    print(f"\n✅ Reporte:       {rpt_path}")
    print(f"✅ Modelo compra: {MODELS_DIR}/lgbm_v30_compra.txt")
    print(f"✅ Modelo venta:  {MODELS_DIR}/lgbm_v30_venta.txt")
    print(f"✅ ROI por SKU:   results/roi_por_sku_v30.parquet")
    print("=" * 60)

if __name__ == "__main__":
    main()