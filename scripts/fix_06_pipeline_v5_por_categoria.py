"""
fix_06_pipeline_v5_por_categoria.py

Correcciones críticas vs v30:
  1. Entrena UN modelo por hw_category (no uno global)
     → reduce varianza intra-modelo drásticamente
  2. Matching compra↔venta por sku_key DENTRO de la misma categoría
  3. Filtra SKUs UNKNOWN del análisis ROI
  4. Ajusta split: VAL reducido a 15% para balance
  5. Usa price_usd para compra (más limpio que price_pen convertido)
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
MODELS_DIR   = Path("models/v31")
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

# Categorías con suficientes datos para modelo propio
HW_CATS_MODELO = ['gpu', 'cpu', 'ram', 'ssd', 'monitor', 'laptop', 
                   'motherboard', 'psu', 'hdd', 'other']

MIN_OBS_TRAIN = 200   # mínimo de filas en TRAIN para entrenar modelo de categoría
MIN_OBS_SKU   = 3     # mínimo de obs por SKU para incluir en ROI

# ─────────────────────────────────────────────
# EXTRACCIÓN SKU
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

def extract_brand(title: str) -> str:
    t = " " + str(title).lower() + " "
    for k, v in sorted(BRANDS_MAP.items(), key=lambda x: -len(x[0])):
        if k in t:
            return v
    return "Unknown"

def extract_hw_category(title: str, category: str = "") -> str:
    t = (str(title) + " " + str(category)).lower()
    rules = [
        ("gpu",         ["rtx ", "gtx ", " rx ", "radeon", "geforce", "tarjeta de video", "graphics card"]),
        ("cpu",         ["core i3", "core i5", "core i7", "core i9", "ryzen 3", "ryzen 5", "ryzen 7", "ryzen 9", "xeon", "procesador", " cpu "]),
        ("ram",         ["ddr4", "ddr5", "lpddr", " ram ", "memoria ram", "dimm", "sodimm"]),
        ("ssd",         [" ssd", "nvme", "m.2", "solid state", "nand flash"]),
        ("hdd",         ["disco duro", "hard drive", " hdd", "7200rpm", "5400rpm"]),
        ("laptop",      ["laptop", "notebook", "thinkpad", "ideapad", "macbook", "pavilion", "inspiron", "vivobook", "zenbook"]),
        ("monitor",     ["monitor", "pantalla", " hz", "ips panel", "4k uhd", "1080p", "1440p", "gaming display"]),
        ("motherboard", ["motherboard", "placa madre", "mainboard", "socket lga", "socket am4", "socket am5", "z790", "b650", "x670"]),
        ("psu",         ["fuente de poder", "power supply", " psu", "80 plus", "modular", "650w", "750w", "850w", "1000w"]),
        ("cooler",      ["cooler", "disipador", "aio", "liquid cooling", "cpu fan"]),
    ]
    for cat, keywords in rules:
        if any(kw in t for kw in keywords):
            return cat
    return "other"

def extract_series(title: str, hw_cat: str) -> str:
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
            s = re.sub(r'\s+', '_', m.group(1).strip().upper())
            return s
    # Fallback: número más prominente
    m = re.search(r'\b([a-z]{1,4}\d{3,5}[a-z]{0,3})\b', t)
    if m:
        return m.group(1).upper()
    return "UNKNOWN"

def add_sku_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    titles = df['title'].fillna("").astype(str)
    cat_col = next((c for c in ['hw_type', 'category'] if c in df.columns), None)
    cats = df[cat_col].fillna("") if cat_col else pd.Series([""] * len(df), index=df.index)
    
    df['brand_parsed']       = [extract_brand(t) for t in titles]
    df['hw_cat']             = [extract_hw_category(t, str(c)) 
                                 for t, c in zip(titles, cats)]
    df['series_parsed']      = [extract_series(t, h) 
                                 for t, h in zip(titles, df['hw_cat'])]
    df['sku_key']            = (
        df['brand_parsed'].str.upper().str.replace(r'[^\w]', '_', regex=True) + "|" +
        df['series_parsed'].str.upper().str.replace(r'[^\w]', '_', regex=True) + "|" +
        df['hw_cat'].str.upper()
    )
    return df

# ─────────────────────────────────────────────
# LANDED COST
# ─────────────────────────────────────────────

def compute_prices(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    src = df['source'].str.lower()
    is_intl  = src.isin([s.lower() for s in SOURCES_INTL])
    is_local = src.isin([s.lower() for s in SOURCES_LOCAL])
    
    # Usar price_usd si disponible, si no derivar de price_pen
    if 'price_usd' in df.columns:
        price_usd = pd.to_numeric(df['price_usd'], errors='coerce')
        # Donde price_usd es NaN pero es fuente internacional, derivar
        price_usd_derived = df['price_pen'] / TC
        price_usd = price_usd.fillna(price_usd_derived)
    else:
        price_usd = df['price_pen'] / TC
    
    # Precio compra landed: solo para fuentes internacionales
    df['precio_compra_usd']    = np.where(is_intl, price_usd, np.nan)
    df['precio_compra_landed'] = np.where(
        is_intl,
        (price_usd + FLETE_USD) * TC * (1 + ARANCEL) * (1 + IGV),
        np.nan
    )
    
    # Precio venta: solo para fuentes locales
    df['precio_venta'] = np.where(is_local, df['price_pen'], np.nan)
    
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
    yt, yp = np.array(yt, float), np.maximum(np.array(yp, float), 0)
    m = yt > 0
    return float(np.sum(np.abs(yt[m]-yp[m])) / np.sum(yt[m]) * 100) if m.sum() > 0 else np.nan

def metrics(yt, yp, name=""):
    yt, yp = np.array(yt, float), np.maximum(np.array(yp, float), 0)
    wm  = wmape(yt, yp)
    mae = float(np.mean(np.abs(yt-yp)))
    med = float(np.median(np.abs(yt-yp)))
    sst = float(np.sum((yt-np.mean(yt))**2))
    r2  = 1 - float(np.sum((yt-yp)**2))/sst if sst > 0 else 0.0
    if name:
        print(f"    [{name}] n={len(yt):,} WMAPE={wm:.2f}% MAE=S/{mae:.0f} MedAE=S/{med:.0f} R²={r2:.4f}")
    return {"n": len(yt), "wmape_pct": round(wm,4), "mae": round(mae,2),
            "medae": round(med,2), "r2": round(r2,4)}

# ─────────────────────────────────────────────
# ENTRENAMIENTO POR CATEGORÍA
# ─────────────────────────────────────────────

LGB_PARAMS = {
    "objective": "regression", "metric": "rmse",
    "learning_rate": 0.05, "num_leaves": 63,
    "min_child_samples": 10, "feature_fraction": 0.8,
    "bagging_fraction": 0.8, "bagging_freq": 5,
    "lambda_l1": 0.1, "lambda_l2": 0.1,
    "verbose": -1, "n_jobs": -1, "seed": 42,
}

def train_model_for_category(tr, va, te, feats, target_col, cat_name, model_type):
    """Entrena un modelo LightGBM para una categoría y tipo específico."""
    tr_f = tr[tr[target_col].notna()].copy()
    va_f = va[va[target_col].notna()].copy()
    te_f = te[te[target_col].notna()].copy()
    
    if len(tr_f) < MIN_OBS_TRAIN:
        return None, None, None, None
    
    X_tr = tr_f[feats].fillna(0)
    y_tr = tr_f[target_col].values
    X_va = va_f[feats].fillna(0) if len(va_f) > 0 else X_tr[:1]
    y_va = va_f[target_col].values if len(va_f) > 0 else y_tr[:1]
    X_te = te_f[feats].fillna(0)
    y_te = te_f[target_col].values
    
    dtrain = lgb.Dataset(X_tr, label=y_tr)
    dval   = lgb.Dataset(X_va, label=y_va, reference=dtrain)
    
    model = lgb.train(
        LGB_PARAMS, dtrain, num_boost_round=1000,
        valid_sets=[dtrain, dval], valid_names=["train", "val"],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(999)]
    )
    
    m_tr = metrics(y_tr, model.predict(X_tr), "TRAIN")
    m_va = metrics(y_va, model.predict(X_va), "VAL")  if len(va_f) > 0 else {}
    m_te = metrics(y_te, model.predict(X_te), "TEST") if len(te_f) > 0 else {}
    
    return model, m_tr, m_va, m_te

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("PIPELINE v31 — MODELOS POR CATEGORÍA DE HARDWARE")
    print(f"  Landed cost: TC={TC}, arancel={ARANCEL*100:.0f}%, IGV={IGV*100:.0f}%, flete=${FLETE_USD}")
    print("=" * 60)
    
    # 1. Cargar
    print("\n[1/6] Cargando features_v2...")
    df_tr = pd.read_parquet(FEATURES_DIR / "train_fe.parquet")
    df_va = pd.read_parquet(FEATURES_DIR / "val_fe.parquet")
    df_te = pd.read_parquet(FEATURES_DIR / "test_fe.parquet")
    print(f"  train={len(df_tr):,} | val={len(df_va):,} | test={len(df_te):,}")
    
    # 2. SKU
    print("\n[2/6] Extrayendo SKU...")
    df_tr = add_sku_columns(df_tr)
    df_va = add_sku_columns(df_va)
    df_te = add_sku_columns(df_te)
    
    # 3. Precios
    print("\n[3/6] Calculando precios compra/venta...")
    df_tr = compute_prices(df_tr)
    df_va = compute_prices(df_va)
    df_te = compute_prices(df_te)
    
    # 4. Encodings globales
    print("\n[4/6] Encodings...")
    for col, new_col in [
        ('brand_parsed', 'brand_enc'),
        ('source',       'source_enc'),
        ('hw_cat',       'hw_cat_enc'),
        ('series_parsed','series_enc'),
    ]:
        if col in df_tr.columns:
            a, b, c = label_encode(df_tr[col], df_va[col], df_te[col])
            df_tr[new_col] = a
            df_va[new_col] = b
            df_te[new_col] = c
    
    FEATS = [f for f in [
        'discount_pct', 'rating', 'reviews_count',
        'mes', 'dia_semana', 'semana_anio', 'es_fin_de_mes', 'hora_dia',
        'ma7', 'ma30', 'vol30', 'cambio_7obs',
        'pct_desde_max_hist', 'pct_desde_min_hist',
        'brand_enc', 'source_enc', 'series_enc',
        # NO incluir hw_cat_enc: ya estamos segmentando por categoría
    ] if f in df_tr.columns]
    
    print(f"  Features: {len(FEATS)} → {FEATS}")
    
    # 5. Entrenar por categoría
    print("\n[5/6] Entrenando modelos por categoría...")
    
    all_models = {}
    all_metrics = {}
    
    # Distribución de categorías
    cat_dist = df_tr['hw_cat'].value_counts()
    print(f"\n  Distribución hw_cat en TRAIN:")
    for cat, cnt in cat_dist.items():
        print(f"    {cat:<15} {cnt:>8,}")
    
    for hw_cat in HW_CATS_MODELO:
        tr_cat = df_tr[df_tr['hw_cat'] == hw_cat]
        va_cat = df_va[df_va['hw_cat'] == hw_cat]
        te_cat = df_te[df_te['hw_cat'] == hw_cat]
        
        if len(tr_cat) < MIN_OBS_TRAIN:
            print(f"\n  [{hw_cat}] ⚠️  Solo {len(tr_cat)} filas en TRAIN — omitiendo")
            continue
        
        print(f"\n  ── {hw_cat.upper()} ──────────────────────────")
        print(f"     train={len(tr_cat):,} | val={len(va_cat):,} | test={len(te_cat):,}")
        
        all_models[hw_cat] = {}
        all_metrics[hw_cat] = {}
        
        # Modelo COMPRA
        n_compra_tr = tr_cat['precio_compra_landed'].notna().sum()
        if n_compra_tr >= MIN_OBS_TRAIN:
            print(f"     COMPRA (n_train={n_compra_tr:,}):")
            m, mtr, mva, mte = train_model_for_category(
                tr_cat, va_cat, te_cat, FEATS, 'precio_compra_landed', hw_cat, 'compra'
            )
            if m:
                all_models[hw_cat]['compra'] = m
                all_metrics[hw_cat]['compra'] = {"train": mtr, "val": mva, "test": mte}
                m.save_model(str(MODELS_DIR / f"lgbm_v31_{hw_cat}_compra.txt"))
        else:
            print(f"     COMPRA: insuficiente ({n_compra_tr} filas)")
        
        # Modelo VENTA
        n_venta_tr = tr_cat['precio_venta'].notna().sum()
        if n_venta_tr >= MIN_OBS_TRAIN:
            print(f"     VENTA (n_train={n_venta_tr:,}):")
            m, mtr, mva, mte = train_model_for_category(
                tr_cat, va_cat, te_cat, FEATS, 'precio_venta', hw_cat, 'venta'
            )
            if m:
                all_models[hw_cat]['venta'] = m
                all_metrics[hw_cat]['venta'] = {"train": mtr, "val": mva, "test": mte}
                m.save_model(str(MODELS_DIR / f"lgbm_v31_{hw_cat}_venta.txt"))
        else:
            print(f"     VENTA: insuficiente ({n_venta_tr} filas)")
        
        gc.collect()
    
    # 6. ROI por SKU
    print("\n[6/6] Análisis ROI por SKU en TEST...")
    
    roi_rows = []
    
    for hw_cat in HW_CATS_MODELO:
        if hw_cat not in all_models:
            continue
        if 'compra' not in all_models[hw_cat] or 'venta' not in all_models[hw_cat]:
            continue
        
        te_cat = df_te[df_te['hw_cat'] == hw_cat].copy()
        
        # Predecir compra
        te_c = te_cat[te_cat['precio_compra_landed'].notna()].copy()
        if len(te_c) > 0:
            te_c['pred_compra'] = np.maximum(
                all_models[hw_cat]['compra'].predict(te_c[FEATS].fillna(0)), 1
            )
        
        # Predecir venta
        te_v = te_cat[te_cat['precio_venta'].notna()].copy()
        if len(te_v) > 0:
            te_v['pred_venta'] = np.maximum(
                all_models[hw_cat]['venta'].predict(te_v[FEATS].fillna(0)), 1
            )
        
        if len(te_c) == 0 or len(te_v) == 0:
            continue
        
        # Agrupar por SKU — EXCLUIR UNKNOWN
        compra_sku = te_c[te_c['sku_key'].str.contains('UNKNOWN', na=False) == False].groupby('sku_key').agg(
            pred_compra_med=('pred_compra', 'median'),
            real_compra_med=('precio_compra_landed', 'median'),
            n_compra=('precio_compra_landed', 'count'),
            brand=('brand_parsed', 'first'),
            series=('series_parsed', 'first'),
        ).reset_index()
        
        venta_sku = te_v[te_v['sku_key'].str.contains('UNKNOWN', na=False) == False].groupby('sku_key').agg(
            pred_venta_med=('pred_venta', 'median'),
            real_venta_med=('precio_venta', 'median'),
            n_venta=('precio_venta', 'count'),
        ).reset_index()
        
        roi_cat = compra_sku.merge(venta_sku, on='sku_key', how='inner')
        roi_cat = roi_cat[
            (roi_cat['n_compra'] >= MIN_OBS_SKU) &
            (roi_cat['n_venta']  >= MIN_OBS_SKU) &
            (roi_cat['pred_compra_med'] > 50)
        ].copy()
        
        if len(roi_cat) > 0:
            roi_cat['hw_cat'] = hw_cat
            roi_cat['roi_pred_pct'] = (
                (roi_cat['pred_venta_med'] - roi_cat['pred_compra_med'])
                / roi_cat['pred_compra_med'] * 100
            )
            roi_cat['roi_real_pct'] = (
                (roi_cat['real_venta_med'] - roi_cat['real_compra_med'])
                / roi_cat['real_compra_med'] * 100
            )
            roi_rows.append(roi_cat)
    
    if roi_rows:
        roi_df = pd.concat(roi_rows, ignore_index=True)
        roi_df = roi_df.sort_values('roi_pred_pct', ascending=False)
        
        print(f"\n  SKUs con ROI calculado: {len(roi_df):,}")
        print(f"  ROI mediano predicho:   {roi_df['roi_pred_pct'].median():.1f}%")
        print(f"  SKUs con ROI > 30%:     {(roi_df['roi_pred_pct'] > 30).sum():,}")
        
        print(f"\n  Top 20 SKUs por ROI predicho (sin UNKNOWN):")
        cols = ['sku_key', 'hw_cat', 'pred_compra_med', 'pred_venta_med',
                'roi_pred_pct', 'roi_real_pct', 'n_compra', 'n_venta']
        cols = [c for c in cols if c in roi_df.columns]
        print(roi_df[cols].head(20).to_string(index=False))
        
        roi_df.to_parquet(RESULTS_DIR / "roi_por_sku_v31.parquet", index=False)
    else:
        roi_df = pd.DataFrame()
        print("  ⚠️  Sin SKUs con ROI calculado")
    
    # Reporte
    reporte = {
        "version": "v31",
        "timestamp": datetime.now().isoformat(),
        "descripcion": "Modelos por hw_category — precio compra (landed) y venta (local)",
        "landed_cost_params": {"TC": TC, "arancel_pct": ARANCEL*100,
                                "igv_pct": IGV*100, "flete_usd": FLETE_USD},
        "split": {"train_end": "2026-10-15", "val_end": "2026-11-15", "test_end": "2026-12-10"},
        "modelos_por_categoria": {
            cat: {
                tipo: {"metricas": all_metrics[cat][tipo]}
                for tipo in all_metrics[cat]
            }
            for cat in all_metrics
        },
        "roi_analisis": {
            "n_skus": int(len(roi_df)),
            "roi_mediano_pct": float(roi_df['roi_pred_pct'].median()) if len(roi_df) > 0 else None,
            "skus_roi_gt30": int((roi_df['roi_pred_pct'] > 30).sum()) if len(roi_df) > 0 else 0,
            "top_20": roi_df.head(20)[cols].to_dict('records') if len(roi_df) > 0 else [],
        },
    }
    
    rpt_path = MODELS_DIR / "reporte_v31.json"
    with open(rpt_path, "w", encoding="utf-8") as f:
        json.dump(reporte, f, indent=2, ensure_ascii=False, default=float)
    
    print(f"\n✅ Reporte:    {rpt_path}")
    print(f"✅ Modelos:    {MODELS_DIR}/lgbm_v31_{{hw_cat}}_{{compra|venta}}.txt")
    print(f"✅ ROI:        results/roi_por_sku_v31.parquet")
    print("=" * 60)

if __name__ == "__main__":
    main()