"""
05b_train_lgbm_v29_sku.py
LightGBM v29 — Predicción de precio COMPRA y VENTA
por serie/marca/modelo (sku_key).

Cambios vs v28:
  - Target COMPRA:  precio AliExpress/importación (source=importacion/ebay)
  - Target VENTA:   precio mercado local Perú (source=local/competencia)
  - Group key:      sku_key (brand|series|model)
  - Features SKU:   lag features por sku_key (no por URL)
  - Dos modelos:    lgbm_v29_compra.txt + lgbm_v29_venta.txt
  - Margen ROI:     calculado como (precio_venta - precio_compra) / precio_compra

Output:
  models/v29/lgbm_v29_compra.txt
  models/v29/lgbm_v29_venta.txt
  models/v29/reporte_v29.json
  results/predicciones_v29_test.parquet
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import json
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
FEATURES_DIR = Path("data/features_temporal")
MODELS_DIR   = Path("models/v29")
RESULTS_DIR  = Path("results")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Fuentes de COMPRA (precio de adquisición)
SOURCES_COMPRA = ["importacion", "ebay", "aliexpress", "importacion_pe"]
# Fuentes de VENTA (precio de mercado local)
SOURCES_VENTA  = ["local", "competencia", "coolbox_pe", "linio", "mercadolibre"]

# Mínimo de observaciones por SKU para incluirlo
MIN_OBS_SKU = 3

# ─────────────────────────────────────────────
# FEATURES
# ─────────────────────────────────────────────

FEATURES_BASE = [
    "discount_pct",
    "rating",
    "review_count",
    "mes",
    "dia_semana",
    "semana_anio",
    "es_fin_de_mes",
    "hora_dia",
]

FEATURES_SKU_LAG = [
    # Se calculan por sku_key
    "sku_ma7",
    "sku_ma30",
    "sku_vol30",
    "sku_cambio_7obs",
    "sku_pct_desde_max",
    "sku_pct_desde_min",
    "sku_n_obs",          # cuántas observaciones tiene este SKU
    "sku_precio_mediano", # precio mediano histórico del SKU
]

FEATURES_CATEGORICAS = [
    "brand_enc",
    "source_enc",
    "hw_category_enc",
    "series_enc",         # NUEVO: encoding de serie
]

ALL_FEATURES = FEATURES_BASE + FEATURES_SKU_LAG + FEATURES_CATEGORICAS

# ─────────────────────────────────────────────
# FUNCIONES
# ─────────────────────────────────────────────

def load_and_merge_sku(split: str) -> pd.DataFrame:
    """Carga datos temporales y merge con SKU parsing."""
    temporal_path = FEATURES_DIR / f"{split}_temporal.parquet"
    sku_path      = FEATURES_DIR / f"{split}_sku.parquet"
    
    df_t = pd.read_parquet(temporal_path)
    
    if sku_path.exists():
        df_s = pd.read_parquet(sku_path)
        # Merge solo las columnas SKU nuevas
        sku_cols = ['sku_key', 'brand_parsed', 'series_parsed', 
                    'model_suffix', 'hw_category_parsed']
        # Usar índice para merge (mismas filas, mismo orden)
        for col in sku_cols:
            if col in df_s.columns:
                df_t[col] = df_s[col].values
    else:
        print(f"  ⚠️  {sku_path} no encontrado. Ejecutar 05a primero.")
        df_t['sku_key'] = "UNKNOWN|UNKNOWN|STD"
        df_t['brand_parsed'] = "Unknown"
        df_t['series_parsed'] = "UNKNOWN_SERIES"
        df_t['model_suffix'] = "STD"
        df_t['hw_category_parsed'] = "other"
    
    return df_t


def encode_categoricals(df_train, df_val, df_test):
    """Label encoding de columnas categóricas."""
    from sklearn.preprocessing import LabelEncoder
    
    encoders = {}
    
    for col, new_col in [
        ('brand_parsed',       'brand_enc'),
        ('source',             'source_enc'),
        ('hw_category_parsed', 'hw_category_enc'),
        ('series_parsed',      'series_enc'),
    ]:
        le = LabelEncoder()
        
        # Fit en train
        if col in df_train.columns:
            train_vals = df_train[col].fillna("UNKNOWN").astype(str)
            le.fit(train_vals)
            
            def safe_transform(series, encoder):
                vals = series.fillna("UNKNOWN").astype(str)
                known = set(encoder.classes_)
                vals = vals.apply(lambda x: x if x in known else "UNKNOWN")
                if "UNKNOWN" not in known:
                    # Añadir UNKNOWN al encoder
                    encoder.classes_ = np.append(encoder.classes_, "UNKNOWN")
                return encoder.transform(vals)
            
            df_train[new_col] = safe_transform(df_train[col], le)
            df_val[new_col]   = safe_transform(df_val[col],   le)
            df_test[new_col]  = safe_transform(df_test[col],  le)
            encoders[col] = le
        else:
            df_train[new_col] = 0
            df_val[new_col]   = 0
            df_test[new_col]  = 0
    
    return df_train, df_val, df_test, encoders


def compute_sku_lag_features(df_all: pd.DataFrame, 
                              df_target: pd.DataFrame,
                              cutoff_ts) -> pd.DataFrame:
    """
    Calcula lag features por sku_key usando SOLO datos anteriores al cutoff.
    Evita leakage temporal.
    """
    df_hist = df_all[df_all['timestamp'] < cutoff_ts].copy()
    
    print(f"    Histórico para lag features: {len(df_hist):,} filas")
    
    # Agrupar por sku_key
    sku_stats = df_hist.groupby('sku_key')['price_pen'].agg([
        ('sku_precio_mediano', 'median'),
        ('sku_n_obs', 'count'),
        ('sku_max_hist', 'max'),
        ('sku_min_hist', 'min'),
    ]).reset_index()
    
    # MA7 y MA30: últimas N observaciones por SKU
    def rolling_stats(group, n):
        if len(group) >= n:
            return group.tail(n)['price_pen'].mean(), group.tail(n)['price_pen'].std()
        elif len(group) > 0:
            return group['price_pen'].mean(), group['price_pen'].std()
        return np.nan, np.nan
    
    ma7_dict  = {}
    ma30_dict = {}
    vol30_dict = {}
    cambio7_dict = {}
    
    for sku, grp in df_hist.sort_values('timestamp').groupby('sku_key'):
        prices = grp['price_pen'].values
        if len(prices) >= 7:
            ma7_dict[sku]  = np.mean(prices[-7:])
        if len(prices) >= 30:
            ma30_dict[sku]  = np.mean(prices[-30:])
            vol30_dict[sku] = np.std(prices[-30:])
        if len(prices) >= 7:
            cambio7_dict[sku] = (prices[-1] - prices[-7]) / (prices[-7] + 1e-9)
    
    sku_stats['sku_ma7']         = sku_stats['sku_key'].map(ma7_dict)
    sku_stats['sku_ma30']        = sku_stats['sku_key'].map(ma30_dict)
    sku_stats['sku_vol30']       = sku_stats['sku_key'].map(vol30_dict)
    sku_stats['sku_cambio_7obs'] = sku_stats['sku_key'].map(cambio7_dict)
    
    # Posición relativa
    sku_stats['sku_pct_desde_max'] = np.where(
        sku_stats['sku_max_hist'] > 0,
        (sku_stats['sku_max_hist'] - sku_stats['sku_precio_mediano']) / sku_stats['sku_max_hist'],
        0
    )
    sku_stats['sku_pct_desde_min'] = np.where(
        sku_stats['sku_precio_mediano'] > 0,
        (sku_stats['sku_precio_mediano'] - sku_stats['sku_min_hist']) / sku_stats['sku_precio_mediano'],
        0
    )
    
    # Merge al target
    df_out = df_target.merge(
        sku_stats[[
            'sku_key', 'sku_ma7', 'sku_ma30', 'sku_vol30',
            'sku_cambio_7obs', 'sku_pct_desde_max', 'sku_pct_desde_min',
            'sku_n_obs', 'sku_precio_mediano'
        ]],
        on='sku_key', how='left'
    )
    
    return df_out


def filter_by_source(df: pd.DataFrame, sources: list) -> pd.DataFrame:
    """Filtra filas por fuente."""
    if 'source' not in df.columns:
        return df
    mask = df['source'].str.lower().isin([s.lower() for s in sources])
    return df[mask].copy()


def wmape(y_true, y_pred):
    """Weighted Mean Absolute Percentage Error."""
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    mask = y_true > 0
    return np.sum(np.abs(y_true[mask] - y_pred[mask])) / np.sum(y_true[mask]) * 100


def train_model(X_train, y_train, X_val, y_val, model_name: str):
    """Entrena un modelo LightGBM con early stopping."""
    dtrain = lgb.Dataset(X_train, label=y_train)
    dval   = lgb.Dataset(X_val,   label=y_val, reference=dtrain)
    
    params = {
        "objective":        "regression",
        "metric":           "rmse",
        "learning_rate":    0.05,
        "num_leaves":       127,
        "max_depth":        -1,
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
    
    callbacks = [
        lgb.early_stopping(stopping_rounds=100, verbose=False),
        lgb.log_evaluation(period=200),
    ]
    
    model = lgb.train(
        params,
        dtrain,
        num_boost_round=2000,
        valid_sets=[dtrain, dval],
        valid_names=["train", "val"],
        callbacks=callbacks,
    )
    
    print(f"  Best iteration: {model.best_iteration}")
    return model


def evaluate_model(model, X, y, split_name: str) -> dict:
    """Evalúa el modelo y retorna métricas."""
    y_pred = model.predict(X)
    y_pred = np.maximum(y_pred, 0)  # precios no negativos
    
    wm = wmape(y, y_pred)
    mae = np.mean(np.abs(y - y_pred))
    med_ae = np.median(np.abs(y - y_pred))
    
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    
    print(f"  [{split_name}] n={len(y):,}")
    print(f"    WMAPE: {wm:.4f}%  |  MAE: S/{mae:.2f}  |  MedAE: S/{med_ae:.2f}  |  R²: {r2:.4f}")
    
    return {
        "n": int(len(y)),
        "wmape_pct": round(wm, 4),
        "mae_pen": round(float(mae), 2),
        "medae_pen": round(float(med_ae), 2),
        "r2": round(float(r2), 4),
    }


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("TRAIN LightGBM v29 — COMPRA + VENTA por SKU")
    print("=" * 60)
    
    # 1. Cargar datos
    print("\n[1/6] Cargando datos con SKU...")
    df_train = load_and_merge_sku("train")
    df_val   = load_and_merge_sku("val")
    df_test  = load_and_merge_sku("test")
    
    print(f"  train: {len(df_train):,} | val: {len(df_val):,} | test: {len(df_test):,}")
    
    # Asegurar timestamp como datetime
    for df in [df_train, df_val, df_test]:
        if 'scraped_at' in df.columns and 'timestamp' not in df.columns:
            df['timestamp'] = pd.to_datetime(df['scraped_at'], utc=True, errors='coerce')
        elif 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='coerce')
    
    # 2. Calcular lag features por SKU (sin leakage)
    print("\n[2/6] Calculando SKU lag features (sin leakage)...")
    
    # Para TRAIN: usar solo datos anteriores al inicio del train
    train_cutoff = df_train['timestamp'].min()
    val_cutoff   = df_val['timestamp'].min()
    test_cutoff  = df_test['timestamp'].min()
    
    df_all = pd.concat([df_train, df_val, df_test], ignore_index=True)
    
    print(f"  Lag features para TRAIN (cutoff={train_cutoff.date()})...")
    df_train = compute_sku_lag_features(df_all, df_train, train_cutoff)
    
    print(f"  Lag features para VAL (cutoff={val_cutoff.date()})...")
    df_val = compute_sku_lag_features(df_all, df_val, val_cutoff)
    
    print(f"  Lag features para TEST (cutoff={test_cutoff.date()})...")
    df_test = compute_sku_lag_features(df_all, df_test, test_cutoff)
    
    # 3. Encodings
    print("\n[3/6] Encodings categóricos...")
    df_train, df_val, df_test, encoders = encode_categoricals(df_train, df_val, df_test)
    
    # Añadir features de calendario si no existen
    for df in [df_train, df_val, df_test]:
        if 'mes' not in df.columns and 'timestamp' in df.columns:
            df['mes']         = df['timestamp'].dt.month
            df['dia_semana']  = df['timestamp'].dt.dayofweek
            df['semana_anio'] = df['timestamp'].dt.isocalendar().week.astype(int)
            df['es_fin_de_mes'] = (df['timestamp'].dt.day >= 25).astype(int)
            df['hora_dia']    = df['timestamp'].dt.hour
    
    # ─────────────────────────────────────────
    # MODELO 1: PRECIO DE COMPRA
    # ─────────────────────────────────────────
    print("\n[4/6] MODELO COMPRA (fuentes importación/ebay)...")
    
    tr_c = filter_by_source(df_train, SOURCES_COMPRA)
    va_c = filter_by_source(df_val,   SOURCES_COMPRA)
    te_c = filter_by_source(df_test,  SOURCES_COMPRA)
    
    print(f"  Filas COMPRA — train:{len(tr_c):,} val:{len(va_c):,} test:{len(te_c):,}")
    
    # Filtrar SKUs con suficientes observaciones
    sku_counts = tr_c['sku_key'].value_counts()
    valid_skus = sku_counts[sku_counts >= MIN_OBS_SKU].index
    tr_c = tr_c[tr_c['sku_key'].isin(valid_skus)]
    print(f"  SKUs válidos (≥{MIN_OBS_SKU} obs): {len(valid_skus):,}")
    
    # Features disponibles
    feats_c = [f for f in ALL_FEATURES if f in tr_c.columns]
    print(f"  Features usadas: {len(feats_c)} → {feats_c}")
    
    X_tr_c = tr_c[feats_c].fillna(0)
    y_tr_c = tr_c['price_pen'].values
    X_va_c = va_c[feats_c].fillna(0)
    y_va_c = va_c['price_pen'].values
    X_te_c = te_c[feats_c].fillna(0)
    y_te_c = te_c['price_pen'].values
    
    model_compra = train_model(X_tr_c, y_tr_c, X_va_c, y_va_c, "compra")
    model_compra.save_model(str(MODELS_DIR / "lgbm_v29_compra.txt"))
    
    metrics_compra = {}
    metrics_compra['train'] = evaluate_model(model_compra, X_tr_c, y_tr_c, "TRAIN")
    metrics_compra['val']   = evaluate_model(model_compra, X_va_c, y_va_c, "VAL")
    metrics_compra['test']  = evaluate_model(model_compra, X_te_c, y_te_c, "TEST")
    
    # ─────────────────────────────────────────
    # MODELO 2: PRECIO DE VENTA
    # ─────────────────────────────────────────
    print("\n[5/6] MODELO VENTA (fuentes local/competencia)...")
    
    tr_v = filter_by_source(df_train, SOURCES_VENTA)
    va_v = filter_by_source(df_val,   SOURCES_VENTA)
    te_v = filter_by_source(df_test,  SOURCES_VENTA)
    
    print(f"  Filas VENTA — train:{len(tr_v):,} val:{len(va_v):,} test:{len(te_v):,}")
    
    sku_counts_v = tr_v['sku_key'].value_counts()
    valid_skus_v = sku_counts_v[sku_counts_v >= MIN_OBS_SKU].index
    tr_v = tr_v[tr_v['sku_key'].isin(valid_skus_v)]
    print(f"  SKUs válidos (≥{MIN_OBS_SKU} obs): {len(valid_skus_v):,}")
    
    feats_v = [f for f in ALL_FEATURES if f in tr_v.columns]
    
    X_tr_v = tr_v[feats_v].fillna(0)
    y_tr_v = tr_v['price_pen'].values
    X_va_v = va_v[feats_v].fillna(0)
    y_va_v = va_v['price_pen'].values
    X_te_v = te_v[feats_v].fillna(0)
    y_te_v = te_v['price_pen'].values
    
    model_venta = train_model(X_tr_v, y_tr_v, X_va_v, y_va_v, "venta")
    model_venta.save_model(str(MODELS_DIR / "lgbm_v29_venta.txt"))
    
    metrics_venta = {}
    metrics_venta['train'] = evaluate_model(model_venta, X_tr_v, y_tr_v, "TRAIN")
    metrics_venta['val']   = evaluate_model(model_venta, X_va_v, y_va_v, "VAL")
    metrics_venta['test']  = evaluate_model(model_venta, X_te_v, y_te_v, "TEST")
    
    # ─────────────────────────────────────────
    # ANÁLISIS ROI POR SKU
    # ─────────────────────────────────────────
    print("\n[6/6] Análisis ROI por SKU en TEST...")
    
    # Predecir para todos los SKUs del TEST
    te_c_pred = te_c.copy()
    te_c_pred['pred_compra'] = model_compra.predict(X_te_c)
    te_c_pred['pred_compra'] = te_c_pred['pred_compra'].clip(lower=1)
    
    te_v_pred = te_v.copy()
    te_v_pred['pred_venta'] = model_venta.predict(X_te_v)
    te_v_pred['pred_venta'] = te_v_pred['pred_venta'].clip(lower=1)
    
    # Agrupar por SKU: mediana de predicciones
    compra_by_sku = te_c_pred.groupby('sku_key').agg(
        pred_compra_med=('pred_compra', 'median'),
        real_compra_med=('price_pen', 'median'),
        n_compra=('price_pen', 'count'),
    ).reset_index()
    
    venta_by_sku = te_v_pred.groupby('sku_key').agg(
        pred_venta_med=('pred_venta', 'median'),
        real_venta_med=('price_pen', 'median'),
        n_venta=('price_pen', 'count'),
    ).reset_index()
    
    roi_df = compra_by_sku.merge(venta_by_sku, on='sku_key', how='inner')
    roi_df['roi_pred_pct'] = (
        (roi_df['pred_venta_med'] - roi_df['pred_compra_med']) 
        / roi_df['pred_compra_med'] * 100
    )
    roi_df['roi_real_pct'] = (
        (roi_df['real_venta_med'] - roi_df['real_compra_med']) 
        / roi_df['real_compra_med'] * 100
    )
    
    # Filtrar SKUs con suficientes datos
    roi_df = roi_df[
        (roi_df['n_compra'] >= 3) & 
        (roi_df['n_venta'] >= 3) &
        (roi_df['pred_compra_med'] > 10)
    ]
    
    roi_df = roi_df.sort_values('roi_pred_pct', ascending=False)
    
    print(f"\n  SKUs con ROI calculado: {len(roi_df):,}")
    print(f"  ROI mediano: {roi_df['roi_pred_pct'].median():.1f}%")
    print(f"  SKUs con ROI > 30%: {(roi_df['roi_pred_pct'] > 30).sum():,}")
    print(f"\n  Top 10 SKUs por ROI predicho:")
    print(roi_df[['sku_key', 'pred_compra_med', 'pred_venta_med', 
                   'roi_pred_pct', 'roi_real_pct']].head(10).to_string(index=False))
    
    # Guardar predicciones
    roi_df.to_parquet(RESULTS_DIR / "roi_por_sku_v29.parquet", index=False)
    
    # ─────────────────────────────────────────
    # REPORTE FINAL
    # ─────────────────────────────────────────
    reporte = {
        "version": "v29",
        "timestamp": datetime.now().isoformat(),
        "descripcion": "Predicción precio COMPRA y VENTA por brand|series|model",
        "modelo_compra": {
            "fuentes": SOURCES_COMPRA,
            "features": feats_c,
            "n_features": len(feats_c),
            "best_iteration": int(model_compra.best_iteration),
            "metricas": metrics_compra,
        },
        "modelo_venta": {
            "fuentes": SOURCES_VENTA,
            "features": feats_v,
            "n_features": len(feats_v),
            "best_iteration": int(model_venta.best_iteration),
            "metricas": metrics_venta,
        },
        "roi_analisis": {
            "n_skus": int(len(roi_df)),
            "roi_mediano_pct": float(roi_df['roi_pred_pct'].median()),
            "roi_p25_pct": float(roi_df['roi_pred_pct'].quantile(0.25)),
            "roi_p75_pct": float(roi_df['roi_pred_pct'].quantile(0.75)),
            "skus_roi_gt30": int((roi_df['roi_pred_pct'] > 30).sum()),
            "top_10_skus": roi_df.head(10)[
                ['sku_key', 'pred_compra_med', 'pred_venta_med', 'roi_pred_pct']
            ].to_dict('records'),
        },
        "comparacion_v28": {
            "v28_wmape_test": 11.1517,
            "v29_wmape_compra_test": metrics_compra['test']['wmape_pct'],
            "v29_wmape_venta_test": metrics_venta['test']['wmape_pct'],
        }
    }
    
    rpt_path = MODELS_DIR / "reporte_v29.json"
    with open(rpt_path, "w", encoding="utf-8") as f:
        json.dump(reporte, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Reporte: {rpt_path}")
    print(f"✅ Modelo compra: {MODELS_DIR}/lgbm_v29_compra.txt")
    print(f"✅ Modelo venta:  {MODELS_DIR}/lgbm_v29_venta.txt")
    print(f"✅ ROI por SKU:   results/roi_por_sku_v29.parquet")
    print("\n🎯 PRÓXIMO PASO: ejecutar 05c_inference_sku.py para predicciones en tiempo real")
    print("=" * 60)


if __name__ == "__main__":
    main()