"""
fix_04_feature_engineering_v2.py
Feature engineering con fix de memoria.

Cambios vs 03_feature_engineering_temporal.py:
  - Lee desde data/master_temporal_v2/ (nuevo split)
  - Procesa lag features por SKU (no por URL)
  - Evita el sort+reset_index de 4.2M filas en RAM
  - Procesa por grupos para reducir uso de memoria

Output: data/features_v2/train_fe.parquet, val_fe.parquet, test_fe.parquet
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
from datetime import datetime
import gc
import warnings
warnings.filterwarnings("ignore")

SPLITS_DIR   = Path("data/master_temporal_v2")
OUT_DIR      = Path("data/features_v2")
RESULTS_DIR  = Path("results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("FEATURE ENGINEERING v2 — HDS-ROI")
print("=" * 60)

# ── 1. Cargar splits ───────────────────────────
print("\n[1/5] Cargando splits v2...")
df_train = pd.read_parquet(SPLITS_DIR / "train.parquet")
df_val   = pd.read_parquet(SPLITS_DIR / "val.parquet")
df_test  = pd.read_parquet(SPLITS_DIR / "test.parquet")

print(f"  train: {len(df_train):,} | val: {len(df_val):,} | test: {len(df_test):,}")
print(f"  Columnas: {list(df_train.columns)}")

# Asegurar timestamp
for df in [df_train, df_val, df_test]:
    if 'timestamp' not in df.columns:
        ts_col = next((c for c in ['scraped_at', 'fecha'] if c in df.columns), None)
        if ts_col:
            df['timestamp'] = pd.to_datetime(df[ts_col], utc=True, errors='coerce')
    else:
        df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='coerce')

# ── 2. Features de calendario ──────────────────
print("\n[2/5] Features de calendario...")
for df in [df_train, df_val, df_test]:
    df['mes']           = df['timestamp'].dt.month.astype('int8')
    df['dia_semana']    = df['timestamp'].dt.dayofweek.astype('int8')
    df['semana_anio']   = df['timestamp'].dt.isocalendar().week.astype('int16')
    df['es_fin_de_mes'] = (df['timestamp'].dt.day >= 25).astype('int8')
    df['hora_dia']      = df['timestamp'].dt.hour.astype('int8')
    df['dias_en_dataset'] = (
        (df['timestamp'] - df['timestamp'].min()).dt.days
    ).astype('int16')

# ── 3. Lag features por SKU (sin leakage) ─────
print("\n[3/5] Lag features por SKU (sin leakage, procesado por split)...")

# Necesitamos URL o sku_key como entidad
# Usar 'url' si existe, si no usar combinación source+item_id
def get_entity_col(df):
    for c in ['url', 'item_id', 'sku_key']:
        if c in df.columns:
            return c
    return None

entity_col = get_entity_col(df_train)
print(f"  Entidad de serie temporal: '{entity_col}'")

def compute_lag_features_chunked(df_hist: pd.DataFrame, 
                                  df_target: pd.DataFrame,
                                  entity_col: str,
                                  price_col: str = 'price_pen') -> pd.DataFrame:
    """
    Calcula lag features por entidad sin cargar todo en memoria de una vez.
    Procesa en grupos de entidades.
    """
    if entity_col not in df_hist.columns or len(df_hist) == 0:
        # Sin histórico: rellenar con NaN
        df_target = df_target.copy()
        for col in ['ma7', 'ma30', 'vol30', 'cambio_7obs', 
                    'pct_desde_max_hist', 'pct_desde_min_hist']:
            df_target[col] = np.nan
        return df_target
    
    # Calcular estadísticas por entidad desde el histórico
    print(f"    Calculando stats para {df_hist[entity_col].nunique():,} entidades...")
    
    # Agrupar por entidad
    stats_list = []
    
    for entity, grp in df_hist.sort_values('timestamp').groupby(entity_col):
        prices = grp[price_col].dropna().values
        if len(prices) == 0:
            continue
        
        row = {entity_col: entity}
        
        # MA7, MA30
        row['ma7']  = float(np.mean(prices[-7:]))  if len(prices) >= 2  else float(prices[-1])
        row['ma30'] = float(np.mean(prices[-30:])) if len(prices) >= 5  else float(np.mean(prices))
        row['vol30'] = float(np.std(prices[-30:])) if len(prices) >= 5  else 0.0
        
        # Cambio 7 obs
        if len(prices) >= 7:
            row['cambio_7obs'] = float((prices[-1] - prices[-7]) / (abs(prices[-7]) + 1e-9))
        else:
            row['cambio_7obs'] = 0.0
        
        # Posición en rango histórico
        p_max = float(np.max(prices))
        p_min = float(np.min(prices))
        p_last = float(prices[-1])
        rng = p_max - p_min
        row['pct_desde_max_hist'] = float((p_max - p_last) / (p_max + 1e-9))
        row['pct_desde_min_hist'] = float((p_last - p_min) / (p_last + 1e-9))
        
        stats_list.append(row)
    
    if not stats_list:
        df_target = df_target.copy()
        for col in ['ma7', 'ma30', 'vol30', 'cambio_7obs', 
                    'pct_desde_max_hist', 'pct_desde_min_hist']:
            df_target[col] = np.nan
        return df_target
    
    stats_df = pd.DataFrame(stats_list)
    
    # Merge al target
    df_out = df_target.merge(stats_df, on=entity_col, how='left')
    return df_out


# Calcular lag features para cada split
if entity_col:
    # TRAIN: sin histórico previo (primer split)
    print("  TRAIN: sin histórico previo...")
    df_train = df_train.copy()
    for col in ['ma7', 'ma30', 'vol30', 'cambio_7obs', 
                'pct_desde_max_hist', 'pct_desde_min_hist']:
        df_train[col] = np.nan
    
    # VAL: histórico = TRAIN
    print("  VAL: usando TRAIN como histórico...")
    df_val = compute_lag_features_chunked(df_train, df_val, entity_col)
    gc.collect()
    
    # TEST: histórico = TRAIN + VAL
    print("  TEST: usando TRAIN+VAL como histórico...")
    df_hist_test = pd.concat([
        df_train[[entity_col, 'timestamp', 'price_pen']],
        df_val[[entity_col, 'timestamp', 'price_pen']]
    ], ignore_index=True)
    df_test = compute_lag_features_chunked(df_hist_test, df_test, entity_col)
    del df_hist_test
    gc.collect()
else:
    print("  ⚠️  No se encontró columna de entidad. Lag features = NaN.")
    for df in [df_train, df_val, df_test]:
        for col in ['ma7', 'ma30', 'vol30', 'cambio_7obs', 
                    'pct_desde_max_hist', 'pct_desde_min_hist']:
            df[col] = np.nan

# ── 4. Cobertura de features ───────────────────
print("\n[4/5] Cobertura de features temporales (TEST):")
lag_features = ['ma7', 'ma30', 'vol30', 'cambio_7obs', 
                'pct_desde_max_hist', 'pct_desde_min_hist']
for col in lag_features:
    if col in df_test.columns:
        cov = 100 * df_test[col].notna().mean()
        print(f"  {col:<25}: {cov:.1f}%")

# ── 5. Guardar ─────────────────────────────────
print("\n[5/5] Guardando features v2...")

# Reducir dtypes para ahorrar memoria
for df in [df_train, df_val, df_test]:
    for col in df.select_dtypes(include='float64').columns:
        df[col] = df[col].astype('float32')

df_train.to_parquet(OUT_DIR / "train_fe.parquet", index=False)
df_val.to_parquet(  OUT_DIR / "val_fe.parquet",   index=False)
df_test.to_parquet( OUT_DIR / "test_fe.parquet",  index=False)

print(f"  ✅ {OUT_DIR}/train_fe.parquet: {len(df_train):,} filas")
print(f"  ✅ {OUT_DIR}/val_fe.parquet:   {len(df_val):,} filas")
print(f"  ✅ {OUT_DIR}/test_fe.parquet:  {len(df_test):,} filas")

# Reporte
report = {
    "timestamp": datetime.now().isoformat(),
    "splits": {
        "train": len(df_train),
        "val":   len(df_val),
        "test":  len(df_test),
    },
    "features_lag_cobertura_test": {
        col: float(round(100 * df_test[col].notna().mean(), 2))
        for col in lag_features if col in df_test.columns
    },
    "columnas_output": list(df_train.columns),
}
with open(RESULTS_DIR / "feature_engineering_v2_report.json", "w") as f:
    json.dump(report, f, indent=2)

print(f"\n✅ Reporte: results/feature_engineering_v2_report.json")
print("\n🎯 PRÓXIMO PASO: python scripts/05a_extract_brand_series_model.py")
print("   (editar FEATURES_DIR = 'data/features_v2')")
print("=" * 60)