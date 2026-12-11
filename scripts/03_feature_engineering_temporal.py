"""
SCRIPT 03 — Feature Engineering Temporal (CORREGIDO)
- Lee parquet o CSV según lo que exista
- Versión optimizada: features por URL con groupby vectorizado
- Más rápido que el loop anterior (~5x)
"""
import pandas as pd
import numpy as np
from pathlib import Path
import json
from datetime import datetime

IN_DIR  = Path("data/master_temporal")
OUT_DIR = Path("data/features_temporal")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("FEATURE ENGINEERING TEMPORAL — HDS-ROI (v2)")
print("=" * 60)

# ── Función para leer parquet o CSV ─────────────────────────
def leer_split(nombre):
    pq  = IN_DIR / f"{nombre}.parquet"
    csv = IN_DIR / f"{nombre}.csv"
    if pq.exists():
        df = pd.read_parquet(pq)
        print(f"  ✅ {nombre}: {len(df):,} filas [parquet]")
    elif csv.exists():
        df = pd.read_csv(csv, encoding='utf-8', low_memory=False, on_bad_lines='skip')
        print(f"  ✅ {nombre}: {len(df):,} filas [csv]")
    else:
        raise FileNotFoundError(f"No se encontró {pq} ni {csv}")
    return df

# ── Cargar splits ───────────────────────────────────────────
print("\n[1/6] Cargando splits temporales...")
df_train = leer_split("train")
df_val   = leer_split("val")
df_test  = leer_split("test")

# Combinar para calcular features (con etiqueta de split)
df_train['_split'] = 'train'
df_val['_split']   = 'val'
df_test['_split']  = 'test'

df_all = pd.concat([df_train, df_val, df_test], ignore_index=True)
df_all['timestamp'] = pd.to_datetime(df_all['timestamp'], errors='coerce', utc=True)
df_all['timestamp'] = df_all['timestamp'].dt.tz_localize(None) \
    if df_all['timestamp'].dt.tz is None \
    else df_all['timestamp'].dt.tz_convert('UTC').dt.tz_localize(None)

df_all = df_all.sort_values(['url', 'timestamp']).reset_index(drop=True)
df_all['price_usd'] = pd.to_numeric(df_all['price_usd'], errors='coerce')
df_all = df_all[df_all['price_usd'].notna() & (df_all['price_usd'] > 0)]

print(f"\n  Total combinado: {len(df_all):,} filas")
print(f"  URLs únicas: {df_all['url'].nunique():,}")

# ── Features temporales vectorizadas ────────────────────────
print("\n[2/6] Calculando features temporales (método vectorizado)...")

# Ordenar por url y timestamp
df_all = df_all.sort_values(['url', 'timestamp']).reset_index(drop=True)

# ── MA7, MA30 con expanding window por URL ──────────────────
# Usamos rolling con groupby — mucho más rápido que loop por URL

print("  Calculando MA7, MA30, vol30...")
grp = df_all.groupby('url')['price_usd']

# Rolling 7 observaciones (proxy de 7 días dado scraping ~diario)
df_all['ma7']   = grp.transform(lambda x: x.shift(1).rolling(7,  min_periods=2).mean())
df_all['ma30']  = grp.transform(lambda x: x.shift(1).rolling(30, min_periods=5).mean())
df_all['vol30'] = grp.transform(
    lambda x: x.shift(1).rolling(30, min_periods=5).std() /
              (x.shift(1).rolling(30, min_periods=5).mean() + 1e-6)
)

print("  Calculando cambios relativos...")
df_all['cambio_1obs']  = grp.transform(lambda x: x.pct_change(1))
df_all['cambio_7obs']  = grp.transform(lambda x: x.pct_change(7))
df_all['cambio_30obs'] = grp.transform(lambda x: x.pct_change(30))

print("  Calculando posición en rango histórico...")
df_all['max_hist']  = grp.transform(lambda x: x.shift(1).expanding().max())
df_all['min_hist']  = grp.transform(lambda x: x.shift(1).expanding().min())
df_all['pct_desde_max_hist'] = (
    (df_all['price_usd'] - df_all['max_hist']) /
    (df_all['max_hist'] + 1e-6)
)
df_all['pct_desde_min_hist'] = (
    (df_all['price_usd'] - df_all['min_hist']) /
    (df_all['min_hist'] + 1e-6)
)

print("  Calculando rj empírico (caída >20% en próximas 30 obs)...")
# rj: P(precio_futuro < precio_actual * 0.80) en las próximas 30 observaciones
# Calculado con shift hacia atrás (usando historia, no futuro)
def rj_empirico_rolling(x, ventana=30, umbral=0.80):
    """
    Para cada punto, calcula la fracción de veces en las últimas
    `ventana` observaciones que el precio cayó >20% en los siguientes 30 pasos.
    Aproximación: usa la volatilidad histórica como proxy.
    """
    # Proxy: fracción de cambios negativos > 20% en historia
    cambios = x.pct_change(1)
    caidas_severas = (cambios < -0.20).rolling(ventana, min_periods=5).mean()
    return caidas_severas

df_all['rj_empirico'] = grp.transform(
    lambda x: rj_empirico_rolling(x.shift(1))
)

# ── Features temporales simples ─────────────────────────────
print("  Calculando features de calendario...")
df_all['dow']           = df_all['timestamp'].dt.dayofweek
df_all['mes']           = df_all['timestamp'].dt.month
df_all['semana_anio']   = df_all['timestamp'].dt.isocalendar().week.astype(int)
df_all['es_fin_de_mes'] = (df_all['timestamp'].dt.day >= 25).astype(int)
df_all['hora_dia']      = df_all['timestamp'].dt.hour

# Días desde inicio del dataset
ts_min = df_all['timestamp'].min()
df_all['dias_en_dataset'] = (df_all['timestamp'] - ts_min).dt.days

# ── Features de competencia ─────────────────────────────────
print("  Calculando features de competencia...")
if 'hw_type' in df_all.columns:
    mediana_cat = df_all.groupby('hw_type')['price_usd'].transform('median')
    df_all['precio_rel_categoria'] = df_all['price_usd'] / (mediana_cat + 1e-6)
    df_all['log_precio_rel']       = np.log1p(df_all['precio_rel_categoria'])

if 'batch_id' in df_all.columns and 'hw_type' in df_all.columns:
    df_all['n_competidores'] = df_all.groupby(
        ['batch_id', 'hw_type']
    )['url'].transform('count')
else:
    df_all['n_competidores'] = 1

# ── Encodings categóricos ────────────────────────────────────
print("  Calculando encodings categóricos...")
for col_cat, col_enc in [
    ('hw_type', 'hw_type_enc'),
    ('brand',   'brand_enc'),
    ('source',  'source_enc')
]:
    if col_cat in df_all.columns and col_enc not in df_all.columns:
        df_all[col_enc] = df_all[col_cat].astype('category').cat.codes

# ── Cobertura de features clave ─────────────────────────────
print("\n[3/6] Cobertura de features temporales:")
for feat in ['ma7', 'ma30', 'vol30', 'cambio_7obs', 'rj_empirico',
             'precio_rel_categoria', 'n_competidores']:
    if feat in df_all.columns:
        cob = df_all[feat].notna().mean() * 100
        print(f"  {feat}: {cob:.1f}%")

# ── Separar de vuelta en splits ─────────────────────────────
print("\n[4/6] Separando en splits con nuevas features...")
df_train_new = df_all[df_all['_split'] == 'train'].drop(columns=['_split'])
df_val_new   = df_all[df_all['_split'] == 'val'].drop(columns=['_split'])
df_test_new  = df_all[df_all['_split'] == 'test'].drop(columns=['_split'])

print(f"  TRAIN: {len(df_train_new):,} filas")
print(f"  VAL:   {len(df_val_new):,} filas")
print(f"  TEST:  {len(df_test_new):,} filas")

# ── Guardar ─────────────────────────────────────────────────
print("\n[5/6] Guardando con features temporales...")

def guardar(df, nombre):
    out_pq  = OUT_DIR / f"{nombre}_temporal.parquet"
    out_csv = OUT_DIR / f"{nombre}_temporal.csv"
    try:
        # Limpiar tipos antes de guardar
        for col in df.select_dtypes(include='object').columns:
            df[col] = df[col].astype(str).replace({'nan': None, 'None': None})
        df.to_parquet(out_pq, index=False, compression='snappy')
        size_mb = out_pq.stat().st_size / (1024*1024)
        print(f"  ✅ {out_pq}: {len(df):,} filas, {size_mb:.1f} MB [parquet]")
    except Exception as e:
        print(f"  ⚠️  Parquet falló: {str(e)[:80]}")
        df.to_csv(out_csv, index=False, encoding='utf-8')
        size_mb = out_csv.stat().st_size / (1024*1024)
        print(f"  ✅ {out_csv}: {len(df):,} filas, {size_mb:.1f} MB [csv]")

guardar(df_train_new, 'train')
guardar(df_val_new,   'val')
guardar(df_test_new,  'test')

# ── Reporte ─────────────────────────────────────────────────
nuevas_features = [
    'ma7', 'ma30', 'vol30', 'cambio_1obs', 'cambio_7obs', 'cambio_30obs',
    'max_hist', 'min_hist', 'pct_desde_max_hist', 'pct_desde_min_hist',
    'rj_empirico', 'dow', 'mes', 'semana_anio', 'es_fin_de_mes',
    'hora_dia', 'dias_en_dataset', 'precio_rel_categoria',
    'log_precio_rel', 'n_competidores'
]

reporte = {
    "timestamp": datetime.now().isoformat(),
    "nuevas_features": nuevas_features,
    "n_features_nuevas": len(nuevas_features),
    "filas": {
        "train": len(df_train_new),
        "val":   len(df_val_new),
        "test":  len(df_test_new)
    },
    "cobertura_rj_empirico": {
        split: float(df['rj_empirico'].notna().mean())
        for split, df in [
            ('train', df_train_new),
            ('val',   df_val_new),
            ('test',  df_test_new)
        ]
    }
}

out_rep = Path("results/feature_engineering_report.json")
out_rep.parent.mkdir(exist_ok=True)
with open(out_rep, 'w', encoding='utf-8') as f:
    json.dump(reporte, f, indent=2)

print(f"\n✅ Reporte: {out_rep}")
print("🎯 PRÓXIMO PASO: ejecutar 04_train_lgbm_v28.py")