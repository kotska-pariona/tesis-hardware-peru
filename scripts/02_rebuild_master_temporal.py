"""
SCRIPT 02 — Rebuild MASTER con split temporal anti-leakage (CORREGIDO)
Correcciones:
  - Limpia columnas mixtas (rating, reviews, etc.) antes de guardar parquet
  - Rebalancea split: TRAIN=jul-sep, VAL=oct, TEST=nov+
  - Guarda en CSV como fallback si parquet falla
"""
import pandas as pd
import numpy as np
from pathlib import Path
import json
from datetime import datetime

MASTER_PATH     = "data/raw/MASTER_hardware_peru.csv"
OUT_DIR         = Path("data/master_temporal")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Cortes temporales ───────────────────────────────────────
# MASTER cubre: 2026-07-10 → 2026-11-12 (4.1 meses)
# Estrategia rebalanceada:
CORTE_TRAIN_FIN = "2026-09-30"   # TRAIN: jul-sep  (~1M filas)
CORTE_VAL_FIN   = "2026-10-15"   # VAL: 1-15 oct   (~500k filas, calibración MCP)
# TEST: 16-oct → nov                                (~1.1M filas)

print("=" * 60)
print("REBUILD MASTER TEMPORAL — HDS-ROI (v2 corregido)")
print("=" * 60)
print(f"  TRAIN: julio-2026 → {CORTE_TRAIN_FIN}")
print(f"  VAL:   01-oct → {CORTE_VAL_FIN}")
print(f"  TEST:  16-oct → noviembre-2026")
print()

# ── Columnas a limpiar (tipo mixto en el MASTER) ────────────
COLS_NUMERICAS = [
    'price_usd', 'price_pen', 'original_price', 'discount_pct',
    'rating', 'reviews', 'orig_price_usd', 'markup_ratio',
    'log_reviews', 'spec_gb', 'spec_tb', 'spec_ghz', 'spec_hz',
    'spec_inch', 'spec_cores'
]

COLS_CATEGORICAS = [
    'source', 'batch_id', 'title', 'url', 'hw_type', 'brand',
    'category', 'sku', 'seller', 'item_id'
]

def limpiar_chunk(chunk):
    """Limpia tipos mixtos para compatibilidad con parquet."""
    # Numéricas: forzar a float
    for col in COLS_NUMERICAS:
        if col in chunk.columns:
            chunk[col] = pd.to_numeric(chunk[col], errors='coerce')

    # Categóricas: forzar a string (evitar mixed types)
    for col in COLS_CATEGORICAS:
        if col in chunk.columns:
            chunk[col] = chunk[col].astype(str).replace('nan', np.nan)

    # Booleanas conocidas
    for col in ['has_discount', 'has_orig_price', 'is_hiraoka']:
        if col in chunk.columns:
            chunk[col] = pd.to_numeric(chunk[col], errors='coerce').fillna(0).astype(float)

    return chunk

# ── Leer y clasificar ───────────────────────────────────────
train_chunks, val_chunks, test_chunks = [], [], []
total = 0

print("[1/5] Leyendo y clasificando MASTER...")
for i, chunk in enumerate(pd.read_csv(
    MASTER_PATH,
    chunksize=300_000,
    encoding='utf-8',
    on_bad_lines='skip',
    low_memory=False
)):
    total += len(chunk)

    if 'timestamp' not in chunk.columns:
        continue

    # Parsear timestamp con formato explícito para velocidad
    chunk['timestamp'] = pd.to_datetime(
        chunk['timestamp'], errors='coerce', utc=True
    )
    chunk = chunk.dropna(subset=['timestamp'])

    # Limpiar tipos
    chunk = limpiar_chunk(chunk)

    # Filtrar precios inválidos
    if 'price_usd' in chunk.columns:
        chunk = chunk[
            chunk['price_usd'].notna() &
            (chunk['price_usd'] > 0) &
            (chunk['price_usd'] < 50_000)
        ]

    if len(chunk) == 0:
        continue

    # Convertir timestamp a naive UTC para comparaciones simples
    ts = chunk['timestamp'].dt.tz_localize(None) \
         if chunk['timestamp'].dt.tz is None \
         else chunk['timestamp'].dt.tz_convert('UTC').dt.tz_localize(None)

    mask_train = ts <= CORTE_TRAIN_FIN
    mask_val   = (ts > CORTE_TRAIN_FIN) & (ts <= CORTE_VAL_FIN)
    mask_test  = ts > CORTE_VAL_FIN

    if mask_train.sum() > 0: train_chunks.append(chunk[mask_train].copy())
    if mask_val.sum()   > 0: val_chunks.append(chunk[mask_val].copy())
    if mask_test.sum()  > 0: test_chunks.append(chunk[mask_test].copy())

    n_tr = sum(len(c) for c in train_chunks)
    n_va = sum(len(c) for c in val_chunks)
    n_te = sum(len(c) for c in test_chunks)
    print(f"  Chunk {i+1}: total={total:,} | "
          f"train={n_tr:,} val={n_va:,} test={n_te:,}", end='\r')

print()

# ── Concatenar ──────────────────────────────────────────────
print("\n[2/5] Concatenando splits...")
df_train = pd.concat(train_chunks, ignore_index=True) if train_chunks else pd.DataFrame()
df_val   = pd.concat(val_chunks,   ignore_index=True) if val_chunks   else pd.DataFrame()
df_test  = pd.concat(test_chunks,  ignore_index=True) if test_chunks  else pd.DataFrame()

print(f"  TRAIN: {len(df_train):,} filas")
print(f"  VAL:   {len(df_val):,} filas")
print(f"  TEST:  {len(df_test):,} filas")
print(f"  Ratio train/val/test: "
      f"{len(df_train)/(len(df_train)+len(df_val)+len(df_test))*100:.1f}% / "
      f"{len(df_val)/(len(df_train)+len(df_val)+len(df_test))*100:.1f}% / "
      f"{len(df_test)/(len(df_train)+len(df_val)+len(df_test))*100:.1f}%")

# ── Verificar anti-leakage ──────────────────────────────────
print("\n[3/5] Verificando anti-leakage...")
if 'url' in df_train.columns and 'url' in df_test.columns:
    urls_train = set(df_train['url'].dropna())
    urls_test  = set(df_test['url'].dropna())
    overlap    = len(urls_train & urls_test)
    pct        = overlap / max(len(urls_test), 1) * 100
    print(f"  URLs en train∩test: {overlap:,} ({pct:.1f}% del test)")
    print(f"  ✅ Mismo producto en distintos períodos es VÁLIDO")

# Verificar fechas
ts_col = 'timestamp'
if len(df_train) > 0 and len(df_test) > 0:
    max_tr = pd.to_datetime(df_train[ts_col], utc=True).max()
    min_te = pd.to_datetime(df_test[ts_col],  utc=True).min()
    print(f"  Max TRAIN: {max_tr}")
    print(f"  Min TEST:  {min_te}")
    if max_tr < min_te:
        print("  ✅ SPLIT TEMPORAL LIMPIO")
    else:
        print("  ❌ SOLAPAMIENTO TEMPORAL DETECTADO")

# ── Homogenizar dtypes finales ──────────────────────────────
print("\n[4/5] Homogenizando dtypes para parquet...")

def homogenizar(df):
    """Asegura que todas las columnas tengan dtype consistente."""
    for col in df.columns:
        if df[col].dtype == object:
            # Intentar numérico
            test_num = pd.to_numeric(df[col], errors='coerce')
            if test_num.notna().mean() > 0.5:
                df[col] = test_num
            else:
                # Mantener como string limpio
                df[col] = df[col].astype(str).replace({'nan': None, 'None': None, '': None})
    return df

df_train = homogenizar(df_train)
df_val   = homogenizar(df_val)
df_test  = homogenizar(df_test)

# ── Guardar ─────────────────────────────────────────────────
print("\n[5/5] Guardando splits...")
reporte = {
    "timestamp": datetime.now().isoformat(),
    "split_strategy": "temporal_anti_leakage_v2",
    "cortes": {
        "train_fin": CORTE_TRAIN_FIN,
        "val_fin":   CORTE_VAL_FIN
    },
    "filas": {},
    "rangos": {}
}

for nombre, df in [('train', df_train), ('val', df_val), ('test', df_test)]:
    if len(df) == 0:
        print(f"  ⚠️  {nombre}: VACÍO")
        continue

    # Intentar parquet, fallback a CSV
    out_pq  = OUT_DIR / f"{nombre}.parquet"
    out_csv = OUT_DIR / f"{nombre}.csv"

    try:
        df.to_parquet(out_pq, index=False, compression='snappy')
        size_mb = out_pq.stat().st_size / (1024*1024)
        print(f"  ✅ {out_pq}: {len(df):,} filas, {size_mb:.1f} MB [parquet]")
        saved_path = str(out_pq)
    except Exception as e:
        print(f"  ⚠️  Parquet falló ({e.__class__.__name__}: {str(e)[:60]})")
        print(f"      Guardando como CSV...")
        df.to_csv(out_csv, index=False, encoding='utf-8')
        size_mb = out_csv.stat().st_size / (1024*1024)
        print(f"  ✅ {out_csv}: {len(df):,} filas, {size_mb:.1f} MB [CSV]")
        saved_path = str(out_csv)

    # Rango temporal
    try:
        ts_parsed = pd.to_datetime(df['timestamp'], errors='coerce', utc=True)
        reporte["rangos"][nombre] = {
            "inicio": str(ts_parsed.min()),
            "fin":    str(ts_parsed.max())
        }
    except:
        pass

    reporte["filas"][nombre] = len(df)

reporte["filas"]["total"] = sum(reporte["filas"].values())

out_rep = Path("results/split_temporal_report.json")
out_rep.parent.mkdir(exist_ok=True)
with open(out_rep, 'w', encoding='utf-8') as f:
    json.dump(reporte, f, indent=2, default=str)

print(f"\n✅ Reporte: {out_rep}")
print("\n📊 RESUMEN FINAL:")
for k, v in reporte["filas"].items():
    print(f"  {k}: {v:,}")
print("\n🎯 PRÓXIMO PASO: ejecutar 03_feature_engineering_temporal.py")