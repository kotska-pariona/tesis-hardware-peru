"""
fix_01_nuevo_split_temporal.py
Redistribuye el split temporal para que TODAS las fuentes
tengan representación suficiente en TRAIN.

Nuevo split propuesto (basado en 7.8M filas, jul→dic 2026):
  TRAIN: julio-2026 → 2026-10-15  (~60%)
  VAL:   16-oct     → 2026-11-15  (~15%)
  TEST:  16-nov     → 2026-12-10  (~25%)

Esto asegura que importacion/ebay (que llegaron en oct-dic)
tengan datos en TRAIN.
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
from datetime import datetime

MASTER_PATH  = Path("data/raw/MASTER_hardware_peru_FULL.csv")
OUT_DIR      = Path("data/master_temporal_v2")
RESULTS_DIR  = Path("results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── NUEVO SPLIT ──────────────────────────────
TRAIN_END = pd.Timestamp("2026-10-15", tz="UTC")
VAL_END   = pd.Timestamp("2026-11-15", tz="UTC")
# TEST_END  = max disponible (~2026-12-10)
# ─────────────────────────────────────────────

CHUNK_SIZE = 500_000

NUM_COLS = ['price_pen', 'original_price', 'discount_pct', 'rating',
            'review_count', 'price_usd', 'shipping_cost']
STR_COLS = ['source', 'title', 'brand', 'category', 'hw_type',
            'item_id', 'url', 'seller']

print("=" * 60)
print("REBUILD SPLIT TEMPORAL v2 — HDS-ROI")
print(f"  TRAIN: julio → {TRAIN_END.date()}")
print(f"  VAL:   {TRAIN_END.date()} → {VAL_END.date()}")
print(f"  TEST:  {VAL_END.date()} → dic-10")
print("=" * 60)

train_chunks, val_chunks, test_chunks = [], [], []
total_rows = 0

print("\n[1/3] Leyendo y clasificando MASTER FULL...")

for i, chunk in enumerate(pd.read_csv(
    MASTER_PATH,
    chunksize=CHUNK_SIZE,
    low_memory=False,
    on_bad_lines='skip'
)):
    # Parsear timestamp
    ts_col = None
    for c in ['scraped_at', 'timestamp', 'fecha']:
        if c in chunk.columns:
            ts_col = c
            break
    
    if ts_col is None:
        continue
    
    chunk['timestamp'] = pd.to_datetime(chunk[ts_col], utc=True, errors='coerce')
    chunk = chunk.dropna(subset=['timestamp'])
    
    # Limpiar numéricos
    for col in NUM_COLS:
        if col in chunk.columns:
            chunk[col] = pd.to_numeric(chunk[col], errors='coerce')
    
    # Limpiar strings
    for col in STR_COLS:
        if col in chunk.columns:
            chunk[col] = chunk[col].astype(str).replace('nan', np.nan)
    
    # Clasificar
    mask_train = chunk['timestamp'] <= TRAIN_END
    mask_val   = (chunk['timestamp'] > TRAIN_END) & (chunk['timestamp'] <= VAL_END)
    mask_test  = chunk['timestamp'] > VAL_END
    
    if mask_train.sum() > 0:
        train_chunks.append(chunk[mask_train])
    if mask_val.sum() > 0:
        val_chunks.append(chunk[mask_val])
    if mask_test.sum() > 0:
        test_chunks.append(chunk[mask_test])
    
    total_rows += len(chunk)
    if (i + 1) % 5 == 0:
        print(f"  Chunk {i+1}: total={total_rows:,} | "
              f"train={sum(len(c) for c in train_chunks):,} "
              f"val={sum(len(c) for c in val_chunks):,} "
              f"test={sum(len(c) for c in test_chunks):,}")

print("\n[2/3] Concatenando splits...")
df_train = pd.concat(train_chunks, ignore_index=True)
df_val   = pd.concat(val_chunks,   ignore_index=True)
df_test  = pd.concat(test_chunks,  ignore_index=True)

n_train, n_val, n_test = len(df_train), len(df_val), len(df_test)
total = n_train + n_val + n_test

print(f"  TRAIN: {n_train:,} ({100*n_train/total:.1f}%)")
print(f"  VAL:   {n_val:,}   ({100*n_val/total:.1f}%)")
print(f"  TEST:  {n_test:,}  ({100*n_test/total:.1f}%)")

# Verificar fuentes en cada split
print("\n  Distribución de fuentes:")
for name, df in [("TRAIN", df_train), ("VAL", df_val), ("TEST", df_test)]:
    if 'source' in df.columns:
        src = df['source'].value_counts().head(8)
        print(f"  [{name}]")
        for s, c in src.items():
            print(f"    {s:<30} {c:>8,}")

# Verificar anti-leakage
print("\n[2b] Verificando anti-leakage...")
max_train = df_train['timestamp'].max()
min_val   = df_val['timestamp'].min()
min_test  = df_test['timestamp'].min()
print(f"  Max TRAIN: {max_train}")
print(f"  Min VAL:   {min_val}")
print(f"  Min TEST:  {min_test}")
assert max_train <= TRAIN_END, "❌ LEAKAGE en TRAIN→VAL"
assert min_test  >= VAL_END,   "❌ LEAKAGE en VAL→TEST"
print("  ✅ SPLIT TEMPORAL LIMPIO")

print("\n[3/3] Guardando splits v2...")

# Homogenizar dtypes para parquet
for df in [df_train, df_val, df_test]:
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype(str)

df_train.to_parquet(OUT_DIR / "train.parquet", index=False)
df_val.to_parquet(  OUT_DIR / "val.parquet",   index=False)
df_test.to_parquet( OUT_DIR / "test.parquet",  index=False)

print(f"  ✅ {OUT_DIR}/train.parquet: {n_train:,} filas")
print(f"  ✅ {OUT_DIR}/val.parquet:   {n_val:,} filas")
print(f"  ✅ {OUT_DIR}/test.parquet:  {n_test:,} filas")

# Reporte
report = {
    "timestamp": datetime.now().isoformat(),
    "split_v2": {
        "train_end": str(TRAIN_END.date()),
        "val_end":   str(VAL_END.date()),
    },
    "counts": {
        "train": n_train, "val": n_val, "test": n_test, "total": total
    },
    "ratios": {
        "train_pct": round(100*n_train/total, 1),
        "val_pct":   round(100*n_val/total, 1),
        "test_pct":  round(100*n_test/total, 1),
    }
}
with open(RESULTS_DIR / "split_temporal_v2_report.json", "w") as f:
    json.dump(report, f, indent=2)

print(f"\n✅ Reporte: results/split_temporal_v2_report.json")
print("\n🎯 PRÓXIMO PASO:")
print("  1. python scripts/03b_feature_engineering_v2.py  (apuntar a master_temporal_v2)")
print("  2. python scripts/05a_extract_brand_series_model.py  (con nuevos splits)")
print("  3. python scripts/05b_train_lgbm_v29_sku.py")
print("=" * 60)