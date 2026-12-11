"""
fix_03_rebuild_split_v3.py
Rebuild del split temporal con manejo robusto de timestamps.

Estrategia:
  - Intenta múltiples formatos de timestamp
  - Fallback: extrae fecha del batch_id si scraped_at falla
  - Nuevo split: TRAIN jul→oct15, VAL oct16→nov15, TEST nov16→dic10
  - Guarda en data/master_temporal_v2/

EJECUTAR DESPUÉS de fix_02 para saber el formato correcto.
"""
import pandas as pd
import numpy as np
import json
import re
from pathlib import Path
from datetime import datetime

MASTER_PATH = Path("data/raw/MASTER_hardware_peru_FULL.csv")
OUT_DIR     = Path("data/master_temporal_v2")
RESULTS_DIR = Path("results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_END = pd.Timestamp("2026-10-15 23:59:59", tz="UTC")
VAL_END   = pd.Timestamp("2026-11-15 23:59:59", tz="UTC")
CHUNK_SIZE = 300_000

NUM_COLS = ['price_pen', 'original_price', 'discount_pct', 'rating',
            'review_count', 'price_usd', 'shipping_cost']
STR_COLS = ['source', 'title', 'brand', 'category', 'hw_type',
            'item_id', 'url', 'seller']

def parse_timestamp_robust(series: pd.Series) -> pd.Series:
    """
    Intenta parsear timestamps con múltiples estrategias.
    Fallback: extrae del batch_id.
    """
    # Estrategia 1: parseo automático
    result = pd.to_datetime(series, utc=True, errors='coerce')
    n_ok = result.notna().sum()
    
    if n_ok / max(len(series), 1) > 0.5:
        return result
    
    # Estrategia 2: formato ISO8601
    try:
        result2 = pd.to_datetime(series, format='ISO8601', utc=True, errors='coerce')
        if result2.notna().sum() > n_ok:
            return result2
    except Exception:
        pass
    
    # Estrategia 3: formato mixto
    try:
        result3 = pd.to_datetime(series, format='mixed', utc=True, errors='coerce')
        if result3.notna().sum() > n_ok:
            return result3
    except Exception:
        pass
    
    return result


def extract_ts_from_batch_id(batch_series: pd.Series) -> pd.Series:
    """
    Extrae timestamp del batch_id.
    Formato esperado: batch_20261113_051742_source
    """
    def parse_one(b):
        if pd.isna(b):
            return pd.NaT
        m = re.search(r'(\d{8})_(\d{6})', str(b))
        if m:
            try:
                dt_str = f"{m.group(1)}{m.group(2)}"
                return pd.Timestamp(dt_str, tz='UTC')
            except Exception:
                return pd.NaT
        return pd.NaT
    
    return batch_series.apply(parse_one)


print("=" * 60)
print("REBUILD SPLIT TEMPORAL v3 — HDS-ROI")
print(f"  TRAIN: jul-2026 → {TRAIN_END.date()}")
print(f"  VAL:   {TRAIN_END.date()} → {VAL_END.date()}")
print(f"  TEST:  {VAL_END.date()} → dic-10-2026")
print("=" * 60)

train_chunks, val_chunks, test_chunks = [], [], []
total_rows = 0
ts_ok_total = 0
ts_batch_total = 0

print("\n[1/4] Leyendo y clasificando MASTER FULL...")

for i, chunk in enumerate(pd.read_csv(
    MASTER_PATH,
    chunksize=CHUNK_SIZE,
    low_memory=False,
    on_bad_lines='skip'
)):
    chunk = chunk.copy()
    
    # ── Parsear timestamp ──────────────────────
    ts_col = None
    for c in ['scraped_at', 'timestamp', 'fecha', 'created_at']:
        if c in chunk.columns:
            ts_col = c
            break
    
    if ts_col:
        chunk['timestamp'] = parse_timestamp_robust(chunk[ts_col])
    else:
        chunk['timestamp'] = pd.NaT
    
    # Fallback: usar batch_id si timestamp falla
    n_nat = chunk['timestamp'].isna().sum()
    if n_nat > 0 and 'batch_id' in chunk.columns:
        ts_from_batch = extract_ts_from_batch_id(chunk['batch_id'])
        chunk.loc[chunk['timestamp'].isna(), 'timestamp'] = ts_from_batch[chunk['timestamp'].isna()]
    
    n_ok_chunk = chunk['timestamp'].notna().sum()
    n_batch_chunk = (chunk['timestamp'].notna().sum() - 
                     (chunk[ts_col].notna().sum() if ts_col else 0))
    ts_ok_total += n_ok_chunk
    
    # Descartar filas sin timestamp
    chunk = chunk.dropna(subset=['timestamp'])
    
    if len(chunk) == 0:
        continue
    
    # ── Limpiar numéricos ──────────────────────
    for col in NUM_COLS:
        if col in chunk.columns:
            chunk[col] = pd.to_numeric(chunk[col], errors='coerce')
    
    # ── Limpiar strings ────────────────────────
    for col in STR_COLS:
        if col in chunk.columns:
            chunk[col] = chunk[col].astype(str).replace('nan', np.nan)
    
    # ── Clasificar en splits ───────────────────
    mask_train = chunk['timestamp'] <= TRAIN_END
    mask_val   = (chunk['timestamp'] > TRAIN_END) & (chunk['timestamp'] <= VAL_END)
    mask_test  = chunk['timestamp'] > VAL_END
    
    if mask_train.sum() > 0:
        train_chunks.append(chunk[mask_train].copy())
    if mask_val.sum() > 0:
        val_chunks.append(chunk[mask_val].copy())
    if mask_test.sum() > 0:
        test_chunks.append(chunk[mask_test].copy())
    
    total_rows += len(chunk)
    
    if (i + 1) % 5 == 0:
        n_tr = sum(len(c) for c in train_chunks)
        n_va = sum(len(c) for c in val_chunks)
        n_te = sum(len(c) for c in test_chunks)
        ts_range = f"{chunk['timestamp'].min().date()}→{chunk['timestamp'].max().date()}"
        print(f"  Chunk {i+1:2d}: total={total_rows:,} | "
              f"train={n_tr:,} val={n_va:,} test={n_te:,} | ts={ts_range}")

print(f"\n  Timestamps parseados OK: {ts_ok_total:,}/{total_rows:,}")

# ── Verificar que hay datos en los 3 splits ────
if not train_chunks:
    raise ValueError("❌ TRAIN vacío. Revisar formato de timestamp con fix_02.")
if not val_chunks:
    raise ValueError("❌ VAL vacío. Ajustar TRAIN_END.")
if not test_chunks:
    raise ValueError("❌ TEST vacío. Ajustar VAL_END.")

print("\n[2/4] Concatenando splits...")
df_train = pd.concat(train_chunks, ignore_index=True)
df_val   = pd.concat(val_chunks,   ignore_index=True)
df_test  = pd.concat(test_chunks,  ignore_index=True)

n_train = len(df_train)
n_val   = len(df_val)
n_test  = len(df_test)
total   = n_train + n_val + n_test

print(f"  TRAIN: {n_train:,} ({100*n_train/total:.1f}%)")
print(f"  VAL:   {n_val:,}   ({100*n_val/total:.1f}%)")
print(f"  TEST:  {n_test:,}  ({100*n_test/total:.1f}%)")

# ── Distribución de fuentes ────────────────────
print("\n  Fuentes por split:")
for name, df in [("TRAIN", df_train), ("VAL", df_val), ("TEST", df_test)]:
    if 'source' in df.columns:
        src = df['source'].value_counts().head(8)
        print(f"  [{name}]")
        for s, c in src.items():
            pct = 100 * c / len(df)
            print(f"    {s:<30} {c:>8,}  ({pct:.1f}%)")

# ── Anti-leakage ───────────────────────────────
print("\n[3/4] Verificando anti-leakage...")
max_train = df_train['timestamp'].max()
min_val   = df_val['timestamp'].min()
min_test  = df_test['timestamp'].min()
print(f"  Max TRAIN: {max_train}")
print(f"  Min VAL:   {min_val}")
print(f"  Min TEST:  {min_test}")

if max_train > TRAIN_END:
    print(f"  ⚠️  Max TRAIN supera TRAIN_END por {max_train - TRAIN_END}")
else:
    print("  ✅ SPLIT TEMPORAL LIMPIO")

# ── Guardar ────────────────────────────────────
print("\n[4/4] Guardando splits v2...")

# Homogenizar dtypes para parquet
for df in [df_train, df_val, df_test]:
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].astype(str)

df_train.to_parquet(OUT_DIR / "train.parquet", index=False)
df_val.to_parquet(  OUT_DIR / "val.parquet",   index=False)
df_test.to_parquet( OUT_DIR / "test.parquet",  index=False)

print(f"  ✅ {OUT_DIR}/train.parquet: {n_train:,} filas")
print(f"  ✅ {OUT_DIR}/val.parquet:   {n_val:,} filas")
print(f"  ✅ {OUT_DIR}/test.parquet:  {n_test:,} filas")

# ── Reporte ────────────────────────────────────
report = {
    "timestamp": datetime.now().isoformat(),
    "split_v3": {
        "train_end": str(TRAIN_END),
        "val_end":   str(VAL_END),
    },
    "counts": {"train": n_train, "val": n_val, "test": n_test, "total": total},
    "ratios": {
        "train_pct": round(100*n_train/total, 1),
        "val_pct":   round(100*n_val/total, 1),
        "test_pct":  round(100*n_test/total, 1),
    },
    "sources_train": df_train['source'].value_counts().to_dict() if 'source' in df_train.columns else {},
    "sources_val":   df_val['source'].value_counts().to_dict()   if 'source' in df_val.columns else {},
    "sources_test":  df_test['source'].value_counts().to_dict()  if 'source' in df_test.columns else {},
}
with open(RESULTS_DIR / "split_temporal_v3_report.json", "w") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

print(f"\n✅ Reporte: results/split_temporal_v3_report.json")
print("\n🎯 PRÓXIMO PASO:")
print("  python scripts/03_feature_engineering_temporal.py")
print("  (editar línea SPLITS_DIR = 'data/master_temporal_v2')")
print("=" * 60)