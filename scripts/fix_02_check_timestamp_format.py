"""
fix_02_check_timestamp_format.py
Inspecciona el formato real del campo timestamp en el MASTER FULL.
Lee solo las primeras 1000 filas para ser rápido.
"""
import pandas as pd
from pathlib import Path

MASTER_PATH = Path("data/raw/MASTER_hardware_peru_FULL.csv")

print("=" * 60)
print("INSPECCIÓN DE TIMESTAMPS — MASTER FULL")
print("=" * 60)

# Leer solo header + primeras 1000 filas
df_sample = pd.read_csv(MASTER_PATH, nrows=1000, low_memory=False)

print(f"\nColumnas totales: {len(df_sample.columns)}")
print(f"Columnas: {list(df_sample.columns)}")

# Buscar columnas de fecha
date_candidates = []
for col in df_sample.columns:
    sample_vals = df_sample[col].dropna().head(5).tolist()
    col_lower = col.lower()
    if any(k in col_lower for k in ['date', 'time', 'at', 'fecha', 'ts', 'created', 'updated', 'scraped', 'batch']):
        date_candidates.append(col)
        print(f"\n  Columna candidata: '{col}'")
        print(f"    Tipo dtype: {df_sample[col].dtype}")
        print(f"    Valores muestra: {sample_vals}")

print("\n" + "=" * 40)
print("Muestra de primeras 3 filas (columnas de fecha):")
if date_candidates:
    print(df_sample[date_candidates].head(3).to_string())

# Intentar parsear con distintos formatos
print("\n" + "=" * 40)
print("Intentando parsear timestamps...")

for col in date_candidates:
    vals = df_sample[col].dropna().head(20)
    
    # Intento 1: automático
    try:
        parsed = pd.to_datetime(vals, utc=True, errors='coerce')
        n_ok = parsed.notna().sum()
        print(f"  '{col}' auto-parse: {n_ok}/20 OK | ejemplo: {parsed.dropna().iloc[0] if n_ok > 0 else 'FALLO'}")
    except Exception as e:
        print(f"  '{col}' auto-parse ERROR: {e}")
    
    # Intento 2: formato ISO
    try:
        parsed = pd.to_datetime(vals, format='ISO8601', utc=True, errors='coerce')
        n_ok = parsed.notna().sum()
        print(f"  '{col}' ISO8601:    {n_ok}/20 OK")
    except Exception as e:
        print(f"  '{col}' ISO8601 ERROR: {e}")
    
    # Intento 3: formato mixto
    try:
        parsed = pd.to_datetime(vals, format='mixed', utc=True, errors='coerce')
        n_ok = parsed.notna().sum()
        print(f"  '{col}' mixed:      {n_ok}/20 OK")
    except Exception as e:
        print(f"  '{col}' mixed ERROR: {e}")

# Revisar batch_id como fuente de fecha
if 'batch_id' in df_sample.columns:
    print("\n" + "=" * 40)
    print("Revisando batch_id como fuente de fecha:")
    batch_samples = df_sample['batch_id'].dropna().head(10).tolist()
    print(f"  Ejemplos: {batch_samples}")
    # batch_id suele ser tipo: batch_20261113_051742_coolbox_pe
    import re
    dates_from_batch = []
    for b in batch_samples:
        m = re.search(r'(\d{8})_(\d{6})', str(b))
        if m:
            dates_from_batch.append(f"{m.group(1)}_{m.group(2)}")
    print(f"  Fechas extraídas: {dates_from_batch}")

print("\n✅ Inspección completa. Revisar el formato correcto arriba.")
print("=" * 60)