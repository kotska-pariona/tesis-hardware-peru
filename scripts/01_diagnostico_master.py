"""
SCRIPT 01 — Diagnóstico completo del MASTER
Ejecutar: python scripts/01_diagnostico_master.py
Tiempo estimado: 5-10 min (lee 2 GB en chunks)
"""
import pandas as pd
import numpy as np
from pathlib import Path
import json
from datetime import datetime

MASTER_PATH = "data/raw/MASTER_hardware_peru.csv"
OUT_PATH    = "results/diagnostico_master_20261210.json"
Path("results").mkdir(exist_ok=True)

print("=" * 60)
print("DIAGNÓSTICO MASTER — HDS-ROI")
print("=" * 60)

# ── 1. Leer en chunks para no explotar RAM ──────────────────
print("\n[1/6] Leyendo MASTER en chunks de 500k filas...")
chunks = []
col_counts = {}
total_rows = 0
fuentes = {}
fechas_min, fechas_max = [], []

for i, chunk in enumerate(pd.read_csv(
    MASTER_PATH,
    chunksize=500_000,
    encoding='utf-8',
    on_bad_lines='skip',
    low_memory=False
)):
    total_rows += len(chunk)
    if i == 0:
        cols = list(chunk.columns)
        print(f"  Columnas detectadas: {len(cols)}")
        print(f"  Primeras cols: {cols[:10]}")

    # Timestamp
    if 'timestamp' in chunk.columns:
        chunk['timestamp'] = pd.to_datetime(chunk['timestamp'], errors='coerce')
        valid_ts = chunk['timestamp'].dropna()
        if len(valid_ts) > 0:
            fechas_min.append(valid_ts.min())
            fechas_max.append(valid_ts.max())

    # Fuentes
    if 'source' in chunk.columns:
        src_counts = chunk['source'].value_counts()
        for src, cnt in src_counts.items():
            fuentes[src] = fuentes.get(src, 0) + cnt

    # Completitud columnas críticas
    criticas = ['source','batch_id','title','price_usd','timestamp','url']
    for col in criticas:
        if col in chunk.columns:
            notnull = chunk[col].notna().sum()
            col_counts[col] = col_counts.get(col, 0) + notnull

    print(f"  Chunk {i+1}: {total_rows:,} filas acumuladas", end='\r')

print(f"\n  TOTAL FILAS: {total_rows:,}")

# ── 2. Rango temporal ───────────────────────────────────────
print("\n[2/6] Analizando rango temporal...")
ts_min = min(fechas_min) if fechas_min else None
ts_max = max(fechas_max) if fechas_max else None
print(f"  Desde: {ts_min}")
print(f"  Hasta: {ts_max}")
if ts_min and ts_max:
    dias = (ts_max - ts_min).days
    meses = dias / 30
    print(f"  Cobertura: {dias} días ({meses:.1f} meses)")

# ── 3. Completitud columnas críticas ───────────────────────
print("\n[3/6] Completitud columnas críticas...")
for col, cnt in col_counts.items():
    pct = cnt / total_rows * 100
    status = "✅" if pct >= 95 else ("⚠️" if pct >= 90 else "❌")
    print(f"  {status} {col}: {pct:.2f}% ({cnt:,}/{total_rows:,})")

# ── 4. Distribución por fuente ──────────────────────────────
print("\n[4/6] Distribución por fuente...")
for src, cnt in sorted(fuentes.items(), key=lambda x: -x[1])[:15]:
    pct = cnt / total_rows * 100
    print(f"  {src}: {cnt:,} ({pct:.1f}%)")

# ── 5. Distribución temporal por mes ───────────────────────
print("\n[5/6] Leyendo muestra para distribución mensual...")
df_sample = pd.read_csv(
    MASTER_PATH,
    nrows=200_000,
    encoding='utf-8',
    on_bad_lines='skip',
    low_memory=False
)
if 'timestamp' in df_sample.columns:
    df_sample['timestamp'] = pd.to_datetime(df_sample['timestamp'], errors='coerce')
    dist_mes = df_sample.groupby(
        df_sample['timestamp'].dt.to_period('M')
    ).size()
    print("  Distribución mensual (muestra 200k):")
    for mes, cnt in dist_mes.items():
        print(f"    {mes}: {cnt:,}")

# ── 6. Verificar splits actuales ───────────────────────────
print("\n[6/6] Verificando splits actuales...")
splits_info = {}
for split in ['train', 'val', 'test']:
    for base in ['data/splits', 'data/features', 'data/processed_v27b']:
        p = Path(f"{base}/{split}.csv")
        if p.exists():
            # Leer solo header + 5 filas para ver columnas y fechas
            df_head = pd.read_csv(p, nrows=5, encoding='utf-8', on_bad_lines='skip')
            size_mb = p.stat().st_size / (1024*1024)
            splits_info[f"{base}/{split}"] = {
                "size_mb": round(size_mb, 1),
                "cols": list(df_head.columns)[:10]
            }
            print(f"  {p}: {size_mb:.1f} MB, cols: {list(df_head.columns)[:8]}")

# ── Guardar reporte ─────────────────────────────────────────
reporte = {
    "timestamp": datetime.now().isoformat(),
    "total_filas": total_rows,
    "rango_temporal": {
        "inicio": str(ts_min),
        "fin": str(ts_max),
        "dias": (ts_max - ts_min).days if ts_min and ts_max else None
    },
    "completitud_criticas": {
        col: round(cnt/total_rows*100, 2)
        for col, cnt in col_counts.items()
    },
    "fuentes": dict(sorted(fuentes.items(), key=lambda x: -x[1])[:20]),
    "splits_encontrados": splits_info
}

with open(OUT_PATH, 'w', encoding='utf-8') as f:
    json.dump(reporte, f, indent=2, ensure_ascii=False, default=str)

print(f"\n✅ Reporte guardado en: {OUT_PATH}")
print("\n🎯 PRÓXIMO PASO: ejecutar 02_rebuild_master_temporal.py")