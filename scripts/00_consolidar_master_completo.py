"""
SCRIPT 00 — Consolidar batches de diciembre en el MASTER
Ejecutar PRIMERO: python scripts/00_consolidar_master_completo.py

Agrega todos los batches de data/raw/ que NO están en el MASTER actual
(el MASTER llega hasta 2026-11-12, los batches llegan hasta 2026-12-10)

Resultado: MASTER_hardware_peru_FULL.csv con ~6 meses completos
"""
import pandas as pd
import numpy as np
from pathlib import Path
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

RAW_DIR     = Path("data/raw")
MASTER_PATH = RAW_DIR / "MASTER_hardware_peru.csv"
OUT_PATH    = RAW_DIR / "MASTER_hardware_peru_FULL.csv"
REPORT_PATH = Path("results/consolidacion_master_report.json")
Path("results").mkdir(exist_ok=True)

# Fecha de corte: el MASTER llega hasta 2026-11-12
MASTER_HASTA = "2026-11-12"

print("=" * 60)
print("CONSOLIDACIÓN MASTER COMPLETO — HDS-ROI")
print("=" * 60)
print(f"  MASTER actual: {MASTER_PATH} ({MASTER_PATH.stat().st_size/1024/1024/1024:.2f} GB)")
print(f"  Destino: {OUT_PATH}")
print()

# ── Detectar columnas del MASTER ────────────────────────────
print("[1/5] Leyendo header del MASTER...")
df_head = pd.read_csv(MASTER_PATH, nrows=5, encoding='utf-8',
                      on_bad_lines='skip', low_memory=False)
COLS_MASTER = list(df_head.columns)
print(f"  Columnas MASTER: {len(COLS_MASTER)}")
print(f"  Primeras: {COLS_MASTER[:8]}")

# ── Identificar batches nuevos (post 2026-11-12) ─────────────
print("\n[2/5] Identificando batches nuevos...")

# Batches individuales por fuente (formato: batch_YYYYMMDD_HHMMSS_fuente.csv)
batch_files = sorted(RAW_DIR.glob("batch_2026*.csv"))
# También los batch_24h
batch_24h   = sorted(RAW_DIR.glob("batch_24h_*.csv"))

# Filtrar solo los que tienen fecha > 2026-11-12
nuevos = []
for f in batch_files + batch_24h:
    # Extraer fecha del nombre
    name = f.stem
    # Buscar patrón YYYYMMDD
    import re
    match = re.search(r'(\d{8})', name)
    if match:
        fecha_str = match.group(1)
        try:
            fecha = pd.to_datetime(fecha_str, format='%Y%m%d')
            if fecha > pd.to_datetime(MASTER_HASTA):
                nuevos.append((fecha, f))
        except:
            pass

nuevos.sort(key=lambda x: x[0])
print(f"  Batches post {MASTER_HASTA}: {len(nuevos)}")
for fecha, f in nuevos[:5]:
    size_mb = f.stat().st_size / (1024*1024)
    print(f"    {fecha.date()}: {f.name} ({size_mb:.1f} MB)")
if len(nuevos) > 5:
    print(f"    ... y {len(nuevos)-5} más")

# ── Leer y normalizar batches nuevos ────────────────────────
print(f"\n[3/5] Procesando {len(nuevos)} batches nuevos...")

# Mapeo de columnas comunes entre batches y MASTER
COL_MAP = {
    'scraped_at':       'timestamp',
    'price':            'price_pen',
    'name':             'title',
    'link':             'url',
    'product_url':      'url',
    'product_name':     'title',
    'product_price':    'price_pen',
}

nuevos_chunks = []
total_nuevas = 0
errores = []

for fecha, f in nuevos:
    try:
        df = pd.read_csv(f, encoding='utf-8', on_bad_lines='skip',
                         low_memory=False)
        if len(df) == 0:
            continue

        # Renombrar columnas si es necesario
        df = df.rename(columns=COL_MAP)

        # Agregar timestamp si no existe
        if 'timestamp' not in df.columns and 'scraped_at' not in df.columns:
            df['timestamp'] = fecha.isoformat()

        # Agregar batch_id desde nombre de archivo
        if 'batch_id' not in df.columns:
            df['batch_id'] = f.stem

        # Agregar source desde nombre de archivo si no existe
        if 'source' not in df.columns:
            # Extraer fuente del nombre: batch_YYYYMMDD_HHMMSS_FUENTE.csv
            parts = f.stem.split('_')
            source_guess = parts[-1] if len(parts) > 2 else 'unknown'
            df['source'] = source_guess

        # Alinear columnas con el MASTER
        # Agregar columnas faltantes como NaN
        for col in COLS_MASTER:
            if col not in df.columns:
                df[col] = np.nan

        # Mantener solo columnas del MASTER
        df = df[[c for c in COLS_MASTER if c in df.columns]]

        # Agregar columnas faltantes
        for col in COLS_MASTER:
            if col not in df.columns:
                df[col] = np.nan

        df = df[COLS_MASTER]

        nuevos_chunks.append(df)
        total_nuevas += len(df)

    except Exception as e:
        errores.append({'archivo': str(f), 'error': str(e)})

print(f"  Filas nuevas procesadas: {total_nuevas:,}")
print(f"  Errores: {len(errores)}")

if total_nuevas == 0:
    print("\n  ⚠️  No se encontraron filas nuevas para agregar.")
    print("  Posibles causas:")
    print("    - Los batches de diciembre ya están en el MASTER")
    print("    - Los batches no tienen el formato esperado")
    print("\n  Verificando fechas en batches de diciembre...")
    for fecha, f in nuevos[:3]:
        try:
            df_test = pd.read_csv(f, nrows=3, encoding='utf-8',
                                  on_bad_lines='skip', low_memory=False)
            print(f"    {f.name}: cols={list(df_test.columns)[:5]}")
        except Exception as e:
            print(f"    {f.name}: ERROR {e}")

# ── Crear MASTER FULL ────────────────────────────────────────
print(f"\n[4/5] Creando MASTER FULL...")

if total_nuevas > 0:
    df_nuevos = pd.concat(nuevos_chunks, ignore_index=True)

    # Escribir MASTER original + nuevos en streaming
    print(f"  Copiando MASTER original ({MASTER_PATH.stat().st_size/1024/1024/1024:.2f} GB)...")

    # Estrategia: copiar MASTER original y luego append
    import shutil
    shutil.copy2(MASTER_PATH, OUT_PATH)
    print(f"  ✅ MASTER original copiado")

    # Append de nuevos registros
    print(f"  Appending {total_nuevas:,} filas nuevas...")
    df_nuevos.to_csv(OUT_PATH, mode='a', header=False, index=False, encoding='utf-8')
    print(f"  ✅ MASTER FULL creado: {OUT_PATH.stat().st_size/1024/1024/1024:.2f} GB")

    # Verificar rango temporal
    print(f"\n  Verificando rango temporal del MASTER FULL...")
    # Leer solo últimas filas para verificar
    df_tail = df_nuevos.copy()
    if 'timestamp' in df_tail.columns:
        df_tail['timestamp'] = pd.to_datetime(df_tail['timestamp'], errors='coerce')
        ts_max = df_tail['timestamp'].max()
        print(f"  Timestamp máximo en nuevos: {ts_max}")

else:
    print("  ⚠️  Sin datos nuevos — usando MASTER original como FULL")
    import shutil
    shutil.copy2(MASTER_PATH, OUT_PATH)

# ── Reporte ─────────────────────────────────────────────────
print(f"\n[5/5] Generando reporte...")

# Contar filas del MASTER FULL
print("  Contando filas del MASTER FULL (puede tomar 2-3 min)...")
n_filas_full = sum(1 for _ in open(OUT_PATH, 'r', encoding='utf-8',
                                    errors='ignore')) - 1  # -1 header

reporte = {
    "timestamp": datetime.now().isoformat(),
    "master_original": {
        "path": str(MASTER_PATH),
        "size_gb": round(MASTER_PATH.stat().st_size/1024/1024/1024, 3),
        "hasta": MASTER_HASTA
    },
    "master_full": {
        "path": str(OUT_PATH),
        "size_gb": round(OUT_PATH.stat().st_size/1024/1024/1024, 3),
        "n_filas": n_filas_full
    },
    "batches_nuevos": {
        "n_archivos": len(nuevos),
        "n_filas": total_nuevas,
        "errores": len(errores)
    },
    "errores_detalle": errores[:10]
}

with open(REPORT_PATH, 'w', encoding='utf-8') as f:
    json.dump(reporte, f, indent=2, default=str)

print(f"\n✅ Reporte: {REPORT_PATH}")
print(f"\n📊 RESUMEN:")
print(f"  MASTER original: {MASTER_PATH.stat().st_size/1024/1024/1024:.2f} GB")
print(f"  MASTER FULL:     {OUT_PATH.stat().st_size/1024/1024/1024:.2f} GB")
print(f"  Filas nuevas:    {total_nuevas:,}")
print(f"  Filas totales:   {n_filas_full:,}")
print()
print("🎯 PRÓXIMO PASO: actualizar MASTER_PATH en 02_rebuild_master_temporal.py")
print(f"   Cambiar: MASTER_PATH = 'data/raw/MASTER_hardware_peru_FULL.csv'")