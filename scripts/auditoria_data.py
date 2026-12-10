"""
HDS-ROI v6.2 — Auditoría completa de datos
Archivo: scripts/auditoria_data.py
Fecha  : 2026-12-09
Propósito:
  - Resolver B1: datos reales para HE5
  - Resolver B2: período real de recolección
  - Resolver B5: n SKUs reales (80 vs 178)
  - Confirmar cadencia scraping (307 ciclos)
  - Confirmar columnas para ETL OE1
"""

import os
import glob
import json
import datetime
import pandas as pd
import numpy as np

# ============================================================
# RUTA BASE — D:\tesis-hardware-peru
# ============================================================
BASE_DIR = r"D:\tesis-hardware-peru"
DATA_DIR = os.path.join(BASE_DIR, "data")

# ============================================================
# UTILIDADES
# ============================================================
SEP = "=" * 65

def sep(titulo=""):
    print(f"\n{SEP}")
    if titulo:
        print(f"  {titulo}")
        print(SEP)

def subsep(titulo):
    print(f"\n  {'─'*55}")
    print(f"  {titulo}")
    print(f"  {'─'*55}")

# ============================================================
# 1. ESTRUCTURA DE CARPETAS
# ============================================================
def auditar_estructura():
    sep("1. ESTRUCTURA DE CARPETAS — data/")
    if not os.path.exists(DATA_DIR):
        print(f"  [ERROR] No existe: {DATA_DIR}")
        return

    for root, dirs, files in os.walk(DATA_DIR):
        # Nivel relativo
        nivel = root.replace(DATA_DIR, "").count(os.sep)
        if nivel > 4:
            continue
        indent  = "  " + "│   " * nivel + "├── "
        ruta_rel = os.path.relpath(root, DATA_DIR)
        print(f"{indent}{ruta_rel}/")
        for f in sorted(files)[:20]:
            fpath = os.path.join(root, f)
            size  = os.path.getsize(fpath)
            unit  = "KB" if size < 1_048_576 else "MB"
            sval  = size/1024 if size < 1_048_576 else size/1_048_576
            subindent = "  " + "│   " * (nivel+1) + "├── "
            print(f"{subindent}{f}  ({sval:.1f} {unit})")
        if len(files) > 20:
            print(f"  {'│   '*(nivel+1)}... y {len(files)-20} más")

# ============================================================
# 2. INVENTARIO DE ARCHIVOS DE DATOS
# ============================================================
def inventario_archivos():
    sep("2. INVENTARIO DE ARCHIVOS DE DATOS")

    extensiones = ["*.csv", "*.json", "*.parquet",
                   "*.xlsx", "*.pkl", "*.feather"]
    encontrados = []

    for ext in extensiones:
        patron = os.path.join(DATA_DIR, "**", ext)
        archivos = glob.glob(patron, recursive=True)
        encontrados.extend(archivos)

    # También buscar en results/ y scripts/
    for carpeta in ["results", "scripts", "models"]:
        for ext in ["*.csv", "*.json", "*.parquet"]:
            patron = os.path.join(BASE_DIR, carpeta, "**", ext)
            archivos = glob.glob(patron, recursive=True)
            encontrados.extend(archivos)

    if not encontrados:
        print("  [WARN] No se encontraron archivos de datos.")
        print(f"  Buscado en: {DATA_DIR}")
        return []

    print(f"  Total archivos encontrados: {len(encontrados)}\n")
    for f in sorted(encontrados):
        size = os.path.getsize(f)
        unit = "KB" if size < 1_048_576 else "MB"
        sval = size/1024 if size < 1_048_576 else size/1_048_576
        rel  = os.path.relpath(f, BASE_DIR)
        print(f"  [{unit:2s} {sval:7.1f}]  {rel}")

    return encontrados

# ============================================================
# 3. ANÁLISIS PROFUNDO DE CADA CSV
# ============================================================
def analizar_csv(filepath):
    rel = os.path.relpath(filepath, BASE_DIR)
    subsep(f"CSV: {rel}")

    try:
        # Leer completo para estadísticos reales
        df = pd.read_csv(filepath, low_memory=False)
        n_filas = len(df)
        n_cols  = len(df.columns)
        size    = os.path.getsize(filepath)

        print(f"  Filas        : {n_filas:,}")
        print(f"  Columnas     : {n_cols}")
        print(f"  Tamaño       : {size/1024:.1f} KB")
        print(f"  Columnas     : {list(df.columns)}")
        print(f"  Dtypes       :")
        for col, dtype in df.dtypes.items():
            n_null = df[col].isna().sum()
            pct    = n_null/n_filas*100 if n_filas > 0 else 0
            print(f"    {col:<30} {str(dtype):<12} "
                  f"nulls={n_null:,} ({pct:.1f}%)")

        # ── Detectar columnas de fecha ──────────────────
        print(f"\n  Detección de columnas temporales:")
        cols_fecha = []
        for col in df.columns:
            col_l = col.lower()
            if any(k in col_l for k in
                   ['date','fecha','time','timestamp',
                    'dt','day','mes','year']):
                cols_fecha.append(col)
                try:
                    serie = pd.to_datetime(df[col], errors='coerce')
                    n_ok  = serie.notna().sum()
                    if n_ok > 0:
                        print(f"    ✅ {col}")
                        print(f"       Min  : {serie.min()}")
                        print(f"       Max  : {serie.max()}")
                        dias = (serie.max()-serie.min()).days
                        print(f"       Rango: {dias} días")
                        # Cadencia
                        diffs = serie.dropna().sort_values().diff()
                        med_h = diffs.median().total_seconds()/3600
                        print(f"       Cadencia mediana: "
                              f"{med_h:.1f} horas")
                        ciclos = n_ok
                        print(f"       N registros     : {ciclos:,}")
                except Exception as e:
                    print(f"    ⚠️  {col} → {e}")

        if not cols_fecha:
            print("    [WARN] No se detectaron columnas de fecha")

        # ── Detectar columna SKU/producto ───────────────
        print(f"\n  Detección de SKUs/productos:")
        cols_sku = []
        for col in df.columns:
            col_l = col.lower()
            if any(k in col_l for k in
                   ['sku','product','producto','item',
                    'asin','id','codigo','code','nombre',
                    'name','title','titulo']):
                cols_sku.append(col)
                n_uniq = df[col].nunique()
                print(f"    ✅ {col}: {n_uniq:,} únicos")

        if not cols_sku:
            # Buscar columna con alta cardinalidad (posible SKU)
            for col in df.select_dtypes(
                    include=['object']).columns[:5]:
                n_uniq = df[col].nunique()
                if n_uniq > 10:
                    print(f"    ❓ {col}: {n_uniq:,} únicos "
                          f"(posible SKU)")

        # ── Detectar columnas de precio ─────────────────
        print(f"\n  Detección de precios:")
        for col in df.columns:
            col_l = col.lower()
            if any(k in col_l for k in
                   ['price','precio','cost','costo',
                    'valor','value','usd','sol','pen']):
                try:
                    serie_num = pd.to_numeric(
                        df[col], errors='coerce')
                    n_ok = serie_num.notna().sum()
                    if n_ok > 0:
                        print(f"    ✅ {col}")
                        print(f"       Min={serie_num.min():.2f} "
                              f"Max={serie_num.max():.2f} "
                              f"Media={serie_num.mean():.2f}")
                except:
                    pass

        # ── Detectar columnas de riesgo/score ──────────
        print(f"\n  Detección de scores/riesgo:")
        for col in df.columns:
            col_l = col.lower()
            if any(k in col_l for k in
                   ['rj','risk','riesgo','score','obsolesc',
                    'demand','demanda','stock','inventory']):
                try:
                    serie_num = pd.to_numeric(
                        df[col], errors='coerce')
                    n_ok = serie_num.notna().sum()
                    if n_ok > 0:
                        print(f"    ✅ {col}")
                        print(f"       Min={serie_num.min():.4f} "
                              f"Max={serie_num.max():.4f} "
                              f"Media={serie_num.mean():.4f}")
                except:
                    pass

        # ── Muestra de primeras filas ───────────────────
        print(f"\n  Primeras 3 filas:")
        with pd.option_context('display.max_columns', None,
                                'display.width', 120):
            print(df.head(3).to_string(index=False))

        # ── Resumen para tesis ──────────────────────────
        print(f"\n  ── RESUMEN PARA TESIS ──")
        print(f"  N filas total      : {n_filas:,}")
        print(f"  SKUs únicos        : "
              f"{df[cols_sku[0]].nunique() if cols_sku else '?'}")
        if cols_fecha:
            try:
                serie = pd.to_datetime(
                    df[cols_fecha[0]], errors='coerce')
                dias  = (serie.max()-serie.min()).days
                print(f"  Período            : "
                      f"{serie.min().date()} → "
                      f"{serie.max().date()} ({dias} días)")
                diffs = serie.dropna().sort_values().diff()
                med_h = diffs.median().total_seconds()/3600
                ciclos_aprox = n_filas // max(
                    df[cols_sku[0]].nunique()
                    if cols_sku else 1, 1)
                print(f"  Cadencia mediana   : {med_h:.1f} horas")
                print(f"  Ciclos aprox.      : {ciclos_aprox:,}")
            except:
                pass

        return {
            "archivo"   : rel,
            "n_filas"   : n_filas,
            "n_cols"    : n_cols,
            "columnas"  : list(df.columns),
            "cols_fecha": cols_fecha,
            "cols_sku"  : cols_sku,
        }

    except Exception as e:
        print(f"  [ERROR] {e}")
        return None

# ============================================================
# 4. ANÁLISIS DE JSONs DE RESULTADOS
# ============================================================
def analizar_jsons_resultados():
    sep("4. JSONs DE RESULTADOS EXISTENTES")
    patron  = os.path.join(BASE_DIR, "results", "*.json")
    jsons   = glob.glob(patron)
    patron2 = os.path.join(BASE_DIR, "audit", "**", "*.json")
    jsons  += glob.glob(patron2, recursive=True)

    if not jsons:
        print("  [WARN] No se encontraron JSONs en results/")
        return

    for jpath in sorted(jsons):
        rel = os.path.relpath(jpath, BASE_DIR)
        try:
            with open(jpath, encoding='utf-8') as f:
                data = json.load(f)
            size = os.path.getsize(jpath)
            print(f"\n  📄 {rel}  ({size/1024:.1f} KB)")
            # Mostrar claves de primer nivel
            claves = list(data.keys()) if isinstance(
                data, dict) else f"[lista de {len(data)}]"
            print(f"     Claves: {claves}")
            # Buscar métricas relevantes
            for k in ['hv_mean','wmape','mape','coverage',
                      'wilcoxon_p_value','conclusion',
                      'roi','n_skus','timestamp']:
                val = data.get(k) or (
                    data.get('nsga3',{}).get(k) if
                    isinstance(data.get('nsga3'),dict)
                    else None)
                if val is not None:
                    print(f"     {k:25s}: {val}")
        except Exception as e:
            print(f"  [ERROR] {rel}: {e}")

# ============================================================
# 5. VERIFICACIÓN DE BLOQUEANTES CONOCIDOS
# ============================================================
def verificar_bloqueantes(resumen_csvs):
    sep("5. VERIFICACIÓN DE BLOQUEANTES (B1–B7)")

    # B1: datos reales para HE5
    tiene_oe9 = any(
        'oe9_feature_matrix' in str(r.get('archivo',''))
        for r in resumen_csvs if r
    )
    print(f"\n  B1 — Datos reales HE5 (oe9_feature_matrix):")
    print(f"       {'✅ EXISTE' if tiene_oe9 else '❌ NO EXISTE'}")

    # B2: período de recolección
    print(f"\n  B2 — Período de recolección:")
    for r in resumen_csvs:
        if r and r.get('cols_fecha'):
            print(f"       Archivo: {r['archivo']}")
            print(f"       Fechas : ver análisis arriba")

    # B5: n SKUs
    print(f"\n  B5 — N SKUs únicos por archivo:")
    for r in resumen_csvs:
        if r and r.get('cols_sku'):
            print(f"       {r['archivo']}: "
                  f"cols_sku={r['cols_sku']}")

    # Buscar "640" en resultados JSON
    print(f"\n  B3 — Búsqueda de '640762' en JSONs:")
    patron = os.path.join(BASE_DIR, "results", "*.json")
    for jpath in glob.glob(patron):
        with open(jpath, encoding='utf-8',
                  errors='ignore') as f:
            contenido = f.read()
        if '640' in contenido:
            rel = os.path.relpath(jpath, BASE_DIR)
            print(f"       ⚠️  Encontrado en: {rel}")

# ============================================================
# MAIN
# ============================================================
def main():
    print(SEP)
    print("  HDS-ROI v6.2 — AUDITORÍA COMPLETA DE DATOS")
    print(f"  Fecha    : {datetime.datetime.now().isoformat()}")
    print(f"  BASE_DIR : {BASE_DIR}")
    print(f"  DATA_DIR : {DATA_DIR}")
    print(SEP)

    # 1. Estructura
    auditar_estructura()

    # 2. Inventario
    archivos = inventario_archivos()

    # 3. Analizar cada CSV
    sep("3. ANÁLISIS PROFUNDO DE CSVs")
    csvs = [f for f in archivos if f.endswith('.csv')]
    resumen_csvs = []
    if not csvs:
        print("  [WARN] No se encontraron CSVs.")
        print("  Verificar que DATA_DIR es correcto:")
        print(f"  {DATA_DIR}")
        # Listar raíz del proyecto
        print(f"\n  Contenido de {BASE_DIR}:")
        try:
            for item in sorted(os.listdir(BASE_DIR)):
                fpath = os.path.join(BASE_DIR, item)
                tipo  = "DIR" if os.path.isdir(fpath) else "FILE"
                print(f"    [{tipo}] {item}")
        except Exception as e:
            print(f"    ERROR: {e}")
    else:
        for csv_path in csvs[:15]:  # máximo 15 CSVs
            r = analizar_csv(csv_path)
            resumen_csvs.append(r)

    # 4. JSONs de resultados
    analizar_jsons_resultados()

    # 5. Bloqueantes
    verificar_bloqueantes(resumen_csvs)

    sep("FIN DE AUDITORÍA")
    print(f"  Completado: {datetime.datetime.now().isoformat()}")
    print(SEP)


if __name__ == "__main__":
    main()