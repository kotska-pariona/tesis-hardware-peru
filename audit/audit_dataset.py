#!/usr/bin/env python3
"""
audit_dataset.py  v2.0
════════════════════════════════════════════════════════════════
HDS-ROI v6.0 — Auditoría del dataset MASTER y ETL
Autor : Kotska Rony Pariona Martinez
Fecha : 09/12/2026

CORRECCIONES v2.0:
  [F01] ValueError NaN en gap_days → protegido con pd.isna()
  [F02] Búsqueda de MASTER ampliada a data/raw/
  [F03] Búsqueda de train/test ampliada a data/raw/ y data/
  [F04] Detección automática de columna de fecha mejorada
  [F05] Completitud calculada solo sobre columnas numéricas
        relevantes (no sobre columnas de texto)
  [F06] Reporte de columnas reales para diagnóstico
════════════════════════════════════════════════════════════════
"""

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np

ROOT       = Path(__file__).resolve().parent.parent
DATA_DIR   = ROOT / "data"
LOGS_DIR   = ROOT / "logs"
REPORT_DIR = ROOT / "audit" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Valores de referencia
REF_PLAN  = {"raw": 407_795, "clean": 336_780, "cycles": 97,
             "features": 23, "completeness": 0.954}
REF_TESIS = {"master": 297_348, "train_lgbm": 640_762,
             "cycles": 307, "features": 32, "skus": 44_744}


# ═══════════════════════════════════════════════════════════════
#   UTILIDADES
# ═══════════════════════════════════════════════════════════════

def find_file(patterns: list[str],
              search_dirs: list[Path] = None) -> Path | None:
    """
    Busca el primer archivo que coincida con alguno de los
    patrones en los directorios dados (y sus subdirectorios).
    """
    if search_dirs is None:
        search_dirs = [DATA_DIR]
    for d in search_dirs:
        if not d.exists():
            continue
        for pattern in patterns:
            # búsqueda recursiva
            found = sorted(d.rglob(pattern))
            if found:
                # preferir el más reciente
                return found[-1]
    return None


def detect_date_column(df: pd.DataFrame) -> str | None:
    """Detecta la columna de fecha más probable."""
    candidates = [
        "price_date", "date", "fecha", "timestamp",
        "scrape_date", "created_at", "updated_at",
        "data_date", "record_date",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    # Buscar por dtype
    for c in df.columns:
        if "date" in c.lower() or "fecha" in c.lower():
            return c
    return None


def detect_price_column(df: pd.DataFrame) -> str | None:
    """Detecta la columna de precio."""
    candidates = ["price_usd", "precio_usd", "price",
                  "precio", "y", "target", "y_true"]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def detect_sku_column(df: pd.DataFrame) -> str | None:
    """Detecta la columna de SKU."""
    candidates = ["sku_id", "sku", "product_id",
                  "item_id", "asin", "id"]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def safe_parse_dates(series: pd.Series) -> pd.Series:
    """Parsea fechas de forma robusta."""
    return pd.to_datetime(series, errors="coerce",
                          infer_datetime_format=True)


# ═══════════════════════════════════════════════════════════════
#   CHECK 1 — Volumen MASTER
# ═══════════════════════════════════════════════════════════════

def audit_master_volume() -> dict:
    print("\n[1/5] Auditando volumen MASTER...")
    result = {"check": "master_volume", "status": "ERROR"}

    # [F02] Rutas ampliadas incluyendo data/raw/
    master_path = find_file(
        patterns=[
            "MASTER_normalizado.csv",
            "MASTER.csv",
            "master_latest.csv",
            "MASTER_*.csv",
            "master_*.csv",
        ],
        search_dirs=[DATA_DIR / "raw",
                     DATA_DIR / "master",
                     DATA_DIR / "processed",
                     DATA_DIR],
    )

    if master_path is None:
        result["status"] = "FILE_NOT_FOUND"
        result["searched_dirs"] = [str(DATA_DIR)]
        print("  ✗ MASTER no encontrado")
        return result

    print(f"  ✓ MASTER: {master_path.relative_to(ROOT)}")

    df = pd.read_csv(master_path, low_memory=False)
    n_rows = len(df)
    n_cols = len(df.columns)

    print(f"  Columnas ({n_cols}): {list(df.columns)}")

    # SKUs
    sku_col = detect_sku_column(df)
    n_skus  = df[sku_col].nunique() if sku_col else None

    # [F05] Completitud solo sobre columnas numéricas
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if num_cols:
        completeness_num = 1 - df[num_cols].isnull().mean().mean()
    else:
        completeness_num = 1 - df.isnull().mean().mean()

    # Completitud global (todas las columnas)
    completeness_all = 1 - df.isnull().mean().mean()

    # Completitud de la columna de precio (la más importante)
    price_col = detect_price_column(df)
    completeness_price = (
        1 - df[price_col].isnull().mean()
        if price_col else None
    )

    # Rango de fechas
    date_col   = detect_date_column(df)
    date_range = {}
    if date_col:
        dates = safe_parse_dates(df[date_col])
        valid = dates.dropna()
        if len(valid) > 0:
            date_range = {
                "min":       str(valid.min().date()),
                "max":       str(valid.max().date()),
                "days_span": int((valid.max() - valid.min()).days),
                "n_valid":   int(len(valid)),
                "n_null":    int(dates.isna().sum()),
            }

    # Fuentes
    source_col = next(
        (c for c in ["source", "fuente", "origen", "source_rol"]
         if c in df.columns), None
    )
    sources = (df[source_col].value_counts().head(15).to_dict()
               if source_col else {})

    # Categorías de hardware
    hw_col = next(
        (c for c in ["hw_type", "category", "categoria",
                     "hardware_type"]
         if c in df.columns), None
    )
    hw_dist = (df[hw_col].value_counts().to_dict()
               if hw_col else {})

    result.update({
        "status":              "OK",
        "file":                str(master_path.relative_to(ROOT)),
        "file_size_mb":        round(master_path.stat().st_size
                                     / 1e6, 2),
        "n_rows":              n_rows,
        "n_cols":              n_cols,
        "columns":             list(df.columns),
        "n_skus":              n_skus,
        "sku_column":          sku_col,
        "price_column":        price_col,
        "date_column":         date_col,
        "completeness_all":    round(float(completeness_all), 4),
        "completeness_numeric": round(float(completeness_num), 4),
        "completeness_price":  (round(float(completeness_price), 4)
                                if completeness_price else None),
        "date_range":          date_range,
        "sources":             sources,
        "hw_distribution":     hw_dist,
        # Comparaciones
        "vs_plan_clean_diff":   n_rows - REF_PLAN["clean"],
        "vs_tesis_master_diff": n_rows - REF_TESIS["master"],
        "vs_tesis_skus_diff":   (n_skus - REF_TESIS["skus"])
                                if n_skus else None,
    })

    print(f"  Filas    : {n_rows:,}  "
          f"(plan_clean={REF_PLAN['clean']:,} | "
          f"tesis={REF_TESIS['master']:,})")
    print(f"  SKUs     : {n_skus:,}  "
          f"(esperado={REF_TESIS['skus']:,})"
          if n_skus else "  SKUs: N/A")
    print(f"  Complet. precio : "
          f"{completeness_price*100:.2f}%"
          if completeness_price else "  Complet. precio: N/A")
    print(f"  Complet. numérica: {completeness_num*100:.2f}%")
    print(f"  Complet. global  : {completeness_all*100:.2f}%")
    if date_range:
        print(f"  Rango    : {date_range['min']} → "
              f"{date_range['max']} "
              f"({date_range['days_span']} días)")

    return result


# ═══════════════════════════════════════════════════════════════
#   CHECK 2 — Volumen de entrenamiento
# ═══════════════════════════════════════════════════════════════

def audit_train_volume() -> dict:
    print("\n[2/5] Auditando volumen de entrenamiento LightGBM...")
    result = {"check": "train_volume", "status": "ERROR"}

    train_path = find_file(
        patterns=[
            "train_set.csv", "train.csv",
            "X_train.csv", "features_train.csv",
            "lgbm_train.csv",
        ],
        search_dirs=[DATA_DIR / "processed",
                     DATA_DIR / "splits",
                     DATA_DIR / "raw",
                     DATA_DIR],
    )

    if train_path is None:
        result["status"] = "TRAIN_NOT_FOUND"
        # Intentar inferir desde MASTER con ratio 70%
        master_path = find_file(
            ["MASTER_normalizado.csv", "MASTER.csv"],
            [DATA_DIR / "raw", DATA_DIR],
        )
        if master_path:
            n_master = len(pd.read_csv(master_path,
                                       usecols=[0]))
            result["estimated_train_70pct"] = int(n_master * 0.70)
            print(f"  ℹ Estimado (70% de {n_master:,}): "
                  f"{result['estimated_train_70pct']:,}")
        return result

    df_train = pd.read_csv(train_path, low_memory=False)
    n_rows   = len(df_train)

    # Detectar target para no contarlo como feature
    target_col  = detect_price_column(df_train)
    date_col    = detect_date_column(df_train)
    sku_col     = detect_sku_column(df_train)

    # Features = columnas numéricas excluyendo target
    exclude = [c for c in [target_col, date_col, sku_col]
               if c]
    num_cols = [c for c in
                df_train.select_dtypes(
                    include=[np.number]).columns
                if c not in exclude]
    n_feats  = len(num_cols)

    result.update({
        "status":          "OK",
        "file":            str(train_path.relative_to(ROOT)),
        "n_rows":          n_rows,
        "n_features":      n_feats,
        "n_cols_total":    len(df_train.columns),
        "all_columns":     list(df_train.columns),
        "feature_columns": num_cols,
        "target_column":   target_col,
        # Comparaciones
        "vs_plan_features_diff":  n_feats - REF_PLAN["features"],
        "vs_tesis_features_diff": n_feats - REF_TESIS["features"],
        "vs_tesis_train_diff":    n_rows  - REF_TESIS["train_lgbm"],
    })

    print(f"  Filas train : {n_rows:,}  "
          f"(tesis={REF_TESIS['train_lgbm']:,})")
    print(f"  Features num: {n_feats}  "
          f"(plan={REF_PLAN['features']} | "
          f"tesis={REF_TESIS['features']})")
    print(f"  Columnas tot: {len(df_train.columns)}")
    print(f"  Target col  : {target_col}")

    return result


# ═══════════════════════════════════════════════════════════════
#   CHECK 3 — Ciclos ETL
# ═══════════════════════════════════════════════════════════════

def audit_etl_cycles() -> dict:
    print("\n[3/5] Auditando ciclos ETL...")
    result = {"check": "etl_cycles", "status": "ERROR"}

    # Estrategia 1: archivo de log explícito
    log_path = find_file(
        ["etl_cycles.json", "agent_runs.json",
         "run_history.json", "etl_log.csv",
         "cycle_log.json"],
        [LOGS_DIR, ROOT / "logs", ROOT],
    )

    # Estrategia 2: contar archivos de reporte
    n_quality_reports = 0
    for pattern in ["quality_report_*.json",
                    "etl_report_*.json",
                    "run_*.json"]:
        for d in [LOGS_DIR, DATA_DIR / "reports",
                  DATA_DIR / "raw", ROOT]:
            if d.exists():
                n_quality_reports += len(list(d.rglob(pattern)))

    # Estrategia 3: contar versiones DVC
    dvc_dir = ROOT / ".dvc" / "cache"
    n_dvc   = 0
    if dvc_dir.exists():
        n_dvc = sum(1 for _ in dvc_dir.rglob("*")
                    if _.is_file())

    # Estrategia 4: contar commits de Git con "ETL" o "agent"
    git_log_path = ROOT / ".git" / "logs" / "HEAD"
    n_git_etl    = 0
    if git_log_path.exists():
        with open(git_log_path, errors="ignore") as f:
            for line in f:
                if any(kw in line.lower()
                       for kw in ["etl", "agent", "cycle",
                                  "scrape", "run"]):
                    n_git_etl += 1

    if log_path:
        if log_path.suffix == ".json":
            with open(log_path) as f:
                d = json.load(f)
            n_cycles = (d.get("total_cycles") or
                        d.get("n_runs") or
                        (len(d) if isinstance(d, list) else None))
        else:
            n_cycles = len(pd.read_csv(log_path))
        source = str(log_path.relative_to(ROOT))
    elif n_quality_reports > 0:
        n_cycles = n_quality_reports
        source   = f"quality_report_*.json ({n_quality_reports} archivos)"
    else:
        n_cycles = None
        source   = "no encontrado"

    result.update({
        "status":              "OK" if n_cycles else "LOGS_NOT_FOUND",
        "n_cycles_real":       n_cycles,
        "source":              source,
        "n_quality_reports":   n_quality_reports,
        "n_dvc_cache_files":   n_dvc,
        "n_git_etl_commits":   n_git_etl,
        "vs_plan_03sep":       (n_cycles - REF_PLAN["cycles"])
                               if n_cycles else None,
        "vs_tesis_09dec":      (n_cycles - REF_TESIS["cycles"])
                               if n_cycles else None,
        "note": ("Ejecutar: ls logs/quality_report_*.json | wc -l"
                 if not n_cycles else ""),
    })

    if n_cycles:
        print(f"  Ciclos: {n_cycles}  "
              f"(plan={REF_PLAN['cycles']} | "
              f"tesis={REF_TESIS['cycles']})")
        print(f"  Fuente: {source}")
    else:
        print(f"  ⚠ Ciclos no encontrados")
        print(f"  DVC cache files: {n_dvc}")
        print(f"  Git ETL commits: {n_git_etl}")
        print(f"  Quality reports: {n_quality_reports}")

    return result


# ═══════════════════════════════════════════════════════════════
#   CHECK 4 — Ausencia de Data Leakage  [F01 corregido]
# ═══════════════════════════════════════════════════════════════

def audit_leakage() -> dict:
    print("\n[4/5] Auditando ausencia de data leakage...")
    result = {"check": "leakage", "status": "ERROR"}

    train_path = find_file(
        ["train_set.csv", "train.csv", "X_train.csv"],
        [DATA_DIR / "processed", DATA_DIR / "splits", DATA_DIR],
    )
    test_path = find_file(
        ["test_set.csv", "test.csv", "X_test.csv"],
        [DATA_DIR / "processed", DATA_DIR / "splits", DATA_DIR],
    )

    if not train_path or not test_path:
        result["status"] = "SPLITS_NOT_FOUND"
        result["note"]   = (
            "No se encontraron archivos train/test separados. "
            "Si el MASTER no está particionado, ejecutar "
            "primero el pipeline de feature engineering."
        )
        print("  ⚠ Splits no encontrados — verificar pipeline")
        return result

    df_train = pd.read_csv(train_path, low_memory=False)
    df_test  = pd.read_csv(test_path,  low_memory=False)

    date_col = detect_date_column(df_train)

    if date_col is None:
        result["status"] = "DATE_COLUMN_NOT_FOUND"
        result["train_columns"] = list(df_train.columns)
        print("  ⚠ Columna de fecha no encontrada")
        return result

    # [F01] Parseo robusto con manejo de NaN
    train_dates = safe_parse_dates(df_train[date_col]).dropna()
    test_dates  = safe_parse_dates(df_test[date_col]).dropna()

    if len(train_dates) == 0 or len(test_dates) == 0:
        result["status"] = "DATES_ALL_NULL"
        result["note"]   = (
            f"Columna '{date_col}' no contiene fechas válidas. "
            f"Train nulls: {df_train[date_col].isna().sum()}, "
            f"Test nulls: {df_test[date_col].isna().sum()}"
        )
        print(f"  ⚠ Fechas nulas en columna '{date_col}'")
        return result

    max_train = train_dates.max()
    min_test  = test_dates.min()

    # [F01] gap_days seguro contra NaT
    try:
        gap_days = int((min_test - max_train).days)
    except (ValueError, AttributeError):
        gap_days = None

    # Overlap: fechas de train que aparecen en test
    train_set = set(train_dates.dt.date)
    test_set  = set(test_dates.dt.date)
    overlap_dates = train_set & test_set
    leakage_detected = (
        (gap_days is not None and gap_days < 0) or
        len(overlap_dates) > 0
    )

    result.update({
        "status":             "OK",
        "date_column":        date_col,
        "max_train_date":     str(max_train.date()),
        "min_test_date":      str(min_test.date()),
        "gap_days":           gap_days,
        "overlap_dates_count": len(overlap_dates),
        "leakage_detected":   bool(leakage_detected),
        "leakage_free":       not leakage_detected,
        "train_date_range": {
            "min": str(train_dates.min().date()),
            "max": str(max_train.date()),
            "n_valid": len(train_dates),
        },
        "test_date_range": {
            "min": str(min_test.date()),
            "max": str(test_dates.max().date()),
            "n_valid": len(test_dates),
        },
    })

    icon = "✅ SIN LEAKAGE" if not leakage_detected else "🔴 LEAKAGE DETECTADO"
    print(f"  {icon}")
    print(f"  Max train : {max_train.date()}")
    print(f"  Min test  : {min_test.date()}")
    if gap_days is not None:
        print(f"  Gap       : {gap_days} días")
    print(f"  Overlap   : {len(overlap_dates)} fechas comunes")

    return result


# ═══════════════════════════════════════════════════════════════
#   CHECK 5 — Estructura del repositorio (diagnóstico)
# ═══════════════════════════════════════════════════════════════

def audit_repo_structure() -> dict:
    """
    Mapea los archivos CSV, PKL y JSON del repo para
    que los otros scripts puedan encontrarlos.
    """
    print("\n[5/5] Mapeando estructura del repositorio...")
    result = {"check": "repo_structure", "status": "OK"}

    csv_files  = sorted(ROOT.rglob("*.csv"))
    pkl_files  = sorted(ROOT.rglob("*.pkl"))
    json_files = sorted(ROOT.rglob("*.json"))

    # Excluir directorios de sistema
    def clean(files):
        return [str(f.relative_to(ROOT)) for f in files
                if ".git" not in f.parts
                and "node_modules" not in f.parts
                and "__pycache__" not in f.parts]

    result["csv_files"]  = clean(csv_files)
    result["pkl_files"]  = clean(pkl_files)
    result["json_files"] = clean(json_files)[:50]  # max 50

    print(f"  CSVs  : {len(result['csv_files'])}")
    print(f"  PKLs  : {len(result['pkl_files'])}")
    print(f"  JSONs : {len(result['json_files'])}")

    # Mostrar los más relevantes
    for f in result["csv_files"][:15]:
        print(f"    📄 {f}")
    for f in result["pkl_files"][:10]:
        print(f"    📦 {f}")

    return result


# ═══════════════════════════════════════════════════════════════
#   MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  HDS-ROI v6.0 — Auditoría de Dataset v2.0")
    print(f"  {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
    print("=" * 60)

    checks = [
        audit_master_volume(),
        audit_train_volume(),
        audit_etl_cycles(),
        audit_leakage(),
        audit_repo_structure(),   # ← nuevo: mapea el repo
    ]

    report = {
        "generated_at": datetime.now().isoformat(),
        "repo_root":    str(ROOT),
        "references":   {"plan": REF_PLAN, "tesis": REF_TESIS},
        "checks":       checks,
    }

    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = REPORT_DIR / f"dataset_audit_{ts}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False,
                  default=str)

    print(f"\n✅ Reporte guardado: {out_path}")

    # Resumen de hallazgos críticos
    master = next((c for c in checks
                   if c["check"] == "master_volume"), {})
    train  = next((c for c in checks
                   if c["check"] == "train_volume"), {})

    print("\n" + "=" * 60)
    print("  HALLAZGOS CRÍTICOS")
    print("=" * 60)

    if master.get("status") == "OK":
        n = master.get("n_rows", 0)
        diff_t = master.get("vs_tesis_master_diff", "?")
        diff_p = master.get("vs_plan_clean_diff", "?")
        print(f"  MASTER real    : {n:,} filas")
        print(f"  Δ vs tesis     : {diff_t:+,} filas")
        print(f"  Δ vs plan      : {diff_p:+,} filas")
        print(f"  Complet. precio: "
              f"{master.get('completeness_price','N/A')}")

    if train.get("status") == "OK":
        nf = train.get("n_features", 0)
        print(f"  Features reales: {nf}  "
              f"(plan=23, tesis=32)")

    errors = [c for c in checks
              if c["status"] not in ("OK", "LOGS_NOT_FOUND")]
    if errors:
        print(f"\n  ⚠ {len(errors)} checks con error:")
        for e in errors:
            print(f"    - {e['check']}: {e['status']}")
    else:
        print("\n  ✅ Todos los checks completados")

    exit(0 if not errors else 1)


if __name__ == "__main__":
    main()