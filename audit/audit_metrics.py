#!/usr/bin/env python3
"""
audit_metrics.py  v2.0
════════════════════════════════════════════════════════════════
HDS-ROI v6.0 — Auditoría de métricas experimentales
Autor : Kotska Rony Pariona Martinez
Fecha : 09/12/2026

CORRECCIONES v2.0:
  [F01] Detección automática de columnas reales del repo
        (sku, source, hw_type, source_rol, price_usd,
         price_date, title, brand — confirmadas en output)
  [F02] Búsqueda de modelos ampliada a todo el repo
  [F03] Búsqueda de resultados MCP/E5/NSGA ampliada
  [F04] Si no hay modelo .pkl, recalcula desde MASTER
        usando la columna price_usd confirmada
  [F05] Reporte de estructura real del repo para diagnóstico
════════════════════════════════════════════════════════════════
"""

import json
import hashlib
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error, r2_score,
    f1_score, accuracy_score,
)

ROOT        = Path(__file__).resolve().parent.parent
DATA_DIR    = ROOT / "data"
MODELS_DIR  = ROOT / "models"
LOGS_DIR    = ROOT / "logs"
RESULTS_DIR = ROOT / "results"
REPORT_DIR  = ROOT / "audit" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Columnas confirmadas en el repo real (del output anterior)
KNOWN_COLS = {
    "sku":        ["sku", "sku_id", "product_id", "asin"],
    "source":     ["source", "source_rol", "fuente"],
    "hw_type":    ["hw_type", "category", "hardware_type",
                   "categoria"],
    "price":      ["price_usd", "precio_usd", "price",
                   "precio", "y", "target"],
    "date":       ["price_date", "date", "fecha",
                   "timestamp", "scrape_date"],
    "title":      ["title", "titulo", "name", "nombre"],
    "brand":      ["brand", "marca"],
    "pred":       ["y_pred", "prediction", "pred_price",
                   "precio_pred", "predicted_price"],
    "label_true": ["label_true", "obsolescence_true",
                   "clase_real", "y_true_class"],
    "label_pred": ["label_pred", "obsolescence_pred",
                   "clase_pred", "y_pred_class"],
}

REF = {
    "plan_v21": {
        "lightgbm_mape":       0.0064,
        "mcp_coverage_global": 0.9597,
        "e5_f1_macro":         0.9966,
        "scpo_risk_reduction": 0.9987,
    },
    "tesis_final": {
        "lightgbm_wmape":      0.00971,
        "lightgbm_mae_usd":    4.87,
        "lightgbm_r2":         0.999,
        "mcp_coverage_s1":     0.9510,
        "e5_f1_macro":         0.9966,
        "nsga3_hv":            0.9031,
        "scpo_risk_reduction": 0.8041,
    },
}


# ─────────────────────────────────────────────────────────────
def find_col(df: pd.DataFrame, key: str) -> str | None:
    for c in KNOWN_COLS.get(key, []):
        if c in df.columns:
            return c
    return None


def find_file_anywhere(patterns: list[str]) -> Path | None:
    """Busca recursivamente en todo el repo."""
    for pattern in patterns:
        found = sorted(ROOT.rglob(pattern),
                       key=lambda p: p.stat().st_mtime,
                       reverse=True)
        # Excluir audit/reports y .git
        found = [f for f in found
                 if "audit" not in f.parts
                 and ".git" not in f.parts]
        if found:
            return found[0]
    return None


# ═══════════════════════════════════════════════════════════════
#   SECCIÓN 1 — LightGBM
# ═══════════════════════════════════════════════════════════════

def audit_lightgbm(verbose: bool = False) -> dict:
    print("\n[1/4] Auditando LightGBM...")
    result = {"module": "LightGBM", "status": "ERROR",
              "metrics": {}}

    # ── Buscar modelo ──────────────────────────────────────────
    model_path = find_file_anywhere([
        "lightgbm_v5*.pkl", "lgbm_*.pkl",
        "lightgbm_final.pkl", "lgbm_price*.pkl",
        "model_lgbm.pkl", "price_model.pkl",
        "*.pkl",
    ])

    # ── Buscar predicciones pre-guardadas ─────────────────────
    pred_path = find_file_anywhere([
        "test_predictions.csv", "test_set.csv",
        "test.csv", "predictions_test.csv",
        "lgbm_predictions.csv", "price_predictions.csv",
    ])

    # ── Si no hay predicciones, usar MASTER directamente ──────
    master_path = find_file_anywhere([
        "MASTER_normalizado.csv", "MASTER.csv",
        "master_latest.csv", "MASTER_*.csv",
    ])

    if pred_path is None and master_path is None:
        result["status"] = "NO_DATA_FOUND"
        return result

    # ── Cargar datos ───────────────────────────────────────────
    if pred_path:
        df = pd.read_csv(pred_path, low_memory=False)
        print(f"  ✓ Predicciones: {pred_path.relative_to(ROOT)}"
              f" ({len(df):,} filas)")
    else:
        df = pd.read_csv(master_path, low_memory=False)
        print(f"  ℹ Usando MASTER: {master_path.relative_to(ROOT)}"
              f" ({len(df):,} filas)")

    print(f"  Columnas: {list(df.columns)}")

    price_col = find_col(df, "price")
    pred_col  = find_col(df, "pred")

    # ── Si no hay columna de predicción, reportar estructura ──
    if pred_col is None:
        result["status"] = "NO_PREDICTION_COLUMN"
        result["available_columns"] = list(df.columns)
        result["note"] = (
            "El archivo no contiene predicciones del modelo. "
            "Necesario: ejecutar el pipeline de inferencia "
            "y guardar y_pred junto a y_true."
        )
        result["price_column_found"] = price_col
        result["n_rows"] = len(df)

        # Estadísticas descriptivas del precio real
        if price_col:
            s = df[price_col].dropna()
            result["price_stats"] = {
                "count": int(len(s)),
                "mean":  round(float(s.mean()), 2),
                "std":   round(float(s.std()),  2),
                "min":   round(float(s.min()),  2),
                "p25":   round(float(s.quantile(0.25)), 2),
                "p50":   round(float(s.quantile(0.50)), 2),
                "p75":   round(float(s.quantile(0.75)), 2),
                "max":   round(float(s.max()),  2),
                "null_pct": round(float(
                    df[price_col].isna().mean() * 100), 2),
            }
            print(f"  Precio ({price_col}): "
                  f"mean=${result['price_stats']['mean']} | "
                  f"null={result['price_stats']['null_pct']}%")

        # Buscar modelo .pkl en todo el repo
        if model_path:
            result["model_found"] = str(
                model_path.relative_to(ROOT))
            print(f"  Modelo PKL: {result['model_found']}")
        else:
            result["model_found"] = None
            print("  ⚠ No se encontró modelo .pkl")
            print("  Rutas buscadas:")
            for p in ["models/", "src/models/",
                      "notebooks/", "agent/"]:
                d = ROOT / p
                if d.exists():
                    pkls = list(d.rglob("*.pkl"))
                    print(f"    {p}: {len(pkls)} .pkl")

        return result

    # ── Calcular métricas ──────────────────────────────────────
    y_true = df[price_col].values
    y_pred = df[pred_col].values

    mask  = (y_true > 0) & ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt, yp = y_true[mask], y_pred[mask]

    mape  = float(np.mean(np.abs((yt - yp) / yt)))
    wmape = float(np.sum(np.abs(yt - yp)) / np.sum(np.abs(yt)))
    mae   = float(mean_absolute_error(yt, yp))
    r2    = float(r2_score(yt, yp))

    metrics = {
        "mape_pct":   round(mape  * 100, 4),
        "wmape_pct":  round(wmape * 100, 4),
        "mae_usd":    round(mae,   4),
        "r2":         round(r2,    6),
        "n_test":     int(len(yt)),
        "n_excluded": int(len(y_true) - len(yt)),
        # Comparaciones
        "wmape_meets_target":     wmape < 0.01,
        "vs_plan_mape_diff_pp":   round((mape  - REF["plan_v21"]["lightgbm_mape"]) * 100, 4),
        "vs_tesis_wmape_diff_pp": round((wmape - REF["tesis_final"]["lightgbm_wmape"]) * 100, 4),
    }

    if model_path:
        with open(model_path, "rb") as f:
            metrics["model_sha256"] = hashlib.sha256(
                f.read()).hexdigest()[:16]
        metrics["model_path"] = str(model_path.relative_to(ROOT))

    result["status"]  = "OK"
    result["metrics"] = metrics

    if verbose:
        print(f"  MAPE  : {mape*100:.4f}%  "
              f"(plan: {REF['plan_v21']['lightgbm_mape']*100:.2f}%)")
        print(f"  WMAPE : {wmape*100:.4f}%  "
              f"(tesis: {REF['tesis_final']['lightgbm_wmape']*100:.3f}%)")
        print(f"  MAE   : ${mae:.4f}  "
              f"(tesis: ${REF['tesis_final']['lightgbm_mae_usd']})")
        print(f"  R²    : {r2:.6f}")

    return result


# ═══════════════════════════════════════════════════════════════
#   SECCIÓN 2 — Mondrian CP
# ═══════════════════════════════════════════════════════════════

def audit_mondrian_cp(verbose: bool = False) -> dict:
    print("\n[2/4] Auditando Mondrian Conformal Prediction...")
    result = {"module": "MondriamCP", "status": "ERROR",
              "metrics": {}}

    mcp_path = find_file_anywhere([
        "coverage_by_stratum.csv", "coverage_results.csv",
        "stratum_coverage.csv", "mcp_coverage.csv",
        "mcp_results.csv", "conformal_results.csv",
        "mondrian_results.csv", "mcp_*.csv",
        "conformal_*.json", "mcp_*.json",
    ])

    if mcp_path is None:
        result["status"] = "MCP_RESULTS_NOT_FOUND"
        result["note"]   = (
            "Ejecutar el módulo MCP y guardar resultados en: "
            "results/mcp/coverage_by_stratum.csv"
        )
        print("  ⚠ Resultados MCP no encontrados")
        return result

    print(f"  ✓ MCP: {mcp_path.relative_to(ROOT)}")

    if mcp_path.suffix == ".json":
        with open(mcp_path) as f:
            data = json.load(f)
        df_mcp = pd.DataFrame(data if isinstance(data, list)
                              else [data])
    else:
        df_mcp = pd.read_csv(mcp_path)

    print(f"  Columnas: {list(df_mcp.columns)}")

    # Detectar columnas
    stratum_col  = next((c for c in ["stratum", "estrato",
                                      "strata", "stratum_id"]
                         if c in df_mcp.columns), None)
    coverage_col = next((c for c in ["coverage", "cobertura",
                                      "empirical_coverage",
                                      "coverage_rate"]
                         if c in df_mcp.columns), None)

    coverage_by_stratum = {}
    if stratum_col and coverage_col:
        for _, row in df_mcp.iterrows():
            s   = str(row[stratum_col]).upper().strip()
            cov = float(row[coverage_col])
            if cov > 1:
                cov /= 100   # normalizar si está en %
            coverage_by_stratum[s] = round(cov, 4)

    global_cov = (np.mean(list(coverage_by_stratum.values()))
                  if coverage_by_stratum else None)

    metrics = {
        "coverage_by_stratum": coverage_by_stratum,
        "global_coverage":     round(float(global_cov), 4)
                               if global_cov else "N/A",
        "n_strata":            len(coverage_by_stratum),
    }

    for s, cov in coverage_by_stratum.items():
        metrics[f"{s}_meets_target"] = 0.93 <= cov <= 0.97

    result["status"]  = "OK"
    result["metrics"] = metrics

    if verbose:
        for s, cov in coverage_by_stratum.items():
            ok = "✓" if 0.93 <= cov <= 0.97 else "✗"
            print(f"  {s}: {cov*100:.2f}%  {ok}")

    return result


# ═══════════════════════════════════════════════════════════════
#   SECCIÓN 3 — E5-large
# ═══════════════════════════════════════════════════════════════

def audit_e5_large(verbose: bool = False) -> dict:
    print("\n[3/4] Auditando E5-large...")
    result = {"module": "E5-large", "status": "ERROR",
              "metrics": {}}

    e5_path = find_file_anywhere([
        "obsolescence_predictions.csv",
        "e5_predictions.csv", "e5_results.csv",
        "e5_test_output.csv", "e5large_*.csv",
        "obsolescence_*.csv", "classification_results.csv",
        "e5_*.json", "obsolescence_*.json",
    ])

    if e5_path is None:
        result["status"] = "E5_RESULTS_NOT_FOUND"
        result["note"]   = (
            "Ejecutar el módulo E5-large y guardar en: "
            "results/e5/obsolescence_predictions.csv"
        )
        print("  ⚠ Resultados E5 no encontrados")
        return result

    print(f"  ✓ E5: {e5_path.relative_to(ROOT)}")
    df_e5 = pd.read_csv(e5_path)
    print(f"  Columnas: {list(df_e5.columns)}")

    true_col = find_col(df_e5, "label_true")
    pred_col = find_col(df_e5, "label_pred")

    if true_col is None or pred_col is None:
        result["status"] = "COLUMNS_NOT_FOUND"
        result["available_columns"] = list(df_e5.columns)
        return result

    y_true = df_e5[true_col].values
    y_pred = df_e5[pred_col].values

    f1_macro = float(f1_score(y_true, y_pred,
                              average="macro", zero_division=0))
    acc      = float(accuracy_score(y_true, y_pred))

    metrics = {
        "f1_macro":           round(f1_macro, 6),
        "accuracy":           round(acc, 6),
        "n_test":             int(len(y_true)),
        "meets_target_093":   f1_macro > 0.93,
        "matches_tesis":      abs(f1_macro - 0.9966) < 0.001,
    }

    result["status"]  = "OK"
    result["metrics"] = metrics
    return result


# ═══════════════════════════════════════════════════════════════
#   SECCIÓN 4 — NSGA-III + SCPO
# ═══════════════════════════════════════════════════════════════

def audit_nsga3_scpo(verbose: bool = False) -> dict:
    print("\n[4/4] Auditando NSGA-III + SCPO...")
    result = {"module": "NSGA3+SCPO", "status": "ERROR",
              "metrics": {}}

    nsga_path = find_file_anywhere([
        "pareto_results.json", "optimization_results.json",
        "nsga3_output.json", "nsga3_results.json",
        "nsga3_*.json", "pareto_*.json",
        "pareto_front.csv", "nsga3_*.csv",
    ])

    scpo_path = find_file_anywhere([
        "scpo_results.json", "scpo_comparison.json",
        "scpo_output.json", "scpo_*.json",
        "ablation_*.json",
    ])

    if nsga_path is None:
        result["status"] = "NSGA3_RESULTS_NOT_FOUND"
        result["note"]   = (
            "Ejecutar el módulo NSGA-III y guardar en: "
            "results/nsga3/pareto_results.json"
        )
        print("  ⚠ Resultados NSGA-III no encontrados")
        return result

    print(f"  ✓ NSGA-III: {nsga_path.relative_to(ROOT)}")

    with open(nsga_path) as f:
        nsga_data = json.load(f)

    metrics = {}

    # HV
    hv = (nsga_data.get("hypervolume") or
          nsga_data.get("hv") or
          nsga_data.get("HV"))
    if hv:
        metrics["hypervolume"]         = round(float(hv), 6)
        metrics["hv_meets_target_085"] = float(hv) >= 0.85

    # Pareto
    pareto = nsga_data.get("pareto_front", [])
    metrics["n_pareto_solutions"] = len(pareto)

    # SCPO
    if scpo_path:
        print(f"  ✓ SCPO: {scpo_path.relative_to(ROOT)}")
        with open(scpo_path) as f:
            scpo_data = json.load(f)

        r_base = (scpo_data.get("avg_risk_without_scpo") or
                  scpo_data.get("r_j_baseline"))
        r_scpo = (scpo_data.get("avg_risk_with_scpo") or
                  scpo_data.get("r_j_scpo"))

        if r_base and r_scpo and float(r_base) > 0:
            reduction = (float(r_base) - float(r_scpo)) / float(r_base)
            metrics["scpo_risk_reduction"]     = round(reduction, 4)
            metrics["scpo_risk_reduction_pct"] = round(reduction * 100, 2)
            metrics["scpo_meets_target_50pct"] = reduction >= 0.50
            metrics["vs_plan_diff_pp"]  = round(
                (reduction - REF["plan_v21"]["scpo_risk_reduction"])
                * 100, 2)
            metrics["vs_tesis_diff_pp"] = round(
                (reduction - REF["tesis_final"]["scpo_risk_reduction"])
                * 100, 2)

    result["status"]  = "OK"
    result["metrics"] = metrics
    return result


# ═══════════════════════════════════════════════════════════════
#   GENERADOR DE REPORTE
# ═══════════════════════════════════════════════════════════════

def generate_report(results: list) -> Path:
    ts        = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = REPORT_DIR / f"metrics_audit_{ts}.json"
    md_path   = REPORT_DIR / f"metrics_audit_{ts}.md"

    report = {
        "generated_at":  datetime.now().isoformat(),
        "repo_root":     str(ROOT),
        "references":    REF,
        "audit_results": results,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False,
                  default=str)

    # Markdown
    lines = [
        "# Auditoría de Métricas — HDS-ROI v6.0",
        f"**Generado:** {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}",
        "",
        "| Módulo | Estado | Detalle |",
        "|--------|--------|---------|",
    ]
    for r in results:
        mod    = r.get("module", "?")
        status = r.get("status", "?")
        m      = r.get("metrics", {})
        note   = r.get("note", "")
        if status == "OK":
            if mod == "LightGBM":
                det = (f"WMAPE={m.get('wmape_pct','?')}% | "
                       f"MAE=${m.get('mae_usd','?')} | "
                       f"R²={m.get('r2','?')}")
            elif mod == "MondriamCP":
                det = (f"Global={m.get('global_coverage','?')} | "
                       f"Estratos={m.get('n_strata','?')}")
            elif mod == "E5-large":
                det = (f"F1={m.get('f1_macro','?')} | "
                       f"Acc={m.get('accuracy','?')}")
            else:
                det = (f"HV={m.get('hypervolume','?')} | "
                       f"SCPO={m.get('scpo_risk_reduction_pct','?')}%")
        else:
            det = f"`{status}` — {note}"
        lines.append(f"| {mod} | {status} | {det} |")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\n✅ JSON : {json_path}")
    print(f"   MD   : {md_path}")
    return json_path


# ═══════════════════════════════════════════════════════════════
#   MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    print("=" * 60)
    print("  HDS-ROI v6.0 — Auditoría de Métricas v2.0")
    print(f"  {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
    print("=" * 60)

    results = [
        audit_lightgbm(args.verbose),
        audit_mondrian_cp(args.verbose),
        audit_e5_large(args.verbose),
        audit_nsga3_scpo(args.verbose),
    ]

    generate_report(results)

    ok     = [r for r in results if r["status"] == "OK"]
    errors = [r for r in results if r["status"] != "OK"]

    print(f"\n  ✅ OK    : {len(ok)}/4 módulos")
    print(f"  ⚠ Pendientes: {len(errors)}/4 módulos")
    if errors:
        for e in errors:
            print(f"    - {e['module']}: {e['status']}")
            if e.get("note"):
                print(f"      → {e['note']}")

    exit(0)


if __name__ == "__main__":
    main()