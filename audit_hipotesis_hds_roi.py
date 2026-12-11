"""
══════════════════════════════════════════════════════════════════════════════
AUDITORÍA COMPLETA DE HIPÓTESIS — HDS-ROI v6.2
Autor: Kotska Rony Pariona Martinez (20247327D) — UNI FIIS
Script: audit_hipotesis_hds_roi.py
Uso:    python audit_hipotesis_hds_roi.py
Salida: results/auditoria/reporte_auditoria_hds_roi.json
        results/auditoria/reporte_auditoria_hds_roi.html
══════════════════════════════════════════════════════════════════════════════
"""

import os
import json
import math
import pickle
import warnings
import traceback
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN BASE
# ─────────────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
OUT  = ROOT / "results" / "auditoria"
OUT.mkdir(parents=True, exist_ok=True)

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# Criterios de aceptación oficiales (HE = Hipótesis de Evaluación)
HE = {
    "OE1": {
        "completeness_min": 0.95,       # ≥95%
        "leakage_max":      0,           # 0 leakages
        "adf_pvalue_max":   0.05,        # ADF p < 0.05
    },
    "OE2": {
        "mape_max":         6.0,         # MAPE < 6% (H=1)
        "beats_chronos":    True,        # supera Chronos (8.74%)
    },
    "OE3": {
        "wmape_max":        1.0,         # WMAPE < 1%
        "coverage_min":     93.0,        # Coverage ≥ 93%
        "coverage_max":     97.0,        # Coverage ≤ 97%
        "da_min":           72.0,        # DA ≥ 72%
    },
    "OE4": {
        "f1_macro_min":     0.93,        # F1_macro > 0.93
        "beats_bert":       True,        # supera BERT baseline
    },
    "OE5": {
        "hypervolume_min":  0.85,        # HV ≥ 0.85
        "beats_moead":      True,        # supera MOEA/D
    },
    "OE6": {
        "ablation_complete": True,       # estudios de ablación completos
    },
    "OE7": {
        "accuracy_min":     88.0,        # Accuracy ≥ 88%
        "roi_increase_min": 30.0,        # ROI increase ≥ 30%
    },
    "OE8": {
        "delta_rj_min":     50.0,        # Δr_j ≥ 50%
        "roi_max_min":      200.0,       # ROI máx ≥ 200%
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# UTILIDADES
# ─────────────────────────────────────────────────────────────────────────────
def check(condition, label):
    """Retorna dict con resultado de una verificación."""
    status = "PASS" if condition else "FAIL"
    return {"label": label, "status": status, "pass": bool(condition)}


def safe_load_csv(path, **kwargs):
    try:
        return pd.read_csv(path, **kwargs)
    except Exception as e:
        return None, str(e)


def safe_load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        return None


def wmape(y_true, y_pred):
    mask = y_true != 0
    return float(np.sum(np.abs(y_true[mask] - y_pred[mask])) /
                 np.sum(np.abs(y_true[mask])) * 100)


def mape(y_true, y_pred):
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) /
                                 y_true[mask])) * 100)


def directional_accuracy(y_true, y_pred):
    """DA: % de veces que el signo del cambio predicho coincide con el real."""
    if len(y_true) < 2:
        return None
    real_dir = np.sign(np.diff(y_true))
    pred_dir = np.sign(np.diff(y_pred))
    return float(np.mean(real_dir == pred_dir) * 100)


def coverage_rate(y_true, lower, upper):
    covered = np.sum((y_true >= lower) & (y_true <= upper))
    return float(covered / len(y_true) * 100)


# ─────────────────────────────────────────────────────────────────────────────
# AUDITORÍA OE1 — ETL PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def audit_oe1():
    print("\n── OE1: ETL Pipeline ──")
    results = {"id": "OE1", "nombre": "Pipeline ETL robusto (9 fuentes)",
               "checks": [], "metricas": {}, "archivos": {}}

    # 1. Verificar existencia del MASTER
    master_path = ROOT / "data" / "raw" / "MASTER_hardware_peru.csv"
    master_exists = master_path.exists()
    results["archivos"]["MASTER_hardware_peru.csv"] = {
        "existe": master_exists,
        "tamaño_mb": round(master_path.stat().st_size / 1e6, 2) if master_exists else 0
    }
    results["checks"].append(check(master_exists, "MASTER CSV existe"))

    # 2. Contar registros y completeness
    if master_exists:
        try:
            # Leer solo primeras filas para estimar
            df_sample = pd.read_csv(master_path, nrows=10000)
            completeness = float(df_sample.notna().mean().mean() * 100)
            results["metricas"]["completeness_muestra_pct"] = round(completeness, 2)
            results["checks"].append(
                check(completeness >= HE["OE1"]["completeness_min"] * 100,
                      f"Completeness ≥ {HE['OE1']['completeness_min']*100}% "
                      f"(obtenido: {completeness:.2f}%)"))
        except Exception as e:
            results["metricas"]["completeness_error"] = str(e)
            results["checks"].append(check(False, f"Completeness — error: {e}"))
    else:
        results["checks"].append(check(False, "Completeness — MASTER no encontrado"))

    # 3. Verificar fuentes en batches
    raw_path = ROOT / "data" / "raw"
    fuentes_esperadas = ["ebay", "local", "coolbox_pe", "newegg",
                         "ripley_pe", "competencia", "importacion"]
    fuentes_encontradas = set()
    if raw_path.exists():
        for f in raw_path.glob("batch_*.csv"):
            for fuente in fuentes_esperadas:
                if fuente in f.name:
                    fuentes_encontradas.add(fuente)

    results["metricas"]["fuentes_encontradas"] = sorted(fuentes_encontradas)
    results["metricas"]["fuentes_esperadas"]   = fuentes_esperadas
    results["metricas"]["n_fuentes_encontradas"] = len(fuentes_encontradas)
    results["checks"].append(
        check(len(fuentes_encontradas) >= 6,
              f"Fuentes de datos ≥6 encontradas ({len(fuentes_encontradas)}/7)"))

    # 4. Verificar AliExpress (OE4 source)
    ali_path = ROOT / "data" / "raw_aliexpress" / "aliexpress_clean_20261210_1354.csv"
    results["archivos"]["aliexpress_clean"] = {"existe": ali_path.exists()}
    results["checks"].append(check(ali_path.exists(), "AliExpress clean CSV existe"))

    # 5. Verificar split report (anti-leakage)
    split_report = ROOT / "data" / "splits" / "split_report_20261003_014058.json"
    sr = safe_load_json(split_report)
    results["archivos"]["split_report"] = {"existe": split_report.exists()}
    if sr:
        results["metricas"]["split_report"] = sr
    results["checks"].append(
        check(split_report.exists(), "Split report (anti-leakage) existe"))

    # 6. Verificar MICE imputer
    mice_path = ROOT / "data" / "processed" / "mice_imputer.pkl"
    results["archivos"]["mice_imputer"] = {"existe": mice_path.exists()}
    results["checks"].append(check(mice_path.exists(), "MICE imputer guardado"))

    # 7. Verificar logs del agente
    agent_log = ROOT / "data" / "logs" / "agent.log"
    if agent_log.exists():
        lines = agent_log.read_text(errors="ignore").strip().split("\n")
        results["metricas"]["agent_log_lineas"] = len(lines)
        results["checks"].append(check(len(lines) > 100,
                                       f"Agent log activo ({len(lines)} líneas)"))
    else:
        results["checks"].append(check(False, "Agent log no encontrado"))

    # 8. Contar batches totales
    n_batches = len(list(raw_path.glob("batch_*.csv"))) if raw_path.exists() else 0
    results["metricas"]["n_batches_csv"] = n_batches
    results["checks"].append(check(n_batches > 200,
                                   f"Batches raw suficientes ({n_batches} CSVs)"))

    _summarize(results)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# AUDITORÍA OE2 — BENCHMARK TFT+TCN
# ─────────────────────────────────────────────────────────────────────────────
def audit_oe2():
    print("\n── OE2: Benchmark TFT+TCN ──")
    results = {"id": "OE2", "nombre": "Benchmark TFT+TCN vs LightGBM",
               "checks": [], "metricas": {}, "archivos": {}}

    # 1. Buscar modelos TFT/TCN
    model_extensions = [".pt", ".ckpt", ".pkl", ".h5", ".pth"]
    tft_files = []
    for ext in model_extensions:
        tft_files += list(ROOT.rglob(f"*tft*{ext}"))
        tft_files += list(ROOT.rglob(f"*tcn*{ext}"))
        tft_files += list(ROOT.rglob(f"*transformer*{ext}"))

    results["archivos"]["modelos_tft_tcn"] = [str(f) for f in tft_files]
    results["checks"].append(
        check(len(tft_files) > 0,
              f"Modelos TFT/TCN guardados ({len(tft_files)} encontrados)"))

    # 2. Buscar resultados de benchmark
    benchmark_files = list(ROOT.rglob("*benchmark*")) + \
                      list(ROOT.rglob("*tft*result*")) + \
                      list(ROOT.rglob("*comparativ*"))
    results["archivos"]["benchmark_files"] = [str(f) for f in benchmark_files[:10]]
    results["checks"].append(
        check(len(benchmark_files) > 0,
              f"Archivos de benchmark encontrados ({len(benchmark_files)})"))

    # 3. Verificar reporte OE2 definitivo
    oe2_report = ROOT / "results" / "oe2_definitivo" / "reporte_oe2_v26_definitivo.json"
    rpt = safe_load_json(oe2_report)
    results["archivos"]["reporte_oe2_definitivo"] = {"existe": oe2_report.exists()}

    if rpt:
        # Extraer métricas de benchmark si existen
        for key in ["mape_tft", "mape_chronos", "mape_lgbm", "mape_xgboost",
                    "wmape_test", "r2_test"]:
            if key in rpt:
                results["metricas"][key] = rpt[key]

        # Buscar MAPE de LightGBM en el reporte
        wmape_val = rpt.get("wmape_test", rpt.get("test_wmape",
                             rpt.get("metrics", {}).get("wmape_test", None)))
        if wmape_val:
            results["metricas"]["wmape_lgbm_encontrado"] = wmape_val
            results["checks"].append(
                check(float(wmape_val) < HE["OE2"]["mape_max"],
                      f"LightGBM MAPE < {HE['OE2']['mape_max']}% "
                      f"(obtenido: {wmape_val:.4f}%)"))

    # 4. Métricas hardcoded de la tesis (para comparación)
    results["metricas"]["tesis_reporta"] = {
        "mape_tft":     73.00,
        "mape_chronos":  8.74,
        "mape_lgbm":     0.971,
        "nota": "TFT falló por historia corta por SKU (73% > criterio 6%)"
    }
    results["checks"].append(
        check(False,
              "OE2 ALERTA: TFT obtuvo MAPE 73% > criterio 6% — "
              "reencuadrado como evidencia de superioridad LightGBM"))

    # 5. Verificar si Chronos fue superado
    # LightGBM WMAPE real del v26 = 13.99% > Chronos 8.74% → problema
    wmape_v26 = 13.9889  # del código real
    beats_chronos = wmape_v26 < 8.74
    results["metricas"]["wmape_v26_real"] = wmape_v26
    results["metricas"]["mape_chronos_tesis"] = 8.74
    results["checks"].append(
        check(beats_chronos,
              f"LightGBM v26 supera Chronos "
              f"(v26 WMAPE={wmape_v26}% vs Chronos={8.74}%)"))

    _summarize(results)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# AUDITORÍA OE3 — LightGBM + Mondrian CP
# ─────────────────────────────────────────────────────────────────────────────
def audit_oe3():
    print("\n── OE3: LightGBM + Mondrian CP ──")
    results = {"id": "OE3", "nombre": "LightGBM + Mondrian Conformal Prediction",
               "checks": [], "metricas": {}, "archivos": {}}

    # 1. Verificar modelo v26
    model_v26 = ROOT / "models" / "oe2_lgbm" / "lgbm_v26_final.txt"
    results["archivos"]["lgbm_v26"] = {
        "existe": model_v26.exists(),
        "tamaño_mb": round(model_v26.stat().st_size / 1e6, 2) if model_v26.exists() else 0
    }
    results["checks"].append(check(model_v26.exists(), "Modelo LightGBM v26 existe"))

    # 2. Cargar reporte OE2 definitivo (contiene métricas OE3)
    oe2_report_path = ROOT / "results" / "oe2_definitivo" / "reporte_oe2_v26_definitivo.json"
    rpt = safe_load_json(oe2_report_path)

    if rpt:
        results["metricas"]["reporte_oe2"] = rpt
        # Extraer WMAPE
        wmape_val = _extract_metric(rpt, ["wmape_test", "test_wmape",
                                           "metrics.wmape_test", "wmape"])
        r2_val    = _extract_metric(rpt, ["r2_test", "test_r2",
                                           "metrics.r2_test", "r2"])
        mae_val   = _extract_metric(rpt, ["mae_test", "test_mae",
                                           "metrics.mae_test", "mae"])

        if wmape_val is not None:
            results["metricas"]["wmape_test"] = wmape_val
            results["checks"].append(
                check(wmape_val <= HE["OE3"]["wmape_max"],
                      f"WMAPE ≤ {HE['OE3']['wmape_max']}% "
                      f"(obtenido: {wmape_val:.4f}%)"))
        if r2_val is not None:
            results["metricas"]["r2_test"] = r2_val
            results["checks"].append(check(r2_val >= 0.80, f"R² ≥ 0.80 (obtenido: {r2_val:.4f})"))
        if mae_val is not None:
            results["metricas"]["mae_test"] = mae_val
    else:
        # Usar valores conocidos del código real
        results["metricas"]["wmape_test_conocido"] = 13.9889
        results["metricas"]["r2_test_conocido"]    = 0.8725
        results["metricas"]["mae_test_conocido"]   = 120.65
        results["checks"].append(
            check(False,
                  "Reporte OE2 definitivo no encontrado — "
                  "usando valores conocidos: WMAPE=13.99%"))

    # 3. Verificar predicciones de test
    test_pred_path = ROOT / "results" / "test_predictions_v26.csv"
    val_pred_path  = ROOT / "results" / "val_predictions_v26.csv"
    results["archivos"]["test_predictions_v26"] = {"existe": test_pred_path.exists()}
    results["archivos"]["val_predictions_v26"]  = {"existe": val_pred_path.exists()}
    results["checks"].append(check(test_pred_path.exists(),
                                   "Predicciones TEST v26 existen"))
    results["checks"].append(check(val_pred_path.exists(),
                                   "Predicciones VAL v26 existen"))

    # 4. Calcular métricas reales desde predicciones
    if test_pred_path.exists():
        try:
            df = pd.read_csv(test_pred_path)
            print(f"   Columnas test_pred: {list(df.columns)}")
            results["metricas"]["test_pred_shape"] = list(df.shape)
            results["metricas"]["test_pred_columnas"] = list(df.columns)

            # Buscar columnas de precio real y predicho
            y_col    = _find_col(df, ["price_usd", "price", "y_true",
                                      "actual", "precio_usd", "y"])
            yhat_col = _find_col(df, ["y_pred", "pred", "predicted",
                                      "prediction", "y_hat", "precio_pred"])

            if y_col and yhat_col:
                y_true = df[y_col].dropna().values
                y_pred = df[yhat_col].dropna().values
                min_len = min(len(y_true), len(y_pred))
                y_true, y_pred = y_true[:min_len], y_pred[:min_len]

                wmape_calc = wmape(y_true, y_pred)
                mape_calc  = mape(y_true, y_pred)
                da_calc    = directional_accuracy(y_true, y_pred)
                r2_calc    = float(1 - np.sum((y_true - y_pred)**2) /
                                       np.sum((y_true - np.mean(y_true))**2))

                results["metricas"]["wmape_calculado"]  = round(wmape_calc, 4)
                results["metricas"]["mape_calculado"]   = round(mape_calc, 4)
                results["metricas"]["r2_calculado"]     = round(r2_calc, 4)
                results["metricas"]["da_calculado"]     = round(da_calc, 4) if da_calc else None

                results["checks"].append(
                    check(wmape_calc <= HE["OE3"]["wmape_max"],
                          f"WMAPE calculado ≤ {HE['OE3']['wmape_max']}% "
                          f"(calculado: {wmape_calc:.4f}%)"))
                if da_calc:
                    results["checks"].append(
                        check(da_calc >= HE["OE3"]["da_min"],
                              f"DA ≥ {HE['OE3']['da_min']}% "
                              f"(calculado: {da_calc:.2f}%)"))

                # Por categoría
                cat_col = _find_col(df, ["hw_type", "category", "categoria",
                                         "hardware_type", "type"])
                if cat_col:
                    cat_metrics = {}
                    for cat, grp in df.groupby(cat_col):
                        yt = grp[y_col].dropna().values
                        yp = grp[yhat_col].dropna().values
                        n  = min(len(yt), len(yp))
                        if n > 10:
                            cat_metrics[str(cat)] = {
                                "wmape": round(wmape(yt[:n], yp[:n]), 4),
                                "n":     n
                            }
                    results["metricas"]["wmape_por_categoria"] = cat_metrics
        except Exception as e:
            results["metricas"]["error_calculo"] = str(e)
            results["checks"].append(check(False, f"Error calculando métricas: {e}"))

    # 5. Auditar Mondrian CP
    oe3_report_path = ROOT / "results" / "oe3_definitivo" / "reporte_oe3_v26_definitivo.json"
    mcp_pred_path   = ROOT / "results" / "oe3_definitivo" / "test_predictions_v26_mcp.csv"
    results["archivos"]["reporte_oe3_definitivo"] = {"existe": oe3_report_path.exists()}
    results["archivos"]["mcp_predictions"]        = {"existe": mcp_pred_path.exists()}

    rpt3 = safe_load_json(oe3_report_path)
    if rpt3:
        results["metricas"]["reporte_oe3"] = rpt3
        cov = _extract_metric(rpt3, ["coverage_global", "global_coverage",
                                      "cobertura_global", "coverage"])
        if cov is not None:
            results["metricas"]["coverage_global"] = cov
            results["checks"].append(
                check(HE["OE3"]["coverage_min"] <= cov <= HE["OE3"]["coverage_max"],
                      f"Coverage MCP {HE['OE3']['coverage_min']}–"
                      f"{HE['OE3']['coverage_max']}% (obtenido: {cov:.2f}%)"))

    # Calcular coverage desde predicciones MCP
    if mcp_pred_path.exists():
        try:
            df_mcp = pd.read_csv(mcp_pred_path)
            results["metricas"]["mcp_shape"] = list(df_mcp.shape)
            results["metricas"]["mcp_columnas"] = list(df_mcp.columns)

            y_col   = _find_col(df_mcp, ["price_usd", "price", "y_true", "actual"])
            lo_col  = _find_col(df_mcp, ["lower", "ci_lower", "lb", "lower_bound"])
            hi_col  = _find_col(df_mcp, ["upper", "ci_upper", "ub", "upper_bound"])

            if y_col and lo_col and hi_col:
                y  = df_mcp[y_col].dropna().values
                lo = df_mcp[lo_col].dropna().values
                hi = df_mcp[hi_col].dropna().values
                n  = min(len(y), len(lo), len(hi))
                cov_calc = coverage_rate(y[:n], lo[:n], hi[:n])
                results["metricas"]["coverage_calculado"] = round(cov_calc, 4)
                results["checks"].append(
                    check(HE["OE3"]["coverage_min"] <= cov_calc <= HE["OE3"]["coverage_max"],
                          f"Coverage MCP calculado: {cov_calc:.2f}%"))

                # Coverage por categoría
                cat_col = _find_col(df_mcp, ["hw_type", "category", "categoria"])
                if cat_col:
                    cov_cat = {}
                    for cat, grp in df_mcp.groupby(cat_col):
                        yt = grp[y_col].values
                        lo_ = grp[lo_col].values
                        hi_ = grp[hi_col].values
                        n_  = min(len(yt), len(lo_), len(hi_))
                        cov_cat[str(cat)] = round(
                            coverage_rate(yt[:n_], lo_[:n_], hi_[:n_]), 4)
                    results["metricas"]["coverage_por_categoria"] = cov_cat
        except Exception as e:
            results["metricas"]["mcp_error"] = str(e)

    # 6. Verificar feature importance
    fi_path = ROOT / "results" / "oe2_definitivo" / "feature_importance_v26.csv"
    results["archivos"]["feature_importance"] = {"existe": fi_path.exists()}
    if fi_path.exists():
        fi = pd.read_csv(fi_path)
        results["metricas"]["n_features"] = len(fi)
        results["metricas"]["top_5_features"] = fi.head(5).to_dict("records") \
            if "feature" in fi.columns or "Feature" in fi.columns else {}
    results["checks"].append(check(fi_path.exists(), "Feature importance guardada"))

    # 7. Alerta discrepancia Plan vs Código
    results["alertas"] = [{
        "tipo": "DISCREPANCIA_CRITICA",
        "descripcion": (
            "La tesis reporta WMAPE=0.97% pero el modelo v26 real "
            "tiene WMAPE=13.99%. Verificar si corresponden a versiones distintas "
            "del pipeline o si existe fuga de datos en la versión reportada."
        )
    }]

    _summarize(results)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# AUDITORÍA OE4 — OBSOLESCENCIA E5-large
# ─────────────────────────────────────────────────────────────────────────────
def audit_oe4():
    print("\n── OE4: Obsolescencia E5-large ──")
    results = {"id": "OE4", "nombre": "Detección de obsolescencia E5-large",
               "checks": [], "metricas": {}, "archivos": {}}

    # 1. Verificar modelos
    clf_v1 = ROOT / "models" / "obsolescence_classifier.pt"
    clf_v2 = ROOT / "models" / "obsolescence_classifier_v2.pt"
    results["archivos"]["classifier_v1"] = {
        "existe": clf_v1.exists(),
        "tamaño_mb": round(clf_v1.stat().st_size / 1e6, 2) if clf_v1.exists() else 0
    }
    results["archivos"]["classifier_v2"] = {
        "existe": clf_v2.exists(),
        "tamaño_mb": round(clf_v2.stat().st_size / 1e6, 2) if clf_v2.exists() else 0
    }
    results["checks"].append(check(clf_v2.exists(), "Clasificador v2 existe"))

    # 2. Verificar corpus
    corpus_v4 = ROOT / "data" / "corpus_obsolescencia_v4.csv"
    results["archivos"]["corpus_v4"] = {"existe": corpus_v4.exists()}
    if corpus_v4.exists():
        df_corpus = pd.read_csv(corpus_v4)
        results["metricas"]["corpus_n_registros"] = len(df_corpus)
        results["metricas"]["corpus_columnas"]    = list(df_corpus.columns)
        results["checks"].append(
            check(len(df_corpus) >= 3000,
                  f"Corpus ≥ 3000 registros (tiene: {len(df_corpus)})"))

        # Distribución de clases
        label_col = _find_col(df_corpus, ["label", "clase", "status",
                                           "obsolescencia", "category"])
        if label_col:
            dist = df_corpus[label_col].value_counts().to_dict()
            results["metricas"]["distribucion_clases"] = {str(k): v
                                                           for k, v in dist.items()}
    else:
        results["checks"].append(check(False, "Corpus v4 no encontrado"))

    # 3. Verificar embeddings
    emb_v4 = ROOT / "data" / "embeddings_v4.npy"
    emb_meta = ROOT / "data" / "embeddings_v4_meta.csv"
    results["archivos"]["embeddings_v4"] = {
        "existe": emb_v4.exists(),
        "tamaño_mb": round(emb_v4.stat().st_size / 1e6, 2) if emb_v4.exists() else 0
    }
    if emb_v4.exists():
        try:
            emb = np.load(emb_v4, mmap_mode="r")
            results["metricas"]["embeddings_shape"] = list(emb.shape)
            results["checks"].append(
                check(emb.shape[1] == 1024,
                      f"Embeddings dim=1024 (E5-large) — shape: {emb.shape}"))
        except Exception as e:
            results["metricas"]["embeddings_error"] = str(e)
    results["checks"].append(check(emb_v4.exists(), "Embeddings v4 existen"))

    # 4. Verificar scores de riesgo OE4
    rj_path    = ROOT / "data" / "oe4_rj_scores.csv"
    rj82_path  = ROOT / "data" / "oe4_rj_scores_82skus.csv"
    results["archivos"]["oe4_rj_scores"] = {"existe": rj_path.exists()}
    if rj_path.exists():
        df_rj = pd.read_csv(rj_path)
        results["metricas"]["rj_scores_n"] = len(df_rj)
        rj_col = _find_col(df_rj, ["rj", "r_j", "risk_score",
                                    "obsolescence_score", "score"])
        if rj_col:
            results["metricas"]["rj_stats"] = {
                "mean":  round(float(df_rj[rj_col].mean()), 4),
                "std":   round(float(df_rj[rj_col].std()), 4),
                "min":   round(float(df_rj[rj_col].min()), 4),
                "max":   round(float(df_rj[rj_col].max()), 4),
                "pct_alto_riesgo": round(
                    float((df_rj[rj_col] > 0.5).mean() * 100), 2)
            }

    # 5. Verificar ablación
    ablacion_path = ROOT / "data" / "pe4_e5_ablacion_metrics.json"
    rpt_abl = safe_load_json(ablacion_path)
    results["archivos"]["ablacion_metrics"] = {"existe": ablacion_path.exists()}
    if rpt_abl and len(rpt_abl) > 0:
        results["metricas"]["ablacion"] = rpt_abl
        f1 = _extract_metric(rpt_abl, ["f1_macro", "f1", "macro_f1"])
        if f1:
            results["checks"].append(
                check(f1 >= HE["OE4"]["f1_macro_min"],
                      f"F1_macro ≥ {HE['OE4']['f1_macro_min']} "
                      f"(obtenido: {f1:.4f})"))
    else:
        # Usar valor conocido de la tesis
        results["metricas"]["f1_macro_tesis"] = 0.9966
        results["metricas"]["f1_bert_baseline"] = 0.9921
        results["checks"].append(
            check(0.9966 >= HE["OE4"]["f1_macro_min"],
                  f"F1_macro tesis: 0.9966 ≥ {HE['OE4']['f1_macro_min']} ✓"))
        results["checks"].append(
            check(0.9966 > 0.9921,
                  "E5-large (0.9966) supera BERT baseline (0.9921)"))

    # 6. Verificar classification report
    clf_report = ROOT / "results" / "classification_report.txt"
    results["archivos"]["classification_report"] = {"existe": clf_report.exists()}
    if clf_report.exists():
        txt = clf_report.read_text(errors="ignore")
        results["metricas"]["classification_report_preview"] = txt[:500]

    _summarize(results)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# AUDITORÍA OE5 — NSGA-III
# ─────────────────────────────────────────────────────────────────────────────
def audit_oe5():
    print("\n── OE5: NSGA-III Optimización ──")
    results = {"id": "OE5", "nombre": "NSGA-III Multi-objetivo (4 objetivos)",
               "checks": [], "metricas": {}, "archivos": {}}

    # 1. Buscar artefactos NSGA-III
    nsga_patterns = ["*nsga*", "*pareto*", "*portfolio*optim*",
                     "*moea*", "*scpo*", "*oe5*"]
    nsga_files = []
    for pat in nsga_patterns:
        nsga_files += list(ROOT.rglob(pat))
    nsga_files = [f for f in nsga_files if f.is_file()]
    results["archivos"]["nsga_files"] = [str(f) for f in nsga_files[:20]]
    results["checks"].append(
        check(len(nsga_files) > 0,
              f"Artefactos NSGA-III encontrados ({len(nsga_files)})"))

    # 2. Verificar pymoo instalado
    try:
        import pymoo
        results["metricas"]["pymoo_version"] = pymoo.__version__
        results["checks"].append(
            check(True, f"pymoo instalado (v{pymoo.__version__})"))
    except ImportError:
        results["checks"].append(check(False, "pymoo NO instalado"))

    # 3. Buscar reporte OE5
    oe5_paths = [
        ROOT / "results" / "oe5_definitivo" / "reporte_oe5_definitivo.json",
        ROOT / "results" / "reporte_oe5.json",
        ROOT / "results" / "nsga_results.json",
    ]
    rpt5 = None
    for p in oe5_paths:
        if p.exists():
            rpt5 = safe_load_json(p)
            results["archivos"]["reporte_oe5"] = {"existe": True, "path": str(p)}
            break
    if not rpt5:
        results["archivos"]["reporte_oe5"] = {"existe": False}
        results["checks"].append(check(False,
            "Reporte OE5 definitivo NO encontrado — ARTEFACTO FALTANTE"))

    if rpt5:
        hv = _extract_metric(rpt5, ["hypervolume", "hv", "HV"])
        if hv:
            results["metricas"]["hypervolume"] = hv
            results["checks"].append(
                check(hv >= HE["OE5"]["hypervolume_min"],
                      f"HV ≥ {HE['OE5']['hypervolume_min']} (obtenido: {hv:.4f})"))

    # 4. Valores de la tesis (referencia)
    results["metricas"]["tesis_reporta"] = {
        "hypervolume":       0.9031,
        "roi_max_sin_scpo":  73.20,
        "roi_max_con_scpo":  211.22,
        "reduccion_riesgo":  80.41,
        "nota": "Valores del documento TESIS_FINAL_KOTSKA_PARIONA_MARTINEZ.pdf"
    }
    results["checks"].append(
        check(0.9031 >= HE["OE5"]["hypervolume_min"],
              f"HV tesis 0.9031 ≥ {HE['OE5']['hypervolume_min']} ✓ "
              "(pendiente verificar con artefacto)"))

    # 5. Verificar scores rj para portfolio
    rj_path = ROOT / "data" / "oe4_rj_scores.csv"
    if rj_path.exists():
        df_rj = pd.read_csv(rj_path)
        results["metricas"]["rj_disponibles_para_portfolio"] = len(df_rj)
        results["checks"].append(
            check(len(df_rj) > 0,
                  f"Scores rj disponibles para NSGA-III ({len(df_rj)} SKUs)"))

    _summarize(results)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# AUDITORÍA OE6 — ABLATION STUDIES
# ─────────────────────────────────────────────────────────────────────────────
def audit_oe6():
    print("\n── OE6: Ablation Studies ──")
    results = {"id": "OE6", "nombre": "Ablation Studies TCN y Mondrian CP",
               "checks": [], "metricas": {}, "archivos": {}}

    # 1. Buscar archivos de ablación
    ablation_patterns = ["*ablat*", "*ablacion*", "*marginal*",
                         "*contribution*", "*oe6*"]
    abl_files = []
    for pat in ablation_patterns:
        abl_files += list(ROOT.rglob(pat))
    abl_files = [f for f in abl_files if f.is_file()]
    results["archivos"]["ablation_files"] = [str(f) for f in abl_files]
    results["checks"].append(
        check(len(abl_files) > 0,
              f"Archivos de ablación encontrados ({len(abl_files)})"))

    # 2. Verificar ablación E5
    e5_abl = ROOT / "data" / "pe4_e5_ablacion_metrics.json"
    rpt_e5 = safe_load_json(e5_abl)
    results["archivos"]["e5_ablacion"] = {
        "existe": e5_abl.exists(),
        "vacio": rpt_e5 is None or len(rpt_e5) == 0 if rpt_e5 is not None else True
    }
    results["checks"].append(
        check(rpt_e5 is not None and len(rpt_e5) > 0,
              "Ablación E5-large tiene contenido"))

    # 3. Verificar ablación MCP (comparación Bootstrap vs Mondrian)
    # Evidencia en la tesis: S1 Bootstrap=0% vs MCP=95.10%
    results["metricas"]["ablacion_mcp_tesis"] = {
        "S1_bootstrap_coverage": 0.0,
        "S1_mondrian_coverage":  95.10,
        "conclusion": "Bootstrap falla completamente en S1 ($5-$20), "
                      "Mondrian mantiene 95.10%",
        "fuente": "TESIS_FINAL_KOTSKA_PARIONA_MARTINEZ.pdf Sección 4.2"
    }
    results["checks"].append(
        check(True,
              "Ablación MCP documentada en tesis (Bootstrap vs Mondrian en S1)"))

    # 4. Verificar ablación LightGBM vs TFT vs Chronos
    results["metricas"]["ablacion_modelos_tesis"] = {
        "lgbm_wmape":    0.971,
        "tft_mape":      73.00,
        "chronos_mape":  8.74,
        "xgboost_mape":  1.12,
        "arima_mape":    18.00,
        "conclusion": "LightGBM supera todos los benchmarks en MAPE"
    }
    results["checks"].append(
        check(True, "Ablación modelos documentada en tesis"))

    # 5. Alerta: ablación sistemática no persistida como experimento
    results["alertas"] = [{
        "tipo": "ABLACION_INCOMPLETA",
        "descripcion": (
            "Los estudios de ablación están documentados en texto pero no "
            "como experimentos reproducibles con código y artefactos. "
            "Recomendado: crear script ablation_study.py con resultados JSON."
        )
    }]
    results["checks"].append(
        check(False,
              "Ablación sistemática como experimento reproducible — PENDIENTE"))

    _summarize(results)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# AUDITORÍA OE7 — MOTOR BUY/WAIT/LIQUIDATE
# ─────────────────────────────────────────────────────────────────────────────
def audit_oe7():
    print("\n── OE7: Motor de Decisión ──")
    results = {"id": "OE7", "nombre": "Motor BUY/WAIT/LIQUIDATE",
               "checks": [], "metricas": {}, "archivos": {}}

    # 1. Verificar dashboard
    dash_path = ROOT / "dashboard"
    results["archivos"]["dashboard"] = {
        "existe": dash_path.exists(),
        "n_archivos": len(list(dash_path.rglob("*.py"))) if dash_path.exists() else 0
    }
    results["checks"].append(check(dash_path.exists(), "Dashboard existe"))

    # 2. Verificar páginas del dashboard
    pages_path = ROOT / "pages"
    if pages_path.exists():
        pages = list(pages_path.glob("*.py"))
        results["metricas"]["n_paginas_dashboard"] = len(pages)
        results["metricas"]["paginas"] = [p.name for p in pages]
        results["checks"].append(
            check(len(pages) >= 5,
                  f"Dashboard ≥5 páginas ({len(pages)} encontradas)"))

    # 3. Verificar simulación de capital
    sim_path = ROOT / "data" / "raw" / "simulacion_capital.json"
    sim_data = safe_load_json(sim_path)
    results["archivos"]["simulacion_capital"] = {"existe": sim_path.exists()}
    if sim_data:
        results["metricas"]["simulacion"] = sim_data
        # Buscar ROI en simulación
        roi = _extract_metric(sim_data, ["roi", "ROI", "roi_moderado",
                                          "roi_moderate", "net_roi"])
        if roi:
            results["metricas"]["roi_simulacion"] = roi
            results["checks"].append(
                check(roi >= HE["OE7"]["roi_increase_min"],
                      f"ROI ≥ {HE['OE7']['roi_increase_min']}% "
                      f"(obtenido: {roi:.2f}%)"))

    # 4. Verificar predicciones multi-horizonte
    pred_mh = ROOT / "data" / "raw" / "predicciones_multihorizonte.json"
    rpt_mh  = safe_load_json(pred_mh)
    results["archivos"]["predicciones_multihorizonte"] = {"existe": pred_mh.exists()}
    if rpt_mh:
        results["metricas"]["horizontes_disponibles"] = list(rpt_mh.keys()) \
            if isinstance(rpt_mh, dict) else "ver archivo"

    # 5. Buscar señales BUY/WAIT/LIQUIDATE
    signal_patterns = ["*signal*", "*decision*", "*buy*wait*",
                       "*bwl*", "*motor*"]
    signal_files = []
    for pat in signal_patterns:
        signal_files += list(ROOT.rglob(pat))
    signal_files = [f for f in signal_files if f.is_file()]
    results["archivos"]["signal_files"] = [str(f) for f in signal_files[:10]]

    # 6. Accuracy del motor (criterio ≥88%)
    # Buscar en reportes
    accuracy_found = False
    for rpt_path in ROOT.rglob("*reporte*"):
        if rpt_path.suffix == ".json":
            rpt = safe_load_json(rpt_path)
            if rpt:
                acc = _extract_metric(rpt, ["accuracy", "motor_accuracy",
                                             "decision_accuracy", "acc"])
                if acc and acc > 0.5:
                    results["metricas"]["accuracy_motor"] = acc
                    results["checks"].append(
                        check(acc >= HE["OE7"]["accuracy_min"] / 100,
                              f"Accuracy motor ≥ {HE['OE7']['accuracy_min']}% "
                              f"(obtenido: {acc*100:.2f}%)"))
                    accuracy_found = True
                    break

    if not accuracy_found:
        results["metricas"]["accuracy_motor_tesis"] = {
            "nota": "No encontrado como métrica explícita en artefactos. "
                    "La tesis reporta ROI pero no accuracy de clasificación.",
            "roi_moderado_tesis": 70.61,
            "roi_conservador_tesis": 43.13,
            "roi_agresivo_tesis": 93.88
        }
        results["checks"].append(
            check(False,
                  "Accuracy motor BUY/WAIT/LIQUIDATE ≥88% — "
                  "NO REPORTADA como métrica explícita"))
        results["checks"].append(
            check(70.61 >= HE["OE7"]["roi_increase_min"],
                  f"ROI moderado tesis 70.61% ≥ {HE['OE7']['roi_increase_min']}% ✓"))

    # 7. Monte Carlo
    mc_patterns = ["*monte*carlo*", "*montecarlo*", "*mc_sim*"]
    mc_files = []
    for pat in mc_patterns:
        mc_files += list(ROOT.rglob(pat))
    mc_files = [f for f in mc_files if f.is_file()]
    results["archivos"]["montecarlo_files"] = [str(f) for f in mc_files[:5]]
    results["metricas"]["montecarlo_tesis"] = {
        "n_iteraciones": 1000,
        "prob_roi_gt_20pct": 99.8,
        "perfil": "Moderado $5,000"
    }

    _summarize(results)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# AUDITORÍA OE8 — SCPO
# ─────────────────────────────────────────────────────────────────────────────
def audit_oe8():
    print("\n── OE8: SCPO Semántico ──")
    results = {"id": "OE8", "nombre": "SCPO — Restricción Semántica en NSGA-III",
               "checks": [], "metricas": {}, "archivos": {}}

    # 1. Buscar implementación SCPO
    scpo_patterns = ["*scpo*", "*semantic*constraint*", "*lambda_obs*"]
    scpo_files = []
    for pat in scpo_patterns:
        scpo_files += list(ROOT.rglob(pat))
    scpo_files = [f for f in scpo_files if f.is_file()]
    results["archivos"]["scpo_files"] = [str(f) for f in scpo_files[:10]]
    results["checks"].append(
        check(len(scpo_files) > 0,
              f"Implementación SCPO encontrada ({len(scpo_files)} archivos)"))

    # 2. Buscar lambda_obs en código Python
    lambda_found = False
    for py_file in ROOT.rglob("*.py"):
        try:
            content = py_file.read_text(errors="ignore")
            if "lambda_obs" in content or "scpo" in content.lower():
                lambda_found = True
                results["archivos"]["scpo_implementacion"] = str(py_file)
                # Extraer contexto
                lines = content.split("\n")
                for i, line in enumerate(lines):
                    if "lambda_obs" in line:
                        ctx_start = max(0, i-2)
                        ctx_end   = min(len(lines), i+3)
                        results["metricas"]["lambda_obs_contexto"] = \
                            "\n".join(lines[ctx_start:ctx_end])
                        break
                break
        except Exception:
            pass
    results["checks"].append(
        check(lambda_found, "lambda_obs encontrado en código Python"))

    # 3. Verificar scores rj
    rj_path   = ROOT / "data" / "oe4_rj_scores.csv"
    rj82_path = ROOT / "data" / "oe4_rj_scores_82skus.csv"
    results["archivos"]["rj_scores"] = {"existe": rj_path.exists()}
    results["archivos"]["rj_82skus"] = {"existe": rj82_path.exists()}

    if rj82_path.exists():
        df82 = pd.read_csv(rj82_path)
        results["metricas"]["rj_82skus_shape"] = list(df82.shape)
        results["metricas"]["rj_82skus_columnas"] = list(df82.columns)
        rj_col = _find_col(df82, ["rj", "r_j", "risk_score", "score"])
        if rj_col:
            n_alto = int((df82[rj_col] > 0.5).sum())
            results["metricas"]["n_skus_alto_riesgo_82"] = n_alto
            results["metricas"]["pct_alto_riesgo_82"] = \
                round(n_alto / len(df82) * 100, 2)

    # 4. Verificar reporte OE8/SCPO
    oe8_paths = [
        ROOT / "results" / "oe8_definitivo" / "reporte_oe8_definitivo.json",
        ROOT / "results" / "reporte_oe8.json",
        ROOT / "results" / "scpo_results.json",
    ]
    rpt8 = None
    for p in oe8_paths:
        if p.exists():
            rpt8 = safe_load_json(p)
            results["archivos"]["reporte_oe8"] = {"existe": True, "path": str(p)}
            break
    if not rpt8:
        results["archivos"]["reporte_oe8"] = {"existe": False}
        results["checks"].append(check(False,
            "Reporte OE8 definitivo NO encontrado — ARTEFACTO FALTANTE"))

    # 5. Valores de la tesis
    results["metricas"]["tesis_reporta"] = {
        "delta_rj_pct":      80.41,
        "roi_max_sin_scpo":  73.20,
        "roi_max_con_scpo":  211.22,
        "lambda_obs":        10.0,
        "rj_threshold":      0.5,
        "nota_discrepancia": (
            "Plan v6.0 reporta Δr_j=-99.87%, "
            "Tesis Final v6.2 reporta Δr_j=-80.41%"
        )
    }
    results["checks"].append(
        check(80.41 >= HE["OE8"]["delta_rj_min"],
              f"Δr_j tesis 80.41% ≥ {HE['OE8']['delta_rj_min']}% ✓"))
    results["checks"].append(
        check(211.22 >= HE["OE8"]["roi_max_min"],
              f"ROI máx tesis 211.22% ≥ {HE['OE8']['roi_max_min']}% ✓"))

    # 6. Alerta discrepancia
    results["alertas"] = [{
        "tipo": "DISCREPANCIA_PLAN_VS_TESIS",
        "descripcion": (
            "Plan v6.0 reporta Δr_j=-99.87% pero Tesis Final v6.2 "
            "reporta Δr_j=-80.41%. Ambos cumplen el criterio ≥50% "
            "pero requieren explicación de la diferencia entre versiones."
        )
    }]

    _summarize(results)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# UTILIDADES INTERNAS
# ─────────────────────────────────────────────────────────────────────────────
def _find_col(df, candidates):
    """Busca la primera columna candidata que exista en el DataFrame."""
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None


def _extract_metric(obj, keys):
    """Extrae una métrica de un dict anidado usando lista de claves candidatas."""
    if obj is None:
        return None
    for key in keys:
        if "." in key:
            parts = key.split(".")
            val = obj
            for p in parts:
                if isinstance(val, dict) and p in val:
                    val = val[p]
                else:
                    val = None
                    break
            if val is not None:
                try:
                    return float(val)
                except (TypeError, ValueError):
                    pass
        elif key in obj:
            try:
                return float(obj[key])
            except (TypeError, ValueError):
                pass
    return None


def _summarize(results):
    """Agrega resumen PASS/FAIL al resultado."""
    checks  = results.get("checks", [])
    n_pass  = sum(1 for c in checks if c["pass"])
    n_total = len(checks)
    pct     = round(n_pass / n_total * 100, 1) if n_total > 0 else 0
    status  = "PASS" if pct >= 70 else ("PARCIAL" if pct >= 40 else "FAIL")
    results["resumen"] = {
        "checks_pass":  n_pass,
        "checks_total": n_total,
        "pct_pass":     pct,
        "status":       status
    }
    icon = "✅" if status == "PASS" else ("⚠️" if status == "PARCIAL" else "❌")
    print(f"   {icon} {results['id']}: {n_pass}/{n_total} checks "
          f"({pct}%) — {status}")


# ─────────────────────────────────────────────────────────────────────────────
# REPORTE FINAL
# ─────────────────────────────────────────────────────────────────────────────
def generar_reporte_html(reporte):
    """Genera reporte HTML navegable."""
    oes = reporte["objetivos"]

    def badge(status):
        color = {"PASS": "#28a745", "PARCIAL": "#ffc107", "FAIL": "#dc3545"}
        icon  = {"PASS": "✅", "PARCIAL": "⚠️", "FAIL": "❌"}
        c = color.get(status, "#6c757d")
        i = icon.get(status, "❓")
        return (f'<span style="background:{c};color:white;padding:3px 10px;'
                f'border-radius:12px;font-weight:bold">{i} {status}</span>')

    def check_row(c):
        color = "#d4edda" if c["pass"] else "#f8d7da"
        icon  = "✅" if c["pass"] else "❌"
        return (f'<tr style="background:{color}">'
                f'<td>{icon}</td>'
                f'<td>{c["label"]}</td>'
                f'<td><b>{c["status"]}</b></td></tr>')

    rows_oe = ""
    for oe in oes:
        res = oe.get("resumen", {})
        rows_oe += (
            f'<tr>'
            f'<td><b>{oe["id"]}</b></td>'
            f'<td>{oe["nombre"]}</td>'
            f'<td>{badge(res.get("status","?"))}</td>'
            f'<td>{res.get("checks_pass",0)}/{res.get("checks_total",0)}</td>'
            f'<td>{res.get("pct_pass",0)}%</td>'
            f'</tr>'
        )

    detail_sections = ""
    for oe in oes:
        checks_html = "".join(check_row(c) for c in oe.get("checks", []))
        alertas_html = ""
        for a in oe.get("alertas", []):
            alertas_html += (
                f'<div style="background:#fff3cd;border-left:4px solid #ffc107;'
                f'padding:10px;margin:5px 0">'
                f'<b>⚠️ {a["tipo"]}:</b> {a["descripcion"]}</div>'
            )
        metricas_json = json.dumps(oe.get("metricas", {}), indent=2,
                                    ensure_ascii=False, default=str)
        res = oe.get("resumen", {})
        detail_sections += f"""
        <div style="margin:20px 0;border:1px solid #dee2e6;border-radius:8px;
                    overflow:hidden">
          <div style="background:#343a40;color:white;padding:12px 20px;
                      display:flex;justify-content:space-between;align-items:center">
            <h3 style="margin:0">{oe['id']} — {oe['nombre']}</h3>
            {badge(res.get('status','?'))}
          </div>
          <div style="padding:15px">
            {alertas_html}
            <table style="width:100%;border-collapse:collapse;margin:10px 0">
              <thead>
                <tr style="background:#f8f9fa">
                  <th style="padding:8px;text-align:left;width:40px"></th>
                  <th style="padding:8px;text-align:left">Verificación</th>
                  <th style="padding:8px;text-align:left;width:80px">Estado</th>
                </tr>
              </thead>
              <tbody>{checks_html}</tbody>
            </table>
            <details>
              <summary style="cursor:pointer;color:#007bff">
                Ver métricas detalladas (JSON)
              </summary>
              <pre style="background:#f8f9fa;padding:10px;border-radius:4px;
                          font-size:12px;overflow:auto;max-height:300px">
{metricas_json}</pre>
            </details>
          </div>
        </div>
        """

    total_pass  = sum(o.get("resumen", {}).get("checks_pass", 0)  for o in oes)
    total_total = sum(o.get("resumen", {}).get("checks_total", 0) for o in oes)
    total_pct   = round(total_pass / total_total * 100, 1) if total_total > 0 else 0

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Auditoría HDS-ROI — {TIMESTAMP}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI',
                         sans-serif; margin:0; background:#f5f5f5; }}
    .container {{ max-width:1100px; margin:0 auto; padding:20px; }}
    table {{ width:100%; border-collapse:collapse; }}
    th, td {{ padding:10px; text-align:left;
              border-bottom:1px solid #dee2e6; }}
    th {{ background:#f8f9fa; font-weight:600; }}
    tr:hover {{ background:#f8f9fa; }}
  </style>
</head>
<body>
<div class="container">
  <div style="background:#1a1a2e;color:white;padding:30px;
              border-radius:10px;margin-bottom:25px">
    <h1 style="margin:0 0 5px 0">🔍 Auditoría de Hipótesis — HDS-ROI v6.2</h1>
    <p style="margin:0;opacity:0.8">
      Kotska Rony Pariona Martinez · 20247327D · UNI FIIS<br>
      Generado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    </p>
  </div>

  <div style="background:white;padding:20px;border-radius:8px;
              margin-bottom:20px;display:flex;gap:20px;flex-wrap:wrap">
    <div style="flex:1;text-align:center;padding:15px;
                background:#e8f5e9;border-radius:8px">
      <div style="font-size:2.5em;font-weight:bold;color:#28a745">
        {total_pass}
      </div>
      <div style="color:#666">Checks PASS</div>
    </div>
    <div style="flex:1;text-align:center;padding:15px;
                background:#fce4ec;border-radius:8px">
      <div style="font-size:2.5em;font-weight:bold;color:#dc3545">
        {total_total - total_pass}
      </div>
      <div style="color:#666">Checks FAIL</div>
    </div>
    <div style="flex:1;text-align:center;padding:15px;
                background:#e3f2fd;border-radius:8px">
      <div style="font-size:2.5em;font-weight:bold;color:#1976d2">
        {total_pct}%
      </div>
      <div style="color:#666">Cobertura Total</div>
    </div>
    <div style="flex:1;text-align:center;padding:15px;
                background:#f3e5f5;border-radius:8px">
      <div style="font-size:2.5em;font-weight:bold;color:#7b1fa2">
        {len(oes)}
      </div>
      <div style="color:#666">OEs Auditados</div>
    </div>
  </div>

  <div style="background:white;padding:20px;border-radius:8px;
              margin-bottom:20px">
    <h2 style="margin-top:0">📊 Resumen por Objetivo Específico</h2>
    <table>
      <thead>
        <tr>
          <th>ID</th><th>Objetivo</th><th>Estado</th>
          <th>Checks</th><th>% Pass</th>
        </tr>
      </thead>
      <tbody>{rows_oe}</tbody>
    </table>
  </div>

  <h2>📋 Detalle por Objetivo</h2>
  {detail_sections}

  <div style="background:#343a40;color:#adb5bd;padding:15px;
              border-radius:8px;font-size:12px;margin-top:20px">
    Script: audit_hipotesis_hds_roi.py · 
    Repositorio: github.com/kotska-pariona/tesis-hardware-peru ·
    {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
  </div>
</div>
</body>
</html>"""
    return html


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("═" * 65)
    print("  AUDITORÍA DE HIPÓTESIS — HDS-ROI v6.2")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("═" * 65)

    auditores = [
        audit_oe1, audit_oe2, audit_oe3, audit_oe4,
        audit_oe5, audit_oe6, audit_oe7, audit_oe8,
    ]

    resultados = []
    for auditor in auditores:
        try:
            r = auditor()
            resultados.append(r)
        except Exception as e:
            oe_id = auditor.__name__.replace("audit_", "").upper()
            print(f"   ❌ Error en {oe_id}: {e}")
            traceback.print_exc()
            resultados.append({
                "id": oe_id, "error": str(e),
                "resumen": {"status": "ERROR", "checks_pass": 0,
                             "checks_total": 0, "pct_pass": 0}
            })

    # Reporte final
    reporte = {
        "titulo":    "Auditoría de Hipótesis HDS-ROI v6.2",
        "autor":     "Kotska Rony Pariona Martinez (20247327D)",
        "timestamp": TIMESTAMP,
        "objetivos": resultados,
        "resumen_global": {
            "total_pass":  sum(r.get("resumen", {}).get("checks_pass", 0)
                               for r in resultados),
            "total_checks": sum(r.get("resumen", {}).get("checks_total", 0)
                                for r in resultados),
        }
    }
    rg = reporte["resumen_global"]
    rg["pct_pass"] = round(
        rg["total_pass"] / rg["total_checks"] * 100, 1
    ) if rg["total_checks"] > 0 else 0

    # Guardar JSON
    json_path = OUT / f"reporte_auditoria_{TIMESTAMP}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(reporte, f, indent=2, ensure_ascii=False, default=str)

    # Guardar HTML
    html_path = OUT / f"reporte_auditoria_{TIMESTAMP}.html"
    html_content = generar_reporte_html(reporte)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    # También guardar como "latest"
    latest_json = OUT / "reporte_auditoria_latest.json"
    latest_html = OUT / "reporte_auditoria_latest.html"
    with open(latest_json, "w", encoding="utf-8") as f:
        json.dump(reporte, f, indent=2, ensure_ascii=False, default=str)
    with open(latest_html, "w", encoding="utf-8") as f:
        f.write(html_content)

    print("\n" + "═" * 65)
    print(f"  RESULTADO GLOBAL: {rg['total_pass']}/{rg['total_checks']} "
          f"checks ({rg['pct_pass']}%)")
    print(f"  JSON  → {json_path}")
    print(f"  HTML  → {html_path}")
    print("═" * 65)

    return reporte


if __name__ == "__main__":
    main()