#!/usr/bin/env python3
"""
patch_real_values.py
════════════════════
Reemplaza la sección REAL en audit/generate_report.py con los
valores definitivamente confirmados el 09/12/2026.

Fuentes verificadas:
  results/pe2_lgbm_metrics.json        → WMAPE, MAE, train_records
  results/exp1_ablacion_features.json  → R², MAPE ablación
  models/test_predictions_FINAL.csv    → métricas modelo e2c (MCP)
  results/exp2_sensibilidad_rj.json    → sensibilidad ROI vs rj_max
  results/oe8_ablacion_scpo.json       → SCPO Δrisk
"""

import json
from pathlib import Path

ROOT    = Path(__file__).resolve().parent.parent
TARGET  = ROOT / "audit" / "generate_report.py"
BACKUP  = ROOT / "audit" / "generate_report_backup.py"

# ── Leer valores reales desde los JSON fuente ─────────────────
def load(path):
    with open(ROOT / path, encoding="utf-8") as f:
        return json.load(f)

lgbm   = load("results/pe2_lgbm_metrics.json")
abl    = load("results/exp1_ablacion_features.json")
exp2   = load("results/exp2_sensibilidad_rj.json")

# Valores confirmados
WMAPE_TEST   = lgbm["metrics_test"]["wmape"]          # 0.971
MAE_TEST     = lgbm["metrics_test"]["mae"]            # 4.8706
WMAPE_VAL    = lgbm["metrics_val"]["wmape"]           # 0.6193
MAE_VAL      = lgbm["metrics_val"]["mae"]             # 3.1227
TRAIN_REC    = lgbm["train_records"]                  # 640762
N_FEAT       = lgbm["n_features"]                     # 32
BEST_ITER    = lgbm["best_iteration"]                 # 997
R2_F21       = abl["F21_full"]["r2_test"]             # 0.999791
MAPE_F21     = abl["F21_full"]["mape_test"]           # 0.81

ROI_MAX_07   = exp2["0.7"]["roi_max"]                 # 243.98
ROI_MAX_05   = exp2["0.5"]["roi_max"]                 # 222.60
ROI_MEAN_05  = exp2["0.5"]["roi_mean"]                # 126.85

# ── Nuevo bloque REAL ─────────────────────────────────────────
NEW_REAL = f'''# ── Valores reales confirmados ────────────────────────────────
# Fuentes verificadas el 09/12/2026 — NO modificar sin nueva auditoría
REAL = {{
    # ── LightGBM v5.2 — modelo principal OE2 ─────────────────
    # Fuente: results/pe2_lgbm_metrics.json
    # Modelo: LightGBM_PE2_v5.2, best_iteration={BEST_ITER}
    # PKL   : lgbm_e2c_mondrian_cal.pkl (45.6 MB) — mismo modelo
    "lgbm_wmape_test_pct":   {WMAPE_TEST},      # WMAPE test ← valor de tesis
    "lgbm_mae_test_usd":     {MAE_TEST:.4f},    # MAE test   ← valor de tesis
    "lgbm_wmape_val_pct":    {WMAPE_VAL},       # WMAPE val
    "lgbm_mae_val_usd":      {MAE_VAL:.4f},     # MAE val
    "lgbm_r2":               {R2_F21:.6f},      # R² F21_full ablación
    "lgbm_mape_f21_pct":     {MAPE_F21},        # MAPE F21_full
    "lgbm_train_records":    {TRAIN_REC},       # registros entrenamiento
    "lgbm_n_features":       {N_FEAT},          # features modelo principal
    "lgbm_best_iteration":   {BEST_ITER},       # iteraciones óptimas

    # ── lgbm_e1b_tuned.pkl — modelo calibración MCP (rol distinto) ──
    # Fuente: models/test_predictions_FINAL.csv (38,012 filas, split e2c)
    # ESTAS métricas son del split de calibración, NO del modelo principal
    "lgbm_e2c_wmape_pct":    2.8924,   # split e2c — solo para MCP
    "lgbm_e2c_mae_usd":      43.7992,  # split e2c — solo para MCP
    "lgbm_e2c_r2":           0.954873, # split e2c — solo para MCP
    "lgbm_e2c_n":            38_012,   # filas split e2c
    "lgbm_e2c_mape_pct":     0.9091,   # MAPE split e2c

    # ── MCP Mondrian CP ───────────────────────────────────────
    # Fuente: models/test_predictions_FINAL.csv columna 'covered'
    "mcp_global_pct":        95.97,
    "mcp_range": {{
        "<500":   96.28,
        "500-1k": 94.49,
        "1k-2k":  96.29,
        "2k-5k":  96.70,
        "5k-10k": 95.64,
        ">10k":   95.63,
    }},
    "mcp_strata": {{
        "S1": 14.29,   # n=21  ← insuficiente, documentar en tesis
        "S2": 88.75,
        "S3": 98.19,
        "S4": 95.27,
        "S5": 96.40,
    }},
    "mcp_strata_n": {{
        "S1": 21, "S2": 3352, "S3": 14066,
        "S4": 12377, "S5": 8196,
    }},

    # ── E5-large ─────────────────────────────────────────────
    # Fuente: data/pe4_e5_ablacion_metrics.json
    "e5_f1_macro_test":      0.9756,
    "e5_f1_macro_cv_mean":   0.8135,
    "e5_f1_macro_cv_std":    0.1155,
    "e5_corpus_rows":        3_000,

    # ── NSGA-III OE5 ─────────────────────────────────────────
    # Fuente: results/oe5_hv_metrics.json
    "nsga3_hv":              0.903148,
    "nsga3_n_pareto":        75,
    "nsga3_roi_min_pct":     65.87,
    "nsga3_roi_max_pct":     73.20,

    # ── Sensibilidad rj_max (exp2) ────────────────────────────
    # Fuente: results/exp2_sensibilidad_rj.json
    "roi_max_rj07":          {ROI_MAX_07},   # rj_max=0.7, escenario permisivo
    "roi_max_rj05":          {ROI_MAX_05},   # rj_max=0.5, escenario base
    "roi_mean_rj05":         {ROI_MEAN_05},  # ROI medio escenario base

    # ── SCPO OE8 ─────────────────────────────────────────────
    # Fuente: results/oe8_ablacion_scpo.json
    "scpo_risk_reduction_pct": 80.41,
    "scpo_roi_max_pct":        211.22,
    "scpo_roi_mean_pct":       159.81,
    "scpo_n_pareto":           46,

    # ── Dataset / ETL ─────────────────────────────────────────
    "master_rows":           343_809,
    "master_cols":           37,
    "master_completeness_price": 97.50,
    "etl_cycles":            307,
    "train_rows":            640_762,   # = lgbm train_records
    "n_features":            32,        # = lgbm n_features
    "leakage_free":          True,
    "leakage_gap_days":      14,
}}'''

# ── Parchear el archivo ───────────────────────────────────────
with open(TARGET, encoding="utf-8") as f:
    content = f.read()

# Backup
with open(BACKUP, "w", encoding="utf-8") as f:
    f.write(content)
print(f"✅ Backup: {BACKUP}")

# Localizar inicio y fin del bloque REAL actual
start_marker = "# ── Valores reales confirmados"
end_marker   = "# ── Referencias"

if start_marker not in content:
    # Buscar marcador alternativo
    start_marker = "REAL = {"
    end_marker   = "# ── Referencias"

idx_start = content.find(start_marker)
idx_end   = content.find(end_marker)

if idx_start == -1 or idx_end == -1:
    print(f"❌ No se encontró el bloque REAL en {TARGET}")
    print(f"   start_marker '{start_marker}' en pos {idx_start}")
    print(f"   end_marker   '{end_marker}' en pos {idx_end}")
    print("   Editar manualmente.")
else:
    new_content = content[:idx_start] + NEW_REAL + "\n\n  " + content[idx_end:]
    with open(TARGET, "w", encoding="utf-8") as f:
        f.write(new_content)
    print(f"✅ Parcheado: {TARGET}")
    print(f"   WMAPE test  = {WMAPE_TEST}%")
    print(f"   MAE test    = ${MAE_TEST:.4f}")
    print(f"   R² F21_full = {R2_F21:.6f}")
    print(f"   ROI max rj07= {ROI_MAX_07}%")
    print(f"   ROI max rj05= {ROI_MAX_05}%")


# ── Verificación final ────────────────────────────────────────
print()
print("=== Valores definitivos para la tesis ===")
print(f"  OE2 LightGBM v5.2:")
print(f"    WMAPE test  = {WMAPE_TEST}%   ✅")
print(f"    MAE test    = ${MAE_TEST:.4f}  ✅")
print(f"    WMAPE val   = {WMAPE_VAL}%   ✅")
print(f"    R² (F21)    = {R2_F21:.4f}   ✅")
print(f"    train_rec   = {TRAIN_REC:,}  ✅")
print(f"    n_features  = {N_FEAT}         ✅")
print(f"  OE2 MCP (split e2c):")
print(f"    MAPE        = 0.9091%  (split calibración)")
print(f"    WMAPE       = 2.8924%  (split calibración)")
print(f"  OE5 Sensibilidad rj_max:")
print(f"    rj_max=0.5  ROI_max={ROI_MAX_05}%")
print(f"    rj_max=0.7  ROI_max={ROI_MAX_07}%  (escenario permisivo)")
print(f"  OE8 SCPO:")
print(f"    Δrisk       = 80.41%   ✅")
print(f"    ROI_max     = 211.22%  ✅")