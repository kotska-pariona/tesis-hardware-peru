"""
fix_21_reporte_final.py

Genera el reporte final consolidado de la tesis HDS-ROI:
  - Markdown completo con todas las tablas y referencias a figuras
  - JSON de metadatos para el repositorio
  - Checklist de archivos generados

Salida:
  results/REPORTE_FINAL_HDS_ROI.md
  results/metadata_tesis.json
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from datetime import datetime

RESULTS_DIR = Path("results")
FIG_DIR     = RESULTS_DIR / "figures"

# ── Cargar todos los resultados ─────────────────
df_roi  = pd.read_parquet(RESULTS_DIR / "roi_con_obsolescencia.parquet")
df_nsga = pd.read_parquet(RESULTS_DIR / "nsga3_v3_final.parquet")
df_obs  = pd.read_parquet(RESULTS_DIR / "obsolescencia_skus_tesis.parquet")
df_pf   = pd.read_parquet(RESULTS_DIR / "nsga3_v3_pareto_completo.parquet")

now = datetime.now().strftime("%Y-%m-%d %H:%M")

# ════════════════════════════════════════════════
# REPORTE MARKDOWN
# ════════════════════════════════════════════════
lines = []
def w(s=""): lines.append(s)

w("# Reporte Final — Sistema HDS-ROI")
w("## Hardware Dropshipping ROI Optimization — Perú")
w()
w(f"**Autor:** Kotska Rony Pariona Martinez  ")
w(f"**Código:** UNI 20247327D  ")
w(f"**Repositorio:** https://github.com/kotska-pariona/tesis-hardware-peru  ")
w(f"**Generado:** {now}  ")
w()
w("---")
w()

# ── 1. Resumen ejecutivo ────────────────────────
w("## 1. Resumen Ejecutivo")
w()
w("El sistema HDS-ROI integra cuatro componentes para optimizar")
w("decisiones de importación de hardware tecnológico en Perú:")
w()
w("| Componente | Tecnología | Resultado |")
w("|---|---|---|")
w("| Predicción de precios | LightGBM 16 modelos (v32) | WMAPE CPU 4.9% |")
w("| Riesgo de obsolescencia | BERT multilingüe (lexical fallback) | 7 SKUs clasificados |")
w("| Estimación de ROI | Precio compra AliExpress + predicción venta | Error medio 4.1 pp |")
w("| Optimización portafolio | NSGA-III 3 objetivos | 8–56 soluciones Pareto |")
w()

# ── 2. Universo de SKUs ─────────────────────────
w("## 2. Universo de Decisión — 7 SKUs CPU")
w()
w("| SKU | ROI base | P_obs | ROI ajustado | Label | Costo landed |")
w("|---|---:|---:|---:|---|---:|")
for _, r in df_roi.sort_values("roi_ajustado_pct", ascending=False).iterrows():
    sku_short = r["sku_key"].split("|")[1].replace("_", " ")
    w(f"| {sku_short} | {r['roi_pred_pct']:.2f}% | {r['p_obsolescencia']:.4f} "
      f"| {r['roi_ajustado_pct']:.2f}% | {r['label_pred']} "
      f"| S/ {r['costo_landed_pen']:,.2f} |")
w()
w("> **Nota:** P_obs = p_en_riesgo × 0.5 + p_obsoleto (clasificador lexical,")
w("> mismo pipeline que corpus prod). BERT no disponible por conflicto TensorFlow.")
w()

# ── 3. Formulación NSGA-III ─────────────────────
w("## 3. Formulación del Problema de Optimización")
w()
w("**Variables:** $x_i \\in \\mathbb{Z}_{\\geq 0}$ unidades del SKU $i$, $i=1,\\ldots,7$")
w()
w("**Objetivos (minimización):**")
w()
w("$$f_1(\\mathbf{x}) = -\\sum_i w_i \\cdot ROI_i^{adj}$$")
w("$$f_2(\\mathbf{x}) = \\sum_i w_i \\cdot \\sigma_i^2$$")
w("$$f_3(\\mathbf{x}) = -\\frac{|\\{i : x_i > 0\\}|}{n}$$")
w()
w("donde $w_i = x_i c_i / \\sum_j x_j c_j$ y $ROI_i^{adj} = ROI_i^{base} \\cdot (1 - p_i^{obs})$")
w()
w("**Restricciones:**")
w()
w("- $\\sum_i x_i c_i \\leq B$ (presupuesto)")
w("- $\\sum_i x_i c_i \\geq c_{min}$ (al menos 1 SKU activo)")
w()
w("**Parámetros NSGA-III:**")
w()
w("| Parámetro | Valor |")
w("|---|---|")
w("| Población | 300 |")
w("| Generaciones | 400 |")
w("| Ref. directions | Das-Dennis, 3 obj., 12 particiones (91 dirs.) |")
w("| Cruce | SBX η=15, p=0.9 |")
w("| Mutación | PM η=20, p=1/7 |")
w("| Semilla | 42 |")
w()

# ── 4. Resultados NSGA-III ──────────────────────
w("## 4. Resultados NSGA-III v3")
w()
w("### 4.1 Frente de Pareto")
w()
w("| Presupuesto | Soluciones Pareto | ROI_adj mín | ROI_adj máx | SKUs mín | SKUs máx |")
w("|---|---:|---:|---:|---:|---:|")
for pres in ["S/ 5,000", "S/ 10,000", "S/ 20,000", "S/ 50,000"]:
    sub = df_pf[df_pf["presupuesto"] == pres]
    w(f"| {pres} | {len(sub)} | {sub['roi_adj_port'].min():.2f}% "
      f"| {sub['roi_adj_port'].max():.2f}% "
      f"| {sub['n_activos'].min()} | {sub['n_activos'].max()} |")
w()

w("### 4.2 Soluciones representativas")
w()
w("| Presupuesto | Estrategia | ROI_adj port. | Riesgo | SKUs | Inversión | G. bruta | G. neta |")
w("|---|---|---:|---:|---:|---:|---:|---:|")
for _, r in df_nsga.iterrows():
    w(f"| {r['presupuesto']} | {r['estrategia']} "
      f"| **{r['roi_adj_port_pct']:.2f}%** "
      f"| {r['riesgo']:.6f} "
      f"| {int(r['n_skus_activos'])} "
      f"| S/ {r['inversion_pen']:,.0f} "
      f"| S/ {r['ganancia_bruta_pen']:,.0f} "
      f"| S/ {r['ganancia_neta_pen']:,.0f} |")
w()

# ── 5. Hallazgos ────────────────────────────────
w("## 5. Hallazgos Principales")
w()
w("### H1 — Trade-off ROI vs Diversificación")
w("Maximizar ROI concentra en 1 SKU (Ryzen 9 9950X, 94.14%).")
w("Maximizar diversificación distribuye entre 4–7 SKUs reduciendo")
w("ROI a 34–57% pero disminuyendo riesgo de concentración.")
w()
w("### H2 — Efecto de la obsolescencia en la selección")
w("El i5-12600KF (EN_RIESGO, P_obs=0.50) aparece **solo** en")
w("MAX_DIVERSIF con peso mínimo (~1.7–17.5%). Nunca en MAX_ROI_ADJ")
w("ni MIN_RIESGO. El clasificador de obsolescencia penaliza")
w("efectivamente los SKUs en riesgo sin eliminarlos del universo.")
w()
w("### H3 — Ryzen 7 5800X3D: ROI negativo ajustado")
w("ROI base −12.36% → ROI ajustado −6.18% (AM4, Zen 3, EN_RIESGO).")
w("El sistema lo incluye solo en MAX_DIVERSIF con presupuesto")
w("≥ S/10,000 como diversificador de último recurso.")
w()
w("### H4 — Escalabilidad del frente de Pareto")
w("Soluciones Pareto: 13 → 22 → 31 → 56 con presupuesto creciente.")
w("Mayor presupuesto amplía el espacio de decisión factible.")
w()
w("### H5 — Ganancia neta vs bruta")
w("Descontando 15% costos operativos, la ganancia neta representa")
w("~85% de la bruta. Para S/50,000 MAX_DIVERSIF:")
w("G.bruta S/18,887 → G.neta S/16,054 (retorno total S/65,260).")
w()

# ── 6. Limitaciones ─────────────────────────────
w("## 6. Limitaciones y Trabajo Futuro")
w()
w("| # | Limitación | Impacto | Trabajo futuro |")
w("|---|---|---|---|")
w("| L1 | BERT no disponible (conflicto TF) | Scores lexicales, no neurales | Aislar env TF/PyTorch |")
w("| L2 | Solo 7 SKUs CPU | Universo limitado | Ampliar a GPU, RAM, SSD |")
w("| L3 | n_compra máx. 19 por SKU | ROI base con alta varianza | Más observaciones de compra |")
w("| L4 | Costos operativos fijos 15% | No refleja economías de escala | Modelo de costos variable |")
w("| L5 | Fuga potencial en LightGBM | Métricas optimistas | Auditoría pipeline + eval prospectiva |")
w("| L6 | Matching por texto parcial | Confusión de productos | Matching por SKU exacto |")
w()

# ── 7. Figuras ──────────────────────────────────
w("## 7. Figuras")
w()
figs = [
    ("fig1_pareto_roi_riesgo.png",    "Frente de Pareto 2D — ROI ajustado vs Riesgo (4 presupuestos)"),
    ("fig2_pareto_roi_diversif.png",  "Frente de Pareto 2D — ROI ajustado vs Diversificación"),
    ("fig3_barras_roi_estrategia.png","ROI ajustado por estrategia y presupuesto"),
    ("fig4_composicion_diversif.png", "Composición del portafolio — Estrategia MAX_DIVERSIF"),
    ("fig5_pareto_3d.png",            "Frente de Pareto 3D — 3 objetivos (S/20,000)"),
    ("fig6_tabla_resumen.png",        "Tabla resumen de resultados NSGA-III v3"),
]
for fname, caption in figs:
    w(f"![{caption}](figures/{fname})")
    w(f"*Figura: {caption}*")
    w()

# ── 8. Archivos generados ───────────────────────
w("## 8. Archivos Generados")
w()
archivos = [
    ("data/raw/MASTER_hardware_peru_FULL.csv",          "Dataset principal scrapeado"),
    ("data/features_v2/train_fe.parquet",               "Features entrenamiento (1,529,020 filas)"),
    ("data/features_v2/val_fe.parquet",                 "Features validación (3,675,336 filas)"),
    ("data/features_v2/test_fe.parquet",                "Features test (2,257,647 filas)"),
    ("results/roi_por_sku_TESIS_FINAL.parquet",         "ROI observado — 7 SKUs CPU"),
    ("results/obsolescencia_skus_tesis.parquet",        "Scores obsolescencia — 7 SKUs"),
    ("results/roi_con_obsolescencia.parquet",           "ROI ajustado por obsolescencia"),
    ("results/nsga3_v3_final.parquet",                  "Soluciones representativas NSGA-III v3"),
    ("results/nsga3_v3_pareto_completo.parquet",        "Frente de Pareto completo"),
    ("results/figures/fig1_pareto_roi_riesgo.png",      "Figura 1 — Pareto ROI vs Riesgo"),
    ("results/figures/fig2_pareto_roi_diversif.png",    "Figura 2 — Pareto ROI vs Diversif."),
    ("results/figures/fig3_barras_roi_estrategia.png",  "Figura 3 — Barras ROI estrategia"),
    ("results/figures/fig4_composicion_diversif.png",   "Figura 4 — Composición portafolio"),
    ("results/figures/fig5_pareto_3d.png",              "Figura 5 — Pareto 3D"),
    ("results/figures/fig6_tabla_resumen.png",          "Figura 6 — Tabla resumen"),
]
w("| Archivo | Descripción |")
w("|---|---|")
for path, desc in archivos:
    exists = "✅" if Path(path).exists() else "⚠️ "
    w(f"| `{path}` | {exists} {desc} |")
w()

# Guardar markdown
md_path = RESULTS_DIR / "REPORTE_FINAL_HDS_ROI.md"
md_path.write_text("\n".join(lines), encoding="utf-8")
print(f"  ✅ {md_path}")

# ════════════════════════════════════════════════
# METADATA JSON
# ════════════════════════════════════════════════
meta = {
    "titulo":    "Sistema HDS-ROI: Optimización de Portafolio de Hardware Dropshipping en Perú",
    "autor":     "Kotska Rony Pariona Martinez",
    "codigo":    "20247327D",
    "universidad": "Universidad Nacional de Ingeniería (UNI)",
    "repositorio": "https://github.com/kotska-pariona/tesis-hardware-peru",
    "huggingface": "kotska-pariona/tesis-bert-obsolescence",
    "generado":  now,
    "componentes": {
        "prediccion_precios": {
            "modelo": "LightGBM v32",
            "n_modelos": 16,
            "wmape_cpu": "4.9%",
            "train_rows": 1529020,
            "val_rows":   3675336,
            "test_rows":  2257647,
        },
        "obsolescencia": {
            "modelo": "Clasificador lexical (BERT fallback)",
            "n_skus_clasificados": 7,
            "labels": ["VIGENTE", "EN_RIESGO", "OBSOLETO"],
            "formula_p_obs": "p_en_riesgo * 0.5 + p_obsoleto",
        },
        "roi": {
            "n_skus": 7,
            "error_medio_pp": 4.1,
            "tipo_cambio": 3.75,
            "arancel_costos_pct": 12,
        },
        "nsga3": {
            "version": "v3",
            "n_objetivos": 3,
            "poblacion": 300,
            "generaciones": 400,
            "semilla": 42,
            "presupuestos_pen": [5000, 10000, 20000, 50000],
            "estrategias": ["MAX_ROI_ADJ", "MIN_RIESGO", "MAX_DIVERSIF"],
            "pareto_solutions": {
                "S/ 5,000":  13,
                "S/ 10,000": 22,
                "S/ 20,000": 31,
                "S/ 50,000": 56,
            },
        },
    },
    "resultados_clave": {
        "roi_max_adj_pct":        94.14,
        "roi_min_riesgo_pct":     44.24,
        "roi_max_diversif_50k":   38.52,
        "ganancia_neta_50k_max":  16053.74,
        "skus_vigentes":          5,
        "skus_en_riesgo":         2,
    },
    "limitaciones": [
        "BERT no disponible por conflicto TensorFlow/transformers",
        "Solo 7 SKUs CPU en universo de decisión",
        "n_compra máximo 19 observaciones por SKU",
        "Posible fuga en pipeline LightGBM (auditoría pendiente)",
        "Costos operativos fijos al 15%",
    ],
    "archivos_principales": [a[0] for a in archivos],
}

meta_path = RESULTS_DIR / "metadata_tesis.json"
meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                     encoding="utf-8")
print(f"  ✅ {meta_path}")

# ════════════════════════════════════════════════
# CHECKLIST FINAL
# ════════════════════════════════════════════════
print()
print("=" * 68)
print("  CHECKLIST FINAL — Sistema HDS-ROI")
print("=" * 68)
checks = [
    ("data/raw/MASTER_hardware_peru_FULL.csv",         "Dataset principal"),
    ("data/features_v2/train_fe.parquet",              "Features train"),
    ("data/features_v2/test_fe.parquet",               "Features test"),
    ("results/roi_por_sku_TESIS_FINAL.parquet",        "ROI 7 SKUs"),
    ("results/obsolescencia_skus_tesis.parquet",       "Obsolescencia 7 SKUs"),
    ("results/roi_con_obsolescencia.parquet",          "ROI ajustado"),
    ("results/nsga3_v3_final.parquet",                 "NSGA-III v3 final"),
    ("results/nsga3_v3_pareto_completo.parquet",       "Pareto completo"),
    ("results/figures/fig1_pareto_roi_riesgo.png",     "Figura 1"),
    ("results/figures/fig2_pareto_roi_diversif.png",   "Figura 2"),
    ("results/figures/fig3_barras_roi_estrategia.png", "Figura 3"),
    ("results/figures/fig4_composicion_diversif.png",  "Figura 4"),
    ("results/figures/fig5_pareto_3d.png",             "Figura 5"),
    ("results/figures/fig6_tabla_resumen.png",         "Figura 6"),
    ("results/REPORTE_FINAL_HDS_ROI.md",               "Reporte final MD"),
    ("results/metadata_tesis.json",                    "Metadata JSON"),
]
ok = 0
for path, desc in checks:
    exists = Path(path).exists()
    icon   = "✅" if exists else "❌"
    print(f"  {icon}  {desc:<35} {path}")
    if exists: ok += 1

print()
print(f"  {ok}/{len(checks)} archivos presentes")
print("=" * 68)