"""
fix_20_figuras_pareto.py

Genera figuras del frente de Pareto para la tesis HDS-ROI.

Figuras producidas:
  fig1 — Frente de Pareto 2D: ROI_adj vs Riesgo (4 presupuestos)
  fig2 — Frente de Pareto 2D: ROI_adj vs Diversificación
  fig3 — Barras: ROI_adj por estrategia × presupuesto
  fig4 — Barras apiladas: composición portafolio MAX_DIVERSIF
  fig5 — Scatter 3D: los 3 objetivos (S/20,000)
  fig6 — Tabla resumen visual (para insertar en tesis)

Salida: results/figures/fig{1..6}_pareto.png  (300 dpi)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401
from pathlib import Path

RESULTS_DIR = Path("results")
FIG_DIR     = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── Paleta de colores consistente ──────────────
COLORS = {
    "S/ 5,000":  "#1f77b4",
    "S/ 10,000": "#ff7f0e",
    "S/ 20,000": "#2ca02c",
    "S/ 50,000": "#d62728",
}
STRAT_COLORS = {
    "MAX_ROI_ADJ":  "#d62728",
    "MIN_RIESGO":   "#1f77b4",
    "MAX_DIVERSIF": "#2ca02c",
}
SKU_COLORS = {
    "AMD|RYZEN_9_9950X|cpu":       "#d62728",
    "AMD|RYZEN_7_9700X|cpu":       "#ff7f0e",
    "AMD|RYZEN_5_9600X|cpu":       "#ffd700",
    "AMD|RYZEN_9_9900X|cpu":       "#2ca02c",
    "Intel|CORE_I5-12600KF|cpu":   "#1f77b4",
    "AMD|RYZEN_7_9800X3D|cpu":     "#9467bd",
    "AMD|RYZEN_7_5800X3D|cpu":     "#8c564b",
}
SKU_SHORT = {
    "AMD|RYZEN_9_9950X|cpu":       "R9 9950X",
    "AMD|RYZEN_7_9700X|cpu":       "R7 9700X",
    "AMD|RYZEN_5_9600X|cpu":       "R5 9600X",
    "AMD|RYZEN_9_9900X|cpu":       "R9 9900X",
    "Intel|CORE_I5-12600KF|cpu":   "i5-12600KF",
    "AMD|RYZEN_7_9800X3D|cpu":     "R7 9800X3D",
    "AMD|RYZEN_7_5800X3D|cpu":     "R7 5800X3D",
}

# ── Cargar datos ────────────────────────────────
df_pf  = pd.read_parquet(RESULTS_DIR / "nsga3_v3_pareto_completo.parquet")
df_res = pd.read_parquet(RESULTS_DIR / "nsga3_v3_final.parquet")
df_roi = pd.read_parquet(RESULTS_DIR / "roi_con_obsolescencia.parquet")

PRESUPUESTOS = ["S/ 5,000", "S/ 10,000", "S/ 20,000", "S/ 50,000"]
ESTRATEGIAS  = ["MAX_ROI_ADJ", "MIN_RIESGO", "MAX_DIVERSIF"]

plt.rcParams.update({
    "font.family":  "DejaVu Sans",
    "font.size":    10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
    "figure.dpi":   150,
})

# ══════════════════════════════════════════════════════
# FIG 1 — Frente de Pareto 2D: ROI_adj vs Riesgo
# ══════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
axes = axes.flatten()

for ax, pres in zip(axes, PRESUPUESTOS):
    sub = df_pf[df_pf["presupuesto"] == pres].copy()
    sc  = ax.scatter(
        sub["riesgo"], sub["roi_adj_port"],
        c=sub["n_activos"], cmap="viridis",
        s=60, alpha=0.85, edgecolors="white", linewidths=0.4,
        zorder=3,
    )
    # Marcar las 3 soluciones representativas
    res_sub = df_res[df_res["presupuesto"] == pres]
    for _, row in res_sub.iterrows():
        match = sub[
            (np.abs(sub["roi_adj_port"] - row["roi_adj_port_pct"]) < 0.1) &
            (np.abs(sub["riesgo"]       - row["riesgo"])           < 1e-5)
        ]
        if len(match) > 0:
            r = match.iloc[0]
            ax.scatter(r["riesgo"], r["roi_adj_port"],
                       s=160, marker="*",
                       color=STRAT_COLORS[row["estrategia"]],
                       edgecolors="black", linewidths=0.6, zorder=5)
            ax.annotate(
                row["estrategia"].replace("_", "\n"),
                (r["riesgo"], r["roi_adj_port"]),
                textcoords="offset points", xytext=(6, 4),
                fontsize=6.5, color=STRAT_COLORS[row["estrategia"]],
            )
    cb = plt.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("SKUs activos", fontsize=8)
    ax.set_title(f"Presupuesto {pres}", fontweight="bold")
    ax.set_xlabel("Riesgo (varianza ponderada)")
    ax.set_ylabel("ROI ajustado portafolio (%)")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_facecolor("#f8f8f8")

fig.suptitle(
    "Frente de Pareto NSGA-III v3 — ROI Ajustado vs Riesgo\n"
    "Sistema HDS-ROI | Hardware Dropshipping Perú",
    fontsize=12, fontweight="bold", y=1.01,
)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig1_pareto_roi_riesgo.png",
            dpi=300, bbox_inches="tight")
plt.close(fig)
print("  ✅ fig1_pareto_roi_riesgo.png")

# ══════════════════════════════════════════════════════
# FIG 2 — Frente de Pareto 2D: ROI_adj vs Diversificación
# ══════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
axes = axes.flatten()

for ax, pres in zip(axes, PRESUPUESTOS):
    sub = df_pf[df_pf["presupuesto"] == pres].copy()
    sc  = ax.scatter(
        sub["n_activos"], sub["roi_adj_port"],
        c=sub["riesgo"], cmap="RdYlGn_r",
        s=60, alpha=0.85, edgecolors="white", linewidths=0.4,
        zorder=3,
    )
    cb = plt.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("Riesgo", fontsize=8)
    ax.set_title(f"Presupuesto {pres}", fontweight="bold")
    ax.set_xlabel("Número de SKUs activos")
    ax.set_ylabel("ROI ajustado portafolio (%)")
    ax.set_xticks(range(1, 8))
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_facecolor("#f8f8f8")

fig.suptitle(
    "Frente de Pareto NSGA-III v3 — ROI Ajustado vs Diversificación\n"
    "Sistema HDS-ROI | Hardware Dropshipping Perú",
    fontsize=12, fontweight="bold", y=1.01,
)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig2_pareto_roi_diversif.png",
            dpi=300, bbox_inches="tight")
plt.close(fig)
print("  ✅ fig2_pareto_roi_diversif.png")

# ══════════════════════════════════════════════════════
# FIG 3 — Barras agrupadas: ROI_adj por estrategia × presupuesto
# ══════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(11, 5))

x      = np.arange(len(PRESUPUESTOS))
width  = 0.25
offset = [-width, 0, width]

for i, strat in enumerate(ESTRATEGIAS):
    vals = []
    for pres in PRESUPUESTOS:
        row = df_res[(df_res["presupuesto"] == pres) &
                     (df_res["estrategia"]  == strat)]
        vals.append(row["roi_adj_port_pct"].values[0] if len(row) > 0 else 0)
    bars = ax.bar(x + offset[i], vals, width,
                  label=strat, color=STRAT_COLORS[strat],
                  alpha=0.85, edgecolor="white", linewidth=0.5)
    for bar, v in zip(bars, vals):
        if v > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f"{v:.1f}%", ha="center", va="bottom",
                    fontsize=7.5, fontweight="bold")

ax.axhline(0, color="black", linewidth=0.8, linestyle="-")
ax.set_xticks(x)
ax.set_xticklabels(PRESUPUESTOS)
ax.set_xlabel("Presupuesto disponible (PEN)")
ax.set_ylabel("ROI ajustado portafolio (%)")
ax.set_title(
    "ROI Ajustado por Estrategia y Presupuesto — NSGA-III v3\n"
    "Sistema HDS-ROI | Hardware Dropshipping Perú",
    fontweight="bold",
)
ax.legend(title="Estrategia", loc="upper right")
ax.grid(True, axis="y", alpha=0.3, linestyle="--")
ax.set_facecolor("#f8f8f8")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig3_barras_roi_estrategia.png",
            dpi=300, bbox_inches="tight")
plt.close(fig)
print("  ✅ fig3_barras_roi_estrategia.png")

# ══════════════════════════════════════════════════════
# FIG 4 — Barras apiladas: composición portafolio MAX_DIVERSIF
# ══════════════════════════════════════════════════════

# Pesos aproximados por presupuesto (extraídos del output v3)
COMPOSICION = {
    "S/ 5,000": {
        "AMD|RYZEN_9_9950X|cpu":     33.2,
        "AMD|RYZEN_7_9700X|cpu":     26.6,
        "AMD|RYZEN_5_9600X|cpu":     22.7,
        "Intel|CORE_I5-12600KF|cpu": 17.5,
    },
    "S/ 10,000": {
        "AMD|RYZEN_9_9950X|cpu":     17.1,
        "AMD|RYZEN_7_9700X|cpu":     13.7,
        "AMD|RYZEN_5_9600X|cpu":     11.7,
        "AMD|RYZEN_9_9900X|cpu":     24.0,
        "Intel|CORE_I5-12600KF|cpu":  9.0,
        "AMD|RYZEN_7_5800X3D|cpu":   24.5,
    },
    "S/ 20,000": {
        "AMD|RYZEN_9_9950X|cpu":     16.1,
        "AMD|RYZEN_7_9700X|cpu":     38.7,
        "AMD|RYZEN_5_9600X|cpu":      5.5,
        "AMD|RYZEN_9_9900X|cpu":     11.3,
        "Intel|CORE_I5-12600KF|cpu":  4.2,
        "AMD|RYZEN_7_9800X3D|cpu":   12.5,
        "AMD|RYZEN_7_5800X3D|cpu":   11.6,
    },
    "S/ 50,000": {
        "AMD|RYZEN_9_9950X|cpu":      3.3,
        "AMD|RYZEN_7_9700X|cpu":     78.5,
        "AMD|RYZEN_5_9600X|cpu":      2.2,
        "AMD|RYZEN_9_9900X|cpu":      4.6,
        "Intel|CORE_I5-12600KF|cpu":  1.7,
        "AMD|RYZEN_7_9800X3D|cpu":    5.1,
        "AMD|RYZEN_7_5800X3D|cpu":    4.7,
    },
}

fig, ax = plt.subplots(figsize=(11, 5))
x    = np.arange(len(PRESUPUESTOS))
bottom = np.zeros(len(PRESUPUESTOS))
skus_all = list(SKU_SHORT.keys())

for sku in skus_all:
    vals = [COMPOSICION[p].get(sku, 0) for p in PRESUPUESTOS]
    ax.bar(x, vals, bottom=bottom,
           label=SKU_SHORT[sku],
           color=SKU_COLORS[sku],
           alpha=0.88, edgecolor="white", linewidth=0.5)
    for xi, (v, b) in enumerate(zip(vals, bottom)):
        if v >= 5:
            ax.text(xi, b + v/2, f"{v:.0f}%",
                    ha="center", va="center",
                    fontsize=7.5, color="white", fontweight="bold")
    bottom += np.array(vals)

ax.set_xticks(x)
ax.set_xticklabels(PRESUPUESTOS)
ax.set_xlabel("Presupuesto disponible (PEN)")
ax.set_ylabel("Peso en portafolio (%)")
ax.set_ylim(0, 105)
ax.set_title(
    "Composición del Portafolio — Estrategia MAX_DIVERSIF\n"
    "Sistema HDS-ROI | Hardware Dropshipping Perú",
    fontweight="bold",
)
ax.legend(title="SKU", loc="upper right", bbox_to_anchor=(1.18, 1.0),
          fontsize=8)
ax.grid(True, axis="y", alpha=0.3, linestyle="--")
ax.set_facecolor("#f8f8f8")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig4_composicion_diversif.png",
            dpi=300, bbox_inches="tight")
plt.close(fig)
print("  ✅ fig4_composicion_diversif.png")

# ══════════════════════════════════════════════════════
# FIG 5 — Scatter 3D: los 3 objetivos (S/20,000)
# ══════════════════════════════════════════════════════
fig = plt.figure(figsize=(10, 7))
ax  = fig.add_subplot(111, projection="3d")

sub = df_pf[df_pf["presupuesto"] == "S/ 20,000"].copy()
sc  = ax.scatter(
    sub["riesgo"],
    sub["n_activos"],
    sub["roi_adj_port"],
    c=sub["roi_adj_port"], cmap="RdYlGn",
    s=60, alpha=0.85, edgecolors="white", linewidths=0.3,
)

# Marcar las 3 soluciones representativas
res_20 = df_res[df_res["presupuesto"] == "S/ 20,000"]
for _, row in res_20.iterrows():
    match = sub[
        (np.abs(sub["roi_adj_port"] - row["roi_adj_port_pct"]) < 0.1) &
        (np.abs(sub["riesgo"]       - row["riesgo"])           < 1e-5)
    ]
    if len(match) > 0:
        r = match.iloc[0]
        ax.scatter(r["riesgo"], r["n_activos"], r["roi_adj_port"],
                   s=200, marker="*",
                   color=STRAT_COLORS[row["estrategia"]],
                   edgecolors="black", linewidths=0.8, zorder=10)
        ax.text(r["riesgo"], r["n_activos"], r["roi_adj_port"] + 1.5,
                row["estrategia"].replace("_", "\n"),
                fontsize=7, color=STRAT_COLORS[row["estrategia"]],
                fontweight="bold")

cb = plt.colorbar(sc, ax=ax, pad=0.1, shrink=0.6)
cb.set_label("ROI ajustado (%)", fontsize=8)
ax.set_xlabel("Riesgo", labelpad=8)
ax.set_ylabel("SKUs activos", labelpad=8)
ax.set_zlabel("ROI adj. (%)", labelpad=8)
ax.set_title(
    "Frente de Pareto 3D — NSGA-III v3\n"
    "Presupuesto S/ 20,000 | Sistema HDS-ROI",
    fontweight="bold",
)
ax.view_init(elev=25, azim=135)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig5_pareto_3d.png",
            dpi=300, bbox_inches="tight")
plt.close(fig)
print("  ✅ fig5_pareto_3d.png")

# ══════════════════════════════════════════════════════
# FIG 6 — Tabla resumen visual
# ══════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(14, 5))
ax.axis("off")

cols = ["Presupuesto", "Estrategia", "ROI_adj\nport. (%)",
        "Riesgo", "SKUs\nactivos", "Inversión\n(PEN)",
        "Ganancia\nbruta (PEN)", "Ganancia\nneta (PEN)"]

rows = []
for _, r in df_res.iterrows():
    rows.append([
        r["presupuesto"],
        r["estrategia"],
        f"{r['roi_adj_port_pct']:.2f}%",
        f"{r['riesgo']:.6f}",
        str(int(r["n_skus_activos"])),
        f"S/ {r['inversion_pen']:,.0f}",
        f"S/ {r['ganancia_bruta_pen']:,.0f}",
        f"S/ {r['ganancia_neta_pen']:,.0f}",
    ])

tbl = ax.table(
    cellText=rows,
    colLabels=cols,
    cellLoc="center",
    loc="center",
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(8.5)
tbl.scale(1, 1.6)

# Colorear encabezados
for j in range(len(cols)):
    tbl[0, j].set_facecolor("#2c3e50")
    tbl[0, j].set_text_props(color="white", fontweight="bold")

# Colorear filas por estrategia
strat_bg = {
    "MAX_ROI_ADJ":  "#fde8e8",
    "MIN_RIESGO":   "#e8f0fe",
    "MAX_DIVERSIF": "#e8fde8",
}
for i, row in enumerate(rows):
    bg = strat_bg.get(row[1], "white")
    for j in range(len(cols)):
        tbl[i+1, j].set_facecolor(bg)

ax.set_title(
    "Tabla Resumen — NSGA-III v3 | Sistema HDS-ROI\n"
    "Kotska Rony Pariona Martinez | UNI 20247327D",
    fontsize=11, fontweight="bold", pad=12,
)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig6_tabla_resumen.png",
            dpi=300, bbox_inches="tight")
plt.close(fig)
print("  ✅ fig6_tabla_resumen.png")

# ══════════════════════════════════════════════════════
print()
print(f"  Figuras guardadas en: {FIG_DIR.resolve()}")
print("=" * 68)