"""
fix_18_nsga3_v2_final.py

NSGA-III v2 FINAL — integra ROI + Obsolescencia BERT + Riesgo
Lee: results/roi_con_obsolescencia.parquet

Objetivos (3):
  f1: -ROI_ajustado_portafolio   (ROI × (1 - p_obsolescencia))
  f2:  riesgo_portafolio         (varianza ponderada diff_roi)
  f3: -diversificacion           (fracción SKUs activos)

Restricción:
  sum(x_i × costo_landed_i) <= B

Presupuestos: S/ 5,000 / 10,000 / 20,000 / 50,000
Estrategias reportadas: MAX_ROI_ADJ | MIN_RIESGO | MAX_DIVERSIF
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.operators.repair.rounding import RoundingRepair

RESULTS_DIR = Path("results")

# ════════════════════════════════════════════
print("=" * 68)
print("NSGA-III v2 FINAL — ROI Ajustado por Obsolescencia")
print("=" * 68)

# ── Cargar datos integrados ──────────────────
df = pd.read_parquet(RESULTS_DIR / "roi_con_obsolescencia.parquet")
df = df.sort_values("roi_ajustado_pct", ascending=False).reset_index(drop=True)

# Verificar columnas necesarias
needed = ["sku_key","roi_pred_pct","roi_ajustado_pct",
          "costo_landed_pen","diff_roi_abs","p_obsolescencia","label_pred"]
for col in needed:
    if col not in df.columns:
        raise ValueError(f"Columna faltante: {col}")

n_sku  = len(df)
skus   = df["sku_key"].values
roi_b  = df["roi_pred_pct"].values / 100.0        # ROI base
roi_a  = df["roi_ajustado_pct"].values / 100.0    # ROI ajustado
costo  = df["costo_landed_pen"].values
diff   = df["diff_roi_abs"].values / 100.0        # proxy sigma
p_obs  = df["p_obsolescencia"].values
labels = df["label_pred"].values

print(f"\n  {'SKU':<35} {'ROI_base%':>10} {'P_obs':>7} {'ROI_adj%':>10} {'Label'}")
print("  " + "-"*75)
for i in range(n_sku):
    print(f"  {skus[i]:<35} {roi_b[i]*100:>10.2f}% "
          f"{p_obs[i]:>7.4f} {roi_a[i]*100:>10.2f}%  {labels[i]}")

# ════════════════════════════════════════════
class DropshippingObs(Problem):
    """
    Variables: x_i ∈ [0, floor(B/costo_i)], entero
    f1 = -ROI_ajustado_portafolio  (ponderado por inversión)
    f2 =  riesgo_portafolio        (varianza ponderada diff_roi)
    f3 = -diversificacion          (fracción SKUs activos)
    G1 =  sum(x_i*costo_i) - B <= 0
    """
    def __init__(self, B):
        self.B = B
        x_max = np.maximum(np.floor(B / costo).astype(int), 0)
        super().__init__(
            n_var=n_sku, n_obj=3, n_ieq_constr=1,
            xl=np.zeros(n_sku, dtype=int),
            xu=x_max, vtype=int,
        )

    def _evaluate(self, X, out, *args, **kwargs):
        X   = np.round(X).astype(int)
        inv = X * costo
        tot = inv.sum(axis=1)
        saf = np.where(tot > 0, tot, 1.0)
        w   = inv / saf[:, None]

        F1 = -(w * roi_a).sum(axis=1)                      # -ROI_adj
        F2 = (w * diff ** 2).sum(axis=1)                   # riesgo
        F3 = -(X > 0).sum(axis=1).astype(float) / n_sku   # -diversif

        out["F"] = np.column_stack([F1, F2, F3])
        out["G"] = (tot - self.B)[:, None]

# ════════════════════════════════════════════
PRESUPUESTOS = {
    "S/ 5,000":  5_000,
    "S/ 10,000": 10_000,
    "S/ 20,000": 20_000,
    "S/ 50,000": 50_000,
}

ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=12)
todos_resultados = []

for label_B, B in PRESUPUESTOS.items():
    print(f"\n{'='*68}")
    print(f"  Presupuesto: {label_B}  (S/ {B:,})")
    print(f"{'='*68}")

    problem   = DropshippingObs(B)
    algorithm = NSGA3(
        pop_size=300,
        ref_dirs=ref_dirs,
        sampling=IntegerRandomSampling(),
        crossover=SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair()),
        mutation=PM(prob=1.0/n_sku, eta=20, vtype=float, repair=RoundingRepair()),
        eliminate_duplicates=True,
    )

    res = minimize(problem, algorithm,
                   termination=("n_gen", 400), seed=42, verbose=False)

    if res.X is None:
        print("  ⚠️  Sin solución")
        continue

    X_opt = np.round(res.X).astype(int)
    F_opt = res.F
    inv_t = (X_opt * costo).sum(axis=1)
    fact  = inv_t <= B * 1.001
    X_opt, F_opt, inv_t = X_opt[fact], F_opt[fact], inv_t[fact]

    if len(X_opt) == 0:
        print("  ⚠️  Sin soluciones factibles")
        continue

    roi_arr  = -F_opt[:, 0]   # ROI ajustado portafolio
    risk_arr =  F_opt[:, 1]
    div_arr  = -F_opt[:, 2]
    activos  = (X_opt > 0).sum(axis=1)

    print(f"  Pareto solutions : {len(X_opt)}")
    print(f"  ROI_adj rango    : {roi_arr.min()*100:.2f}% – {roi_arr.max()*100:.2f}%")
    print(f"  Diversif rango   : {activos.min()} – {activos.max()} SKUs")
    print(f"  Riesgo rango     : {risk_arr.min():.6f} – {risk_arr.max():.6f}")

    # ── 3 soluciones representativas ────────
    idx_A = np.argmax(roi_arr)                    # MAX ROI ajustado
    idx_B = np.argmin(risk_arr)                   # MIN riesgo
    idx_C = np.argmax(div_arr)                    # MAX diversificación

    for tag, idx in [("MAX_ROI_ADJ",  idx_A),
                     ("MIN_RIESGO",   idx_B),
                     ("MAX_DIVERSIF", idx_C)]:

        x      = X_opt[idx]
        inv    = inv_t[idx]
        r_port = roi_arr[idx]
        rk     = risk_arr[idx]
        act    = activos[idx]

        # Ganancia con ROI base (dinero real, no ajustado)
        gan_base = sum(x[i]*costo[i]*roi_b[i] for i in range(n_sku))
        gan_adj  = sum(x[i]*costo[i]*roi_a[i] for i in range(n_sku))

        print(f"\n  ┌─ [{tag}] ─────────────────────────────────")
        print(f"  │  ROI_ajustado portafolio : {r_port*100:>7.2f}%")
        print(f"  │  Riesgo (var ponderada)  : {rk:>10.6f}")
        print(f"  │  SKUs activos            : {act}")
        print(f"  │  Inversión               : S/ {inv:>10,.2f}")
        print(f"  │  Ganancia bruta (base)   : S/ {gan_base:>10,.2f}")
        print(f"  │  Ganancia ajustada       : S/ {gan_adj:>10,.2f}")
        print(f"  └───────────────────────────────────────────")
        print(f"  {'SKU':<35} {'x':>3} {'inv_PEN':>10} "
              f"{'ROI_b%':>7} {'P_obs':>7} {'ROI_adj%':>9} {'Label'}")
        print("  " + "-"*85)

        for i in range(n_sku):
            if x[i] > 0:
                inv_i = x[i] * costo[i]
                print(f"  {skus[i]:<35} {x[i]:>3} "
                      f"S/{inv_i:>8,.0f} "
                      f"{roi_b[i]*100:>7.2f}% "
                      f"{p_obs[i]:>7.4f} "
                      f"{roi_a[i]*100:>9.2f}%  {labels[i]}")

        todos_resultados.append({
            "presupuesto":          label_B,
            "estrategia":           tag,
            "roi_ajustado_port_pct": round(r_port*100, 2),
            "riesgo":               round(rk, 6),
            "n_skus_activos":       int(act),
            "inversion_pen":        round(inv, 2),
            "ganancia_base_pen":    round(gan_base, 2),
            "ganancia_adj_pen":     round(gan_adj, 2),
            "n_pareto":             len(X_opt),
        })

# ════════════════════════════════════════════
print(f"\n{'='*68}")
print("TABLA RESUMEN FINAL")
print(f"{'='*68}")
df_res = pd.DataFrame(todos_resultados)
cols_show = ["presupuesto","estrategia","roi_ajustado_port_pct",
             "n_skus_activos","inversion_pen","ganancia_base_pen","n_pareto"]
print(df_res[cols_show].to_string(index=False))

df_res.to_csv(RESULTS_DIR  / "nsga3_v2_final.csv",     index=False)
df_res.to_parquet(RESULTS_DIR / "nsga3_v2_final.parquet", index=False)

print()
print("  ✅ results/nsga3_v2_final.csv")
print("  ✅ results/nsga3_v2_final.parquet")
print("=" * 68)