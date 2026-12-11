"""
fix_19_nsga3_v3_corregido.py

NSGA-III v3 — correcciones sobre v2:
  1. MIN_RIESGO: forzar al menos 1 SKU activo (evitar portafolio vacío)
  2. Restricción adicional: inversión mínima = costo del SKU más barato
  3. Exportar frente de Pareto completo por presupuesto (para figuras)
  4. Calcular ganancia neta estimada (descuenta costos operativos ~15%)
  5. Figura ASCII del frente de Pareto ROI_adj vs Riesgo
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
COSTO_OP    = 0.15   # 15% costos operativos (envío, plataforma, almacén)

# ════════════════════════════════════════════
print("=" * 68)
print("NSGA-III v3 — Corregido (sin portafolio vacío)")
print("=" * 68)

df = pd.read_parquet(RESULTS_DIR / "roi_con_obsolescencia.parquet")
df = df.sort_values("roi_ajustado_pct", ascending=False).reset_index(drop=True)

n_sku  = len(df)
skus   = df["sku_key"].values
roi_b  = df["roi_pred_pct"].values   / 100.0
roi_a  = df["roi_ajustado_pct"].values / 100.0
costo  = df["costo_landed_pen"].values
diff   = df["diff_roi_abs"].values   / 100.0
p_obs  = df["p_obsolescencia"].values
labels = df["label_pred"].values

COSTO_MIN = costo.min()   # SKU más barato = i5-12600KF S/843.74

print(f"\n  Universo: {n_sku} SKUs | Costo mínimo: S/{COSTO_MIN:.2f}")
print(f"  Costo operativo aplicado: {COSTO_OP*100:.0f}%\n")

# ════════════════════════════════════════════
class DropshippingV3(Problem):
    """
    Igual que v2 pero con 2 restricciones:
      G1: sum(x_i*c_i) - B       <= 0   (no exceder presupuesto)
      G2: COSTO_MIN - sum(x_i*c_i) <= 0  (invertir al menos 1 SKU)
    """
    def __init__(self, B):
        self.B = B
        x_max = np.maximum(np.floor(B / costo).astype(int), 0)
        super().__init__(
            n_var=n_sku, n_obj=3, n_ieq_constr=2,
            xl=np.zeros(n_sku, dtype=int),
            xu=x_max, vtype=int,
        )

    def _evaluate(self, X, out, *args, **kwargs):
        X   = np.round(X).astype(int)
        inv = X * costo
        tot = inv.sum(axis=1)
        saf = np.where(tot > 0, tot, 1.0)
        w   = inv / saf[:, None]

        F1 = -(w * roi_a).sum(axis=1)
        F2 = (w * diff ** 2).sum(axis=1)
        F3 = -(X > 0).sum(axis=1).astype(float) / n_sku

        G1 = tot - self.B          # <= 0
        G2 = COSTO_MIN - tot       # <= 0  (al menos 1 SKU)

        out["F"] = np.column_stack([F1, F2, F3])
        out["G"] = np.column_stack([G1, G2])

# ════════════════════════════════════════════
PRESUPUESTOS = {
    "S/ 5,000":  5_000,
    "S/ 10,000": 10_000,
    "S/ 20,000": 20_000,
    "S/ 50,000": 50_000,
}

ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=12)
todos    = []
pareto_frames = []

for label_B, B in PRESUPUESTOS.items():
    print(f"\n{'='*68}")
    print(f"  Presupuesto: {label_B}  (S/ {B:,})")
    print(f"{'='*68}")

    problem   = DropshippingV3(B)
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

    # Filtrar: dentro del presupuesto Y al menos 1 SKU
    fact = (inv_t <= B * 1.001) & (inv_t >= COSTO_MIN * 0.999)
    X_opt, F_opt, inv_t = X_opt[fact], F_opt[fact], inv_t[fact]

    if len(X_opt) == 0:
        print("  ⚠️  Sin soluciones factibles")
        continue

    roi_arr  = -F_opt[:, 0]
    risk_arr =  F_opt[:, 1]
    div_arr  = -F_opt[:, 2]
    activos  = (X_opt > 0).sum(axis=1)

    print(f"  Pareto solutions : {len(X_opt)}")
    print(f"  ROI_adj rango    : {roi_arr.min()*100:.2f}% – {roi_arr.max()*100:.2f}%")
    print(f"  Diversif rango   : {activos.min()} – {activos.max()} SKUs")
    print(f"  Riesgo rango     : {risk_arr.min():.6f} – {risk_arr.max():.6f}")

    # Guardar frente completo
    for k in range(len(X_opt)):
        gan_b = sum(X_opt[k,i]*costo[i]*roi_b[i] for i in range(n_sku))
        pareto_frames.append({
            "presupuesto": label_B,
            "sol_id": k,
            "roi_adj_port": round(roi_arr[k]*100, 4),
            "riesgo": round(risk_arr[k], 8),
            "diversif": round(div_arr[k], 4),
            "n_activos": int(activos[k]),
            "inversion": round(inv_t[k], 2),
            "ganancia_bruta": round(gan_b, 2),
        })

    # ── Figura ASCII del frente ──────────────
    print(f"\n  Frente de Pareto — ROI_adj vs Riesgo (S/{B:,})")
    print(f"  {'ROI_adj%':>9} {'Riesgo':>10} {'SKUs':>5}  composición")
    print("  " + "-"*60)
    # Ordenar por ROI descendente, mostrar top 10
    order = np.argsort(-roi_arr)[:min(10, len(roi_arr))]
    for idx in order:
        comp = "+".join(
            f"{activos[idx]}SKU" if activos[idx] <= 1
            else f"{activos[idx]}SKUs"
            for _ in [1]
        )
        skus_activos = [skus[i].split("|")[1] for i in range(n_sku)
                        if X_opt[idx,i] > 0]
        comp = ", ".join(skus_activos)[:45]
        print(f"  {roi_arr[idx]*100:>9.2f}% {risk_arr[idx]:>10.6f} "
              f"{activos[idx]:>5}  {comp}")

    # ── 3 soluciones representativas ────────
    idx_A = np.argmax(roi_arr)

    # MIN_RIESGO: mínimo riesgo con al menos 1 SKU activo (garantizado por G2)
    idx_B_sol = np.argmin(risk_arr)

    idx_C = np.argmax(div_arr)

    for tag, idx in [("MAX_ROI_ADJ",  idx_A),
                     ("MIN_RIESGO",   idx_B_sol),
                     ("MAX_DIVERSIF", idx_C)]:

        x      = X_opt[idx]
        inv    = inv_t[idx]
        r_port = roi_arr[idx]
        rk     = risk_arr[idx]
        act    = activos[idx]

        gan_b  = sum(x[i]*costo[i]*roi_b[i] for i in range(n_sku))
        gan_a  = sum(x[i]*costo[i]*roi_a[i] for i in range(n_sku))
        gan_n  = gan_b * (1 - COSTO_OP)   # neta tras costos operativos
        ret_n  = inv + gan_n               # retorno total neto

        print(f"\n  ┌─ [{tag}] ─────────────────────────────────────")
        print(f"  │  ROI_ajustado portafolio : {r_port*100:>7.2f}%")
        print(f"  │  Riesgo (var ponderada)  : {rk:>12.6f}")
        print(f"  │  SKUs activos            : {act}")
        print(f"  │  Inversión               : S/ {inv:>10,.2f}")
        print(f"  │  Ganancia bruta          : S/ {gan_b:>10,.2f}")
        print(f"  │  Ganancia neta (−15% op) : S/ {gan_n:>10,.2f}")
        print(f"  │  Retorno total neto      : S/ {ret_n:>10,.2f}")
        print(f"  └───────────────────────────────────────────────")
        print(f"  {'SKU':<32} {'x':>3} {'inv':>9} "
              f"{'ROI_b%':>7} {'P_obs':>7} {'ROI_a%':>8} {'Label'}")
        print("  " + "-"*82)

        for i in range(n_sku):
            if x[i] > 0:
                inv_i = x[i] * costo[i]
                peso  = inv_i / inv * 100 if inv > 0 else 0
                print(f"  {skus[i]:<32} {x[i]:>3} "
                      f"S/{inv_i:>7,.0f} "
                      f"{roi_b[i]*100:>7.2f}% "
                      f"{p_obs[i]:>7.4f} "
                      f"{roi_a[i]*100:>8.2f}%  {labels[i]}"
                      f"  ({peso:.1f}%)")

        todos.append({
            "presupuesto":           label_B,
            "estrategia":            tag,
            "roi_adj_port_pct":      round(r_port*100, 2),
            "riesgo":                round(rk, 6),
            "n_skus_activos":        int(act),
            "inversion_pen":         round(inv, 2),
            "ganancia_bruta_pen":    round(gan_b, 2),
            "ganancia_neta_pen":     round(gan_n, 2),
            "retorno_total_neto":    round(ret_n, 2),
            "n_pareto":              len(X_opt),
        })

# ════════════════════════════════════════════
print(f"\n{'='*68}")
print("TABLA RESUMEN FINAL")
print(f"{'='*68}")
df_res = pd.DataFrame(todos)
print(df_res[[
    "presupuesto","estrategia","roi_adj_port_pct",
    "n_skus_activos","inversion_pen",
    "ganancia_bruta_pen","ganancia_neta_pen","n_pareto"
]].to_string(index=False))

# Guardar
df_res.to_csv(RESULTS_DIR  / "nsga3_v3_final.csv",     index=False)
df_res.to_parquet(RESULTS_DIR / "nsga3_v3_final.parquet", index=False)

df_pf = pd.DataFrame(pareto_frames)
df_pf.to_csv(RESULTS_DIR  / "nsga3_v3_pareto_completo.csv",     index=False)
df_pf.to_parquet(RESULTS_DIR / "nsga3_v3_pareto_completo.parquet", index=False)

print()
print("  ✅ results/nsga3_v3_final.csv")
print("  ✅ results/nsga3_v3_final.parquet")
print("  ✅ results/nsga3_v3_pareto_completo.csv       ← para figuras")
print("=" * 68)