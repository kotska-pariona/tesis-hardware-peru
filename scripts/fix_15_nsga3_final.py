"""
fix_15_nsga3_final.py

NSGA-III sobre 7 SKUs CPU validados (roi_por_sku_TESIS_FINAL.parquet)

Objetivos (3):
  f1: maximizar ROI_portafolio (minimizar -ROI)
  f2: minimizar riesgo = varianza ponderada de ROI individual
  f3: maximizar cobertura = número de SKUs distintos en portafolio

Restricción:
  sum(x_i * costo_landed_i) <= B  (presupuesto en PEN)

Variable de decisión:
  x_i = número de unidades del SKU i (entero >= 0)

Escenarios de presupuesto: S/ 5,000 / 10,000 / 20,000 / 50,000
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ── pymoo ───────────────────────────────────
try:
    from pymoo.algorithms.moo.nsga3 import NSGA3
    from pymoo.util.ref_dirs import get_reference_directions
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.sampling.rnd import IntegerRandomSampling
    from pymoo.operators.repair.rounding import RoundingRepair
except ImportError:
    print("Instalando pymoo...")
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pymoo", "-q"])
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
print("=" * 64)
print("NSGA-III — Portafolio Dropshipping Hardware Perú")
print("=" * 64)

# ── Cargar SKUs validados ────────────────────
df = pd.read_parquet(RESULTS_DIR / "roi_por_sku_TESIS_FINAL.parquet")
df = df.sort_values("roi_pred_pct", ascending=False).reset_index(drop=True)

n_sku = len(df)
print(f"\n  SKUs en portafolio: {n_sku}")
print()
for _, r in df.iterrows():
    print(f"  {r['sku_key']:<35} ROI={r['roi_pred_pct']:>7.2f}%  "
          f"costo=S/{r['costo_landed_pen']:>8.2f}  "
          f"n_c={int(r['n_compra'])}  n_v={int(r['n_venta'])}")

# Arrays de trabajo
roi    = df["roi_pred_pct"].values / 100.0        # fracción
costo  = df["costo_landed_pen"].values             # PEN por unidad
skus   = df["sku_key"].values

# Riesgo por SKU: diferencia pred-real como proxy de incertidumbre
diff   = df["diff_roi_abs"].values / 100.0

# ════════════════════════════════════════════
# Problema NSGA-III
# ════════════════════════════════════════════
class DropshippingPortfolio(Problem):
    """
    Variables: x_i = unidades del SKU i, entero en [0, x_max_i]
    x_max_i = floor(B / costo_i)  — máximo físicamente posible

    Objetivos (todos a minimizar en pymoo):
      F1 = -ROI_portafolio_ponderado
      F2 = varianza_ponderada_ROI  (riesgo)
      F3 = -diversificacion        (-fracción de SKUs con x_i > 0)

    Restricción:
      G1 = sum(x_i * costo_i) - B <= 0
    """
    def __init__(self, presupuesto):
        self.B      = presupuesto
        self.roi    = roi
        self.costo  = costo
        self.diff   = diff
        self.n      = n_sku
        x_max = np.floor(presupuesto / costo).astype(int)
        x_max = np.maximum(x_max, 0)
        super().__init__(
            n_var=n_sku,
            n_obj=3,
            n_ieq_constr=1,
            xl=np.zeros(n_sku, dtype=int),
            xu=x_max,
            vtype=int,
        )

    def _evaluate(self, X, out, *args, **kwargs):
        X = np.round(X).astype(int)
        inversion = X * self.costo          # (pop, n_sku)
        total_inv = inversion.sum(axis=1)   # (pop,)

        # Evitar división por cero
        safe_inv = np.where(total_inv > 0, total_inv, 1.0)

        # Pesos por inversión
        w = inversion / safe_inv[:, None]   # (pop, n_sku)

        # F1: -ROI ponderado
        roi_port = (w * self.roi[None, :]).sum(axis=1)
        F1 = -roi_port

        # F2: varianza ponderada (riesgo)
        # Usamos diff_roi como desviación estándar proxy
        F2 = (w * self.diff[None, :] ** 2).sum(axis=1)

        # F3: -diversificación (fracción de SKUs activos)
        activos = (X > 0).sum(axis=1)
        F3 = -activos / self.n

        # G1: restricción presupuesto
        G1 = total_inv - self.B

        out["F"] = np.column_stack([F1, F2, F3])
        out["G"] = G1[:, None]

# ════════════════════════════════════════════
# Ejecutar por escenario de presupuesto
# ════════════════════════════════════════════
PRESUPUESTOS = {
    "S/ 5,000":  5_000,
    "S/ 10,000": 10_000,
    "S/ 20,000": 20_000,
    "S/ 50,000": 50_000,
}

resultados = []

ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=12)

for label, B in PRESUPUESTOS.items():
    print(f"\n{'='*64}")
    print(f"  Presupuesto: {label}  (S/ {B:,})")
    print(f"{'='*64}")

    problem = DropshippingPortfolio(presupuesto=B)

    # Verificar que al menos un SKU cabe
    caben = (costo <= B).sum()
    if caben == 0:
        print(f"  ⚠️  Ningún SKU cabe en este presupuesto — skip")
        continue
    print(f"  SKUs que caben: {caben}/{n_sku}")

    algorithm = NSGA3(
        pop_size=200,
        ref_dirs=ref_dirs,
        sampling=IntegerRandomSampling(),
        crossover=SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair()),
        mutation=PM(prob=1.0/n_sku, eta=20, vtype=float, repair=RoundingRepair()),
        eliminate_duplicates=True,
    )

    res = minimize(
        problem,
        algorithm,
        termination=("n_gen", 300),
        seed=42,
        verbose=False,
    )

    if res.X is None:
        print("  ⚠️  Sin solución factible")
        continue

    X_opt = np.round(res.X).astype(int)
    F_opt = res.F

    # Filtrar soluciones factibles (dentro del presupuesto)
    inv_total = (X_opt * costo[None, :]).sum(axis=1)
    factibles = inv_total <= B * 1.001  # tolerancia 0.1%
    X_opt = X_opt[factibles]
    F_opt = F_opt[factibles]
    inv_total = inv_total[factibles]

    if len(X_opt) == 0:
        print("  ⚠️  Sin soluciones factibles tras filtro")
        continue

    print(f"  Soluciones en frente de Pareto: {len(X_opt)}")

    # ── Seleccionar solución representativa ──
    # Criterio: mayor ROI entre las que tienen diversificación >= 2 SKUs
    activos_arr = (X_opt > 0).sum(axis=1)
    roi_arr     = -F_opt[:, 0]
    riesgo_arr  = F_opt[:, 1]

    # Preferir diversificación >= 2
    mask_div = activos_arr >= min(2, caben)
    if mask_div.sum() > 0:
        idx_best = np.argmax(roi_arr * mask_div - 1e9 * (~mask_div))
    else:
        idx_best = np.argmax(roi_arr)

    x_best   = X_opt[idx_best]
    roi_best = roi_arr[idx_best]
    inv_best = inv_total[idx_best]

    print(f"\n  ── Solución recomendada ──")
    print(f"  ROI portafolio:  {roi_best*100:.2f}%")
    print(f"  Inversión total: S/ {inv_best:,.2f} / S/ {B:,}")
    print(f"  SKUs activos:    {(x_best>0).sum()}")
    print()
    print(f"  {'SKU':<35} {'x':>4} {'inv_PEN':>10} {'ROI_SKU%':>10} {'peso%':>7}")
    print("  " + "-"*70)

    fila = {"presupuesto_label": label, "presupuesto_pen": B,
            "roi_portafolio_pct": roi_best * 100,
            "inversion_pen": inv_best,
            "n_skus_activos": int((x_best > 0).sum()),
            "n_pareto": len(X_opt)}

    ganancia_total = 0.0
    for i, xi in enumerate(x_best):
        if xi > 0:
            inv_i   = xi * costo[i]
            peso_i  = inv_i / inv_best if inv_best > 0 else 0
            ganancia = inv_i * roi[i]
            ganancia_total += ganancia
            print(f"  {skus[i]:<35} {xi:>4} "
                  f"S/{inv_i:>9,.2f} {roi[i]*100:>10.2f}% {peso_i*100:>6.1f}%")
            fila[f"sku_{i}_nombre"] = skus[i]
            fila[f"sku_{i}_unidades"] = int(xi)
            fila[f"sku_{i}_inversion"] = round(inv_i, 2)
            fila[f"sku_{i}_roi_pct"] = round(roi[i]*100, 2)

    print(f"\n  Ganancia bruta estimada: S/ {ganancia_total:,.2f}")
    print(f"  Retorno neto estimado:   S/ {inv_best + ganancia_total:,.2f}")

    resultados.append(fila)

# ════════════════════════════════════════════
print(f"\n{'='*64}")
print("RESUMEN EJECUTIVO — Frente de Pareto por presupuesto")
print(f"{'='*64}")
print()
print(f"  {'Presupuesto':<12} {'ROI port%':>10} {'Inversión':>12} "
      f"{'Ganancia':>12} {'SKUs':>6} {'Pareto':>7}")
print("  " + "-"*65)
for r in resultados:
    ganancia = r['inversion_pen'] * r['roi_portafolio_pct'] / 100
    print(f"  {r['presupuesto_label']:<12} "
          f"{r['roi_portafolio_pct']:>10.2f}% "
          f"S/{r['inversion_pen']:>10,.0f} "
          f"S/{ganancia:>10,.0f} "
          f"{r['n_skus_activos']:>6} "
          f"{r['n_pareto']:>7}")

# Guardar resultados
df_res = pd.DataFrame(resultados)
df_res.to_csv(RESULTS_DIR / "nsga3_portafolio_final.csv", index=False)
df_res.to_parquet(RESULTS_DIR / "nsga3_portafolio_final.parquet", index=False)

print()
print("  ✅ results/nsga3_portafolio_final.csv")
print("  ✅ results/nsga3_portafolio_final.parquet")
print("=" * 64)