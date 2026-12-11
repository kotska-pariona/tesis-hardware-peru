"""
fix_16_nsga3_con_obsolescencia.py

NSGA-III v2: incorpora score de obsolescencia BERT como cuarto objetivo
y penaliza SKUs con alta probabilidad de obsolescencia.

Objetivos (3):
  f1: minimizar -ROI_ajustado  (ROI × (1 - P_obs))
  f2: minimizar riesgo         (varianza ponderada diff_roi)
  f3: minimizar -diversificación

ROI_ajustado = ROI_base × (1 - P_obsolescencia)

Si no hay scores BERT disponibles, se asignan scores heurísticos
basados en generación del procesador (más antiguo = más obsoleto).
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
print("=" * 64)
print("NSGA-III v2 — ROI + Obsolescencia + Riesgo + Diversificación")
print("=" * 64)

# ── Cargar SKUs ──────────────────────────────
df = pd.read_parquet(RESULTS_DIR / "roi_por_sku_TESIS_FINAL.parquet")
df = df.sort_values("roi_pred_pct", ascending=False).reset_index(drop=True)

# ── Score de obsolescencia por SKU ───────────
# Intentar cargar desde archivo si existe
obs_path = RESULTS_DIR / "obsolescencia_scores.csv"
if obs_path.exists():
    df_obs = pd.read_csv(obs_path)
    df = df.merge(df_obs[['sku_key','p_obsolescencia']], on='sku_key', how='left')
    df['p_obsolescencia'] = df['p_obsolescencia'].fillna(0.3)
    print("  Scores BERT cargados desde obsolescencia_scores.csv")
else:
    # Heurística basada en generación del procesador
    # Más reciente = menos obsoleto; más antiguo = más obsoleto
    OBS_HEURISTICA = {
        # Zen 5 (2024-2025) — muy reciente
        'AMD|RYZEN_9_9950X|cpu':    0.05,
        'AMD|RYZEN_9_9900X|cpu':    0.05,
        'AMD|RYZEN_7_9700X|cpu':    0.08,
        'AMD|RYZEN_5_9600X|cpu':    0.08,
        # Zen 4 + 3D (2022-2023) — riesgo moderado
        'AMD|RYZEN_7_9800X3D|cpu':  0.12,
        # Zen 3 (2020-2021) — riesgo alto
        'AMD|RYZEN_7_5800X3D|cpu':  0.35,
        # Intel 12th gen (2021) — riesgo alto
        'Intel|CORE_I5-12600KF|cpu': 0.40,
    }
    df['p_obsolescencia'] = df['sku_key'].map(OBS_HEURISTICA).fillna(0.20)
    print("  ⚠️  Usando scores heurísticos de obsolescencia")
    print("      (cargar BERT real desde results/obsolescencia_scores.csv)")

print()
print(f"  {'SKU':<35} {'ROI_base%':>10} {'P_obs':>7} {'ROI_adj%':>10} {'costo_PEN':>10}")
print("  " + "-"*78)

df['roi_ajustado'] = df['roi_pred_pct'] / 100.0 * (1 - df['p_obsolescencia'])

for _, r in df.iterrows():
    print(f"  {r['sku_key']:<35} {r['roi_pred_pct']:>10.2f}% "
          f"{r['p_obsolescencia']:>7.2f} "
          f"{r['roi_ajustado']*100:>10.2f}% "
          f"S/{r['costo_landed_pen']:>9.2f}")

# Arrays
roi_adj = df['roi_ajustado'].values
roi_base= df['roi_pred_pct'].values / 100.0
costo   = df['costo_landed_pen'].values
diff    = df['diff_roi_abs'].values / 100.0
p_obs   = df['p_obsolescencia'].values
skus    = df['sku_key'].values
n_sku   = len(df)

# ════════════════════════════════════════════
class DropshippingV2(Problem):
    """
    f1 = -ROI_ajustado_portafolio  (maximizar ROI penalizado por obsolescencia)
    f2 = riesgo_portafolio         (minimizar varianza ponderada)
    f3 = -diversificacion          (maximizar SKUs distintos activos)
    G1 = inversion_total - B <= 0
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
        X = np.round(X).astype(int)
        inv   = X * costo
        total = inv.sum(axis=1)
        safe  = np.where(total > 0, total, 1.0)
        w     = inv / safe[:, None]

        # f1: -ROI ajustado ponderado
        F1 = -(w * roi_adj[None, :]).sum(axis=1)

        # f2: riesgo = varianza ponderada (diff_roi como proxy sigma)
        F2 = (w * diff[None, :] ** 2).sum(axis=1)

        # f3: -diversificación
        F3 = -(X > 0).sum(axis=1).astype(float) / n_sku

        # G1: presupuesto
        G1 = total - self.B

        out["F"] = np.column_stack([F1, F2, F3])
        out["G"] = G1[:, None]

# ════════════════════════════════════════════
PRESUPUESTOS = {
    "S/ 5,000":  5_000,
    "S/ 10,000": 10_000,
    "S/ 20,000": 20_000,
    "S/ 50,000": 50_000,
}

ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=12)
resultados_pareto = {}
resultados_resumen = []

for label, B in PRESUPUESTOS.items():
    print(f"\n{'='*64}")
    print(f"  Presupuesto: {label}")
    print(f"{'='*64}")

    problem = DropshippingV2(B)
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

    roi_arr  = -F_opt[:, 0]
    risk_arr =  F_opt[:, 1]
    div_arr  = -F_opt[:, 2]
    activos  = (X_opt > 0).sum(axis=1)

    print(f"  Pareto solutions: {len(X_opt)}")
    print(f"  ROI_adj rango:    {roi_arr.min()*100:.1f}% – {roi_arr.max()*100:.1f}%")
    print(f"  Diversificación:  {activos.min()} – {activos.max()} SKUs activos")

    # Guardar frente de Pareto completo
    resultados_pareto[label] = {
        'X': X_opt, 'F': F_opt,
        'roi': roi_arr, 'risk': risk_arr, 'div': div_arr,
        'inv': inv_t, 'activos': activos,
    }

    # ── 3 soluciones representativas del frente ──
    # A: máximo ROI ajustado
    # B: mínimo riesgo
    # C: máxima diversificación
    idx_A = np.argmax(roi_arr)
    idx_B = np.argmin(risk_arr)
    idx_C = np.argmax(div_arr)

    for tag, idx in [("MAX_ROI", idx_A),
                     ("MIN_RIESGO", idx_B),
                     ("MAX_DIVERSIF", idx_C)]:
        x    = X_opt[idx]
        inv  = inv_t[idx]
        r    = roi_arr[idx]
        rk   = risk_arr[idx]
        act  = activos[idx]
        gan  = sum(x[i]*costo[i]*roi_base[i] for i in range(n_sku))

        print(f"\n  [{tag}]  ROI_adj={r*100:.2f}%  "
              f"riesgo={rk*10000:.2f}  "
              f"SKUs={act}  inv=S/{inv:,.0f}  ganancia=S/{gan:,.0f}")
        for i in range(n_sku):
            if x[i] > 0:
                print(f"    {skus[i]:<35} x={x[i]:>3}  "
                      f"S/{x[i]*costo[i]:>8,.0f}  "
                      f"ROI_base={roi_base[i]*100:.1f}%  "
                      f"P_obs={p_obs[i]:.2f}")

        resultados_resumen.append({
            'presupuesto': label, 'estrategia': tag,
            'roi_ajustado_pct': round(r*100, 2),
            'riesgo': round(rk, 6),
            'n_skus_activos': int(act),
            'inversion_pen': round(inv, 2),
            'ganancia_bruta_pen': round(gan, 2),
        })

# ── Tabla resumen final ──────────────────────
print(f"\n{'='*64}")
print("TABLA RESUMEN — 3 estrategias × 4 presupuestos")
print(f"{'='*64}")
df_res = pd.DataFrame(resultados_resumen)
print(df_res[['presupuesto','estrategia','roi_ajustado_pct',
              'n_skus_activos','inversion_pen','ganancia_bruta_pen'
              ]].to_string(index=False))

df_res.to_csv(RESULTS_DIR / "nsga3_v2_resumen.csv", index=False)
df_res.to_parquet(RESULTS_DIR / "nsga3_v2_resumen.parquet", index=False)

print()
print("  ✅ results/nsga3_v2_resumen.csv")
print("  ✅ results/nsga3_v2_resumen.parquet")
print("=" * 64)