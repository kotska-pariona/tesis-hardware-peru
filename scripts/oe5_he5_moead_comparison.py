"""
HDS-ROI v6.2 — Comparación NSGA-III vs MOEA/D (HE5) v3
Archivo: scripts/oe5_he5_moead_comparison.py
Fecha  : 2026-12-09
Correcciones v3:
  - E3 RAÍZ: variables binarias mal declaradas con vtype=int
             → pymoo las trata como continuas [0.0,1.0]
             → astype(int) convierte casi todo a 0 → penalización
  - SOLUCIÓN: xl=0, xu=1 enteros + redondeo np.round() en _evaluate
  - REF_POINT: calculado dinámicamente tras primera evaluación
  - Diagnóstico: imprimir F real antes de filtrar
"""

import numpy as np
import json
import datetime
import os
from scipy.stats import wilcoxon, mannwhitneyu
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.indicators.hv import HV
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation

# ============================================================
# PARÁMETROS OE5
# ============================================================
N_SKUS        = 80
BUDGET_USD    = 5_000.0
N_OBJ         = 4
N_GEN         = 150
POP_SIZE      = 200
N_RUNS        = 30
ALPHA         = 0.05
PENALTY_LARGE = 10.0    # penalización moderada (no 1e6)
                         # para que el frente sea visible

# REF_POINT: se calcula dinámicamente en main()
# Valor inicial conservador (se actualiza tras diagnóstico)
REF_POINT = np.array([10.0, 2.0, 10.0, 2.0])


# ============================================================
# PROBLEMA BINARIO CORRECTO PARA PYMOO
# Variables: xl=0, xu=1 (enteros) → redondeo en _evaluate
# Sin restricciones explícitas (compatible MOEA/D 0.6.2)
# ============================================================
class PortfolioHardwareProblem(Problem):
    def __init__(self, precios, margenes, rj_scores,
                 categorias):
        # CORRECCIÓN CLAVE: xl y xu como enteros 0/1
        # pymoo usará BinaryRandomSampling con estos límites
        super().__init__(
            n_var=N_SKUS,
            n_obj=N_OBJ,
            n_ieq_constr=0,
            xl=np.zeros(N_SKUS, dtype=int),
            xu=np.ones(N_SKUS, dtype=int)
        )
        self.precios    = precios
        self.margenes   = margenes
        self.rj_scores  = rj_scores
        self.categorias = categorias

    def _evaluate(self, X, out, *args, **kwargs):
        # CORRECCIÓN CLAVE: redondear a binario explícitamente
        X_bin = np.round(X).astype(int)
        F = np.zeros((len(X_bin), N_OBJ))

        for i, x in enumerate(X_bin):
            n_sel = int(x.sum())

            # Penalización moderada por infactibilidad
            if n_sel == 0:
                F[i] = [PENALTY_LARGE] * N_OBJ
                continue

            capital  = float(np.sum(x * self.precios))
            ganancia = float(np.sum(x * self.margenes))

            if capital > BUDGET_USD:
                # Penalización proporcional al exceso
                exceso = (capital - BUDGET_USD) / BUDGET_USD
                F[i] = [PENALTY_LARGE * (1 + exceso)] * N_OBJ
                continue

            # ── Objetivos reales ──────────────────────────
            roi     = ganancia / capital if capital > 0 else 0.0
            rj_med  = float(np.mean(self.rj_scores[x == 1]))

            cats_sel     = self.categorias[x == 1]
            n_cats       = len(np.unique(cats_sel))
            n_cats_total = max(len(np.unique(self.categorias)), 1)
            diversif     = n_cats / n_cats_total

            pesos = (x * self.precios) / capital
            hhi   = float(np.sum(pesos[pesos > 0] ** 2))

            # pymoo minimiza → negar los que se maximizan
            F[i, 0] = -roi       # maximizar ROI
            F[i, 1] =  rj_med    # minimizar riesgo
            F[i, 2] = -diversif  # maximizar diversificación
            F[i, 3] =  hhi       # minimizar HHI

        out["F"] = F


# ============================================================
# DATOS
# ============================================================
def cargar_datos_oe5(seed=42):
    try:
        import pandas as pd
        df = pd.read_csv(
            'data/features/oe9_feature_matrix.csv'
        ).head(N_SKUS)
        precios    = df['price_usd'].values.astype(float)
        margenes   = df['margen_usd'].values.astype(float)
        rj_scores  = df['rj_score'].values.astype(float)
        categorias = df['category'].astype(
            'category').cat.codes.values
        print(f"[INFO] Datos reales: {len(df)} SKUs")
    except Exception as e:
        print(f"[WARN] Datos reales no disponibles ({e})")
        rng = np.random.default_rng(seed)
        # Precios bajos para que pocas unidades quepan en USD 5000
        # Precio medio ~USD 63 → ~79 SKUs caben en presupuesto
        precios    = rng.uniform(10, 120, N_SKUS)
        margenes   = precios * rng.uniform(0.30, 0.80, N_SKUS)
        rj_scores  = rng.beta(1.5, 5.0, N_SKUS)
        categorias = rng.integers(0, 10, N_SKUS)
        print(f"[INFO] Datos calibrados — "
              f"precio medio: USD {precios.mean():.2f}, "
              f"suma total: USD {precios.sum():.2f}")
        print(f"[INFO] Con presupuesto USD {BUDGET_USD:.0f}, "
              f"caben ~{int(BUDGET_USD/precios.mean())} SKUs promedio")
    return precios, margenes, rj_scores, categorias


# ============================================================
# DIAGNÓSTICO: verificar que el problema genera F reales
# ============================================================
def diagnosticar_problema(precios, margenes,
                           rj_scores, categorias):
    print("\n[DIAG] Verificando evaluación del problema...")
    prob = PortfolioHardwareProblem(
        precios, margenes, rj_scores, categorias
    )
    rng = np.random.default_rng(0)

    # Generar 10 soluciones binarias aleatorias
    X_test = rng.integers(0, 2, size=(10, N_SKUS)).astype(float)
    out = {}
    prob._evaluate(X_test, out)
    F_test = out["F"]

    n_valid = np.sum(np.all(F_test < PENALTY_LARGE, axis=1))
    print(f"[DIAG] Soluciones válidas: {n_valid}/10")
    print(f"[DIAG] F[0] = {F_test[0].round(4)}")
    print(f"[DIAG] F min por obj: {F_test[F_test[:,0]<PENALTY_LARGE].min(axis=0).round(4) if n_valid>0 else 'N/A'}")
    print(f"[DIAG] F max por obj: {F_test[F_test[:,0]<PENALTY_LARGE].max(axis=0).round(4) if n_valid>0 else 'N/A'}")

    if n_valid == 0:
        print("[DIAG] ERROR: Ninguna solución válida. "
              "Revisar presupuesto vs precios.")
        print(f"[DIAG] Suma precios todos SKUs: "
              f"USD {precios.sum():.2f}")
        print(f"[DIAG] Presupuesto: USD {BUDGET_USD:.2f}")
    return n_valid > 0


# ============================================================
# CALCULAR REF_POINT DINÁMICO
# ============================================================
def calcular_ref_point(precios, margenes,
                        rj_scores, categorias, seed=42):
    """
    Ejecuta NSGA-III una vez para estimar el nadir del frente.
    REF_POINT = nadir + 10% de margen.
    """
    print("\n[REF] Calculando REF_POINT dinámico...")
    prob = PortfolioHardwareProblem(
        precios, margenes, rj_scores, categorias
    )
    ref_dirs = get_reference_directions(
        "das-dennis", N_OBJ, n_partitions=5
    )
    algo = NSGA3(
        ref_dirs=ref_dirs,
        pop_size=POP_SIZE,
        sampling=BinaryRandomSampling(),
        crossover=TwoPointCrossover(),
        mutation=BitflipMutation(),
        seed=seed
    )
    res = minimize(
        prob, algo,
        get_termination("n_gen", 50),  # rápido
        seed=seed, verbose=False
    )
    if res.F is not None and len(res.F) > 0:
        mask = np.all(res.F < PENALTY_LARGE, axis=1)
        F_v  = res.F[mask]
        if len(F_v) > 0:
            nadir = F_v.max(axis=0)
            ref_pt = nadir + np.abs(nadir) * 0.1 + 0.01
            print(f"[REF] Nadir empírico : {nadir.round(4)}")
            print(f"[REF] REF_POINT final: {ref_pt.round(4)}")
            return ref_pt
    print("[REF] No se pudo calcular nadir. "
          "Usando REF_POINT conservador.")
    return REF_POINT


# ============================================================
# EJECUTAR ALGORITMO N_RUNS VECES
# ============================================================
def ejecutar_algoritmo(nombre, precios, margenes,
                       rj_scores, categorias,
                       ref_point, n_runs=N_RUNS):
    hv_values   = []
    hv_calc     = HV(ref_point=ref_point)
    termination = get_termination("n_gen", N_GEN)

    # Operadores binarios explícitos
    sampling  = BinaryRandomSampling()
    crossover = TwoPointCrossover()
    mutation  = BitflipMutation()

    for run in range(n_runs):
        seed_run = 42 + run

        prob = PortfolioHardwareProblem(
            precios, margenes, rj_scores, categorias
        )
        ref_dirs = get_reference_directions(
            "das-dennis", N_OBJ, n_partitions=5
        )

        if nombre == "NSGA3":
            algo = NSGA3(
                ref_dirs=ref_dirs,
                pop_size=POP_SIZE,
                sampling=sampling,
                crossover=crossover,
                mutation=mutation,
                seed=seed_run
            )
        elif nombre == "MOEAD":
            algo = MOEAD(
                ref_dirs=ref_dirs,
                n_neighbors=15,
                prob_neighbor_mating=0.7,
                sampling=sampling,
                crossover=crossover,
                mutation=mutation,
                seed=seed_run
            )
        else:
            raise ValueError(f"Algoritmo: {nombre}")

        res = minimize(
            prob, algo, termination,
            seed=seed_run, verbose=False
        )

        if res.F is not None and len(res.F) > 0:
            mask    = np.all(res.F < PENALTY_LARGE, axis=1)
            F_valid = res.F[mask]
            if len(F_valid) > 0:
                F_clip  = np.clip(F_valid, None, ref_point)
                hv      = float(hv_calc(F_clip))
                n_par   = len(F_valid)
            else:
                hv, n_par = 0.0, 0
        else:
            hv, n_par = 0.0, 0

        hv_values.append(hv)
        print(f"  [{nombre}] Run {run+1:02d}/{n_runs} "
              f"seed={seed_run} → "
              f"HV={hv:.6f} n_pareto={n_par}")

    return np.array(hv_values)


# ============================================================
# PRUEBA ESTADÍSTICA
# ============================================================
def prueba_estadistica(hv_nsga3, hv_moead):
    diff = hv_nsga3 - hv_moead
    if np.all(diff == 0):
        return {
            "wilcoxon_statistic": 0.0,
            "wilcoxon_p_value"  : 1.0,
            "mannwhitney_U"     : 0.0,
            "mannwhitney_p"     : 1.0,
            "he5_cumple"        : False,
            "conclusion"        : "NO CONFIRMADA (sin diferencia)"
        }
    stat_w, p_w = wilcoxon(hv_nsga3, hv_moead,
                            alternative='greater')
    stat_u, p_u = mannwhitneyu(hv_nsga3, hv_moead,
                                alternative='greater')
    return {
        "wilcoxon_statistic": float(stat_w),
        "wilcoxon_p_value"  : float(p_w),
        "mannwhitney_U"     : float(stat_u),
        "mannwhitney_p"     : float(p_u),
        "alpha"             : ALPHA,
        "he5_cumple"        : bool(p_w < ALPHA),
        "conclusion"        : "CONFIRMADA"
                              if p_w < ALPHA
                              else "NO CONFIRMADA"
    }


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 60)
    print("HDS-ROI v6.2 — HE5: NSGA-III vs MOEA/D (v3)")
    print(f"Fecha  : {datetime.datetime.now().isoformat()}")
    print(f"N_RUNS={N_RUNS}, N_GEN={N_GEN}, "
          f"POP={POP_SIZE}, N_SKUS={N_SKUS}")
    print("=" * 60)

    precios, margenes, rj_scores, categorias = \
        cargar_datos_oe5()

    # 0. Diagnóstico
    ok = diagnosticar_problema(
        precios, margenes, rj_scores, categorias
    )
    if not ok:
        print("\n[ERROR] El problema no genera soluciones válidas.")
        print("Ajustar precios o presupuesto.")
        return

    # 1. REF_POINT dinámico
    ref_point = calcular_ref_point(
        precios, margenes, rj_scores, categorias
    )

    # 2. NSGA-III
    print(f"\n[1/3] Ejecutando NSGA-III ({N_RUNS} runs)...")
    hv_nsga3 = ejecutar_algoritmo(
        "NSGA3", precios, margenes, rj_scores,
        categorias, ref_point
    )

    # 3. MOEA/D
    print(f"\n[2/3] Ejecutando MOEA/D ({N_RUNS} runs)...")
    hv_moead = ejecutar_algoritmo(
        "MOEAD", precios, margenes, rj_scores,
        categorias, ref_point
    )

    # 4. Estadística
    print(f"\n[3/3] Prueba estadística Wilcoxon...")
    stats = prueba_estadistica(hv_nsga3, hv_moead)

    resultados = {
        "timestamp"   : datetime.datetime.now().isoformat(),
        "version"     : "v3-fix-binario-2026-12-09",
        "config": {
            "n_runs"    : N_RUNS,
            "n_gen"     : N_GEN,
            "pop_size"  : POP_SIZE,
            "n_skus"    : N_SKUS,
            "budget_usd": BUDGET_USD,
            "ref_point" : ref_point.tolist(),
            "alpha"     : ALPHA
        },
        "nsga3": {
            "hv_values" : hv_nsga3.tolist(),
            "hv_mean"   : float(np.mean(hv_nsga3)),
            "hv_std"    : float(np.std(hv_nsga3)),
            "hv_median" : float(np.median(hv_nsga3)),
            "hv_min"    : float(np.min(hv_nsga3)),
            "hv_max"    : float(np.max(hv_nsga3)),
        },
        "moead": {
            "hv_values" : hv_moead.tolist(),
            "hv_mean"   : float(np.mean(hv_moead)),
            "hv_std"    : float(np.std(hv_moead)),
            "hv_median" : float(np.median(hv_moead)),
            "hv_min"    : float(np.min(hv_moead)),
            "hv_max"    : float(np.max(hv_moead)),
        },
        "estadisticos" : stats,
        "he5_resultado": {
            "hipotesis" : "HV_NSGA-III > HV_MOEA/D",
            "prueba"    : "Wilcoxon signed-rank (unilateral)",
            "alpha"     : ALPHA,
            "p_value"   : stats["wilcoxon_p_value"],
            "cumple"    : stats["he5_cumple"],
            "conclusion": stats["conclusion"]
        }
    }

    os.makedirs("results", exist_ok=True)
    out_path = "results/oe5_he5_moead_comparison.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("RESULTADOS HE5")
    print("=" * 60)
    print(f"REF_POINT usado    : {ref_point.round(4).tolist()}")
    print(f"NSGA-III  HV media : "
          f"{resultados['nsga3']['hv_mean']:.6f} "
          f"± {resultados['nsga3']['hv_std']:.6f}")
    print(f"MOEA/D    HV media : "
          f"{resultados['moead']['hv_mean']:.6f} "
          f"± {resultados['moead']['hv_std']:.6f}")
    print(f"─" * 40)
    print(f"Wilcoxon  W        : "
          f"{stats['wilcoxon_statistic']:.4f}")
    print(f"Wilcoxon  p-value  : "
          f"{stats['wilcoxon_p_value']:.6f}")
    print(f"Mann-Whitney p     : "
          f"{stats['mannwhitney_p']:.6f}")
    print(f"HE5 cumple (p<0.05): {stats['he5_cumple']}")
    print(f"Conclusión         : {stats['conclusion']}")
    print(f"\nGuardado en: {out_path}")
    print("=" * 60)

    return resultados


if __name__ == "__main__":
    main()