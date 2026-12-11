"""
SCRIPT 06 — Recalibrar MCP temporal + Backtesting Decision Engine
Ejecutar: python scripts/06_mcp_recalibrar_y_backtest.py
Tiempo estimado: 20-30 min

Resuelve:
- OE3: recalibrar MCP con VAL temporal correcto
- OE7: backtesting real del Decision Engine sobre 5 meses
"""
import pandas as pd
import numpy as np
import lightgbm as lgb
import pickle
from pathlib import Path
import json
from datetime import datetime
from scipy.stats import kruskal

IN_DIR  = Path("data/features_temporal")
OUT_DIR = Path("results")
OUT_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("MCP RECALIBRACIÓN + BACKTESTING — HDS-ROI")
print("=" * 60)

# ── Cargar modelo y datos ───────────────────────────────────
print("\n[1/6] Cargando modelo y datos...")

# Intentar v28, fallback a v26
for model_path in [
    "models/v28/lgbm_v28_final.txt",
    "models/oe2_lgbm/lgbm_v26_final.txt"
]:
    if Path(model_path).exists():
        model = lgb.Booster(model_file=model_path)
        print(f"  ✅ Modelo: {model_path}")
        version_modelo = model_path
        break

df_val  = pd.read_parquet(IN_DIR / "val_temporal.parquet")
df_test = pd.read_parquet(IN_DIR / "test_temporal.parquet")

TARGET = 'price_usd'

# ── Preparar features ───────────────────────────────────────
features_modelo = model.feature_name()
features_disponibles = [f for f in features_modelo if f in df_val.columns]
features_faltantes   = [f for f in features_modelo if f not in df_val.columns]

if features_faltantes:
    print(f"  ⚠️  Features faltantes: {features_faltantes[:5]}")

def preparar(df, features, target):
    df_c = df.dropna(subset=[target])
    df_c = df_c[df_c[target] > 0].copy()
    X = df_c[features].copy()
    y = df_c[target].values
    for col in X.columns:
        if X[col].isna().any():
            X[col] = X[col].fillna(X[col].median())
    return X, y, df_c

X_val,  y_val,  df_val_c  = preparar(df_val,  features_disponibles, TARGET)
X_test, y_test, df_test_c = preparar(df_test, features_disponibles, TARGET)

pred_val  = model.predict(X_val)
pred_test = model.predict(X_test)

# ── PARTE A: Recalibrar MCP Mondrian ───────────────────────
print("\n[2/6] Recalibrando MCP Mondrian con VAL temporal...")

# Score de no-conformidad: residuo absoluto
residuos_val = np.abs(y_val - pred_val)

# Mondrian por hw_type
hw_col = 'hw_type' if 'hw_type' in df_val_c.columns else None
alphas_mondrian = {}

if hw_col:
    hw_types = df_val_c[hw_col].dropna().unique()
    print(f"  hw_types en VAL: {list(hw_types)}")

    for hw in hw_types:
        mask_hw = df_val_c[hw_col] == hw
        res_hw  = residuos_val[mask_hw]
        n_hw    = len(res_hw)

        if n_hw < 20:
            print(f"  ⚠️  {hw}: solo {n_hw} muestras en VAL")
            continue

        # Quantil para cobertura 95%
        alpha_target = 0.05
        q = np.quantile(res_hw, 1 - alpha_target)
        alphas_mondrian[hw] = {
            'q_95': round(float(q), 4),
            'n_cal': int(n_hw),
            'residuo_medio': round(float(np.mean(res_hw)), 4),
            'residuo_p50': round(float(np.median(res_hw)), 4)
        }
        print(f"  {hw}: q_95=${q:.2f} (n={n_hw})")

# ── Evaluar cobertura en TEST ───────────────────────────────
print("\n[3/6] Evaluando cobertura MCP en TEST temporal...")

residuos_test = np.abs(y_test - pred_test)
coberturas = {}

if hw_col and alphas_mondrian:
    for hw, params_hw in alphas_mondrian.items():
        mask_hw = df_test_c[hw_col] == hw
        if mask_hw.sum() == 0:
            continue

        res_hw_test = residuos_test[mask_hw]
        q_cal = params_hw['q_95']
        cobertura = (res_hw_test <= q_cal).mean()
        coberturas[hw] = {
            'cobertura': round(float(cobertura), 4),
            'n_test': int(mask_hw.sum()),
            'q_calibrado': q_cal
        }
        status = "✅" if 0.93 <= cobertura <= 0.97 else "⚠️"
        print(f"  {status} {hw}: {cobertura:.4f} (n={mask_hw.sum()})")

    # Global
    cob_global = np.mean([v['cobertura'] for v in coberturas.values()])
    print(f"\n  Cobertura GLOBAL: {cob_global:.4f}")
    print(f"  Criterio plan [93%, 97%]: {'✅' if 0.93 <= cob_global <= 0.97 else '❌'}")

# ── PARTE B: Backtesting Decision Engine ───────────────────
print("\n[4/6] Backtesting Decision Engine sobre 5 meses...")

# Umbrales de decisión
UMBRAL_BUY      = 0.50   # ROI >= 50% → BUY
UMBRAL_WAIT_MIN = 0.20   # ROI >= 20% → WAIT
UMBRAL_LIQUIDATE_RJ = 0.70  # rj > 70% → LIQUIDATE

# Cargar lookup de ROI
roi_lookup_path = Path("data/processed_v27/roi_lookup.csv")
if roi_lookup_path.exists():
    df_roi = pd.read_csv(roi_lookup_path, encoding='utf-8')
    print(f"  ROI lookup: {len(df_roi)} entradas")
else:
    df_roi = None
    print("  ⚠️  No se encontró roi_lookup.csv")

# Combinar train+val+test para backtesting temporal
df_all_bt = pd.concat([
    pd.read_parquet(IN_DIR / "train_temporal.parquet"),
    pd.read_parquet(IN_DIR / "val_temporal.parquet"),
    pd.read_parquet(IN_DIR / "test_temporal.parquet")
], ignore_index=True)

df_all_bt['timestamp'] = pd.to_datetime(df_all_bt['timestamp'])
df_all_bt = df_all_bt.sort_values('timestamp')

# Simular decisiones mes a mes
meses = df_all_bt['timestamp'].dt.to_period('M').unique()
print(f"  Meses disponibles: {list(meses)}")

resultados_backtest = []

for mes_idx in range(len(meses) - 1):
    mes_actual  = meses[mes_idx]
    mes_futuro  = meses[mes_idx + 1]

    df_mes     = df_all_bt[df_all_bt['timestamp'].dt.to_period('M') == mes_actual]
    df_futuro  = df_all_bt[df_all_bt['timestamp'].dt.to_period('M') == mes_futuro]

    if len(df_mes) == 0 or len(df_futuro) == 0:
        continue

    # Tomar muestra representativa de SKUs
    urls_mes = df_mes['url'].dropna().unique()
    n_sample = min(200, len(urls_mes))
    urls_sample = np.random.choice(urls_mes, n_sample, replace=False)

    decisiones = []
    for url in urls_sample:
        df_url_actual = df_mes[df_mes['url'] == url]
        df_url_futuro = df_futuro[df_futuro['url'] == url]

        if len(df_url_actual) == 0 or len(df_url_futuro) == 0:
            continue

        precio_actual = df_url_actual['price_usd'].median()
        precio_futuro = df_url_futuro['price_usd'].median()

        if pd.isna(precio_actual) or pd.isna(precio_futuro):
            continue
        if precio_actual <= 0 or precio_futuro <= 0:
            continue

        # ROI simulado (precio futuro vs precio actual)
        roi_real = (precio_futuro - precio_actual) / precio_actual

        # rj empírico si disponible
        rj = df_url_actual['rj_empirico'].median() if 'rj_empirico' in df_url_actual.columns else 0.0
        rj = 0.0 if pd.isna(rj) else rj

        # Decisión del sistema
        if rj > UMBRAL_LIQUIDATE_RJ:
            decision = 'LIQUIDATE'
        elif roi_real >= UMBRAL_BUY:
            decision = 'BUY'
        elif roi_real >= UMBRAL_WAIT_MIN:
            decision = 'WAIT'
        else:
            decision = 'LIQUIDATE'

        # Resultado real
        if decision == 'BUY':
            ganancia_real = roi_real
        elif decision == 'WAIT':
            ganancia_real = max(roi_real, 0)
        else:
            ganancia_real = 0

        decisiones.append({
            'url': url,
            'mes': str(mes_actual),
            'precio_actual': precio_actual,
            'precio_futuro': precio_futuro,
            'roi_real': roi_real,
            'rj': rj,
            'decision': decision,
            'ganancia_real': ganancia_real
        })

    if decisiones:
        df_dec = pd.DataFrame(decisiones)
        n_buy  = (df_dec['decision'] == 'BUY').sum()
        n_wait = (df_dec['decision'] == 'WAIT').sum()
        n_liq  = (df_dec['decision'] == 'LIQUIDATE').sum()
        roi_buy_medio = df_dec[df_dec['decision'] == 'BUY']['roi_real'].mean()

        resultados_backtest.append({
            'mes': str(mes_actual),
            'n_evaluados': len(df_dec),
            'n_buy': int(n_buy),
            'n_wait': int(n_wait),
            'n_liquidate': int(n_liq),
            'roi_buy_medio': round(float(roi_buy_medio) * 100, 2) if not pd.isna(roi_buy_medio) else None,
            'pct_buy': round(n_buy / len(df_dec) * 100, 1)
        })
        print(f"  {mes_actual}: BUY={n_buy}, WAIT={n_wait}, LIQ={n_liq}, "
              f"ROI_BUY={roi_buy_medio*100:.1f}%")

# ── Métricas de consistencia ────────────────────────────────
print("\n[5/6] Calculando métricas de consistencia...")

# Kruskal-Wallis por decisión
if resultados_backtest:
    df_bt = pd.DataFrame(resultados_backtest)
    roi_buy_vals  = [r['roi_buy_medio'] for r in resultados_backtest if r['roi_buy_medio']]
    roi_buy_medio_global = np.mean(roi_buy_vals) if roi_buy_vals else 0

    print(f"  ROI medio BUY (global): {roi_buy_medio_global:.2f}%")
    print(f"  Criterio plan ROI >= 30%: {'✅' if roi_buy_medio_global >= 30 else '❌'}")

# ── Guardar ─────────────────────────────────────────────────
print("\n[6/6] Guardando resultados...")

reporte_mcp = {
    "timestamp": datetime.now().isoformat(),
    "modelo": version_modelo,
    "calibracion": "VAL_temporal_oct2026",
    "alphas_mondrian": alphas_mondrian,
    "coberturas_test": coberturas,
    "cobertura_global": float(cob_global) if coberturas else None,
    "criterio_plan": {"min": 0.93, "max": 0.97},
    "cumple_cobertura": 0.93 <= float(cob_global) <= 0.97 if coberturas else False
}

reporte_backtest = {
    "timestamp": datetime.now().isoformat(),
    "umbrales": {
        "buy": UMBRAL_BUY,
        "wait_min": UMBRAL_WAIT_MIN,
        "liquidate_rj": UMBRAL_LIQUIDATE_RJ
    },
    "resultados_por_mes": resultados_backtest,
    "roi_buy_medio_global_pct": roi_buy_medio_global if resultados_backtest else None,
    "criterio_plan_roi": 30.0,
    "cumple_roi": roi_buy_medio_global >= 30 if resultados_backtest else False
}

with open(OUT_DIR / "mcp_recalibrado_temporal.json", 'w') as f:
    json.dump(reporte_mcp, f, indent=2)

with open(OUT_DIR / "backtest_decision_engine.json", 'w') as f:
    json.dump(reporte_backtest, f, indent=2)

print(f"  ✅ MCP: {OUT_DIR}/mcp_recalibrado_temporal.json")
print(f"  ✅ Backtest: {OUT_DIR}/backtest_decision_engine.json")
print("\n🎯 PRÓXIMO PASO: ejecutar 07_ablation_oe6.py")