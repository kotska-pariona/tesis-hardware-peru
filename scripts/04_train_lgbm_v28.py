"""
SCRIPT 04 — LightGBM v28 con features temporales (CORREGIDO)
- Lee parquet o CSV según lo que exista
- Usa features disponibles automáticamente
- Compara contra v26 en el mismo test set
"""
import pandas as pd
import numpy as np
import lightgbm as lgb
from pathlib import Path
import json
from datetime import datetime

IN_DIR  = Path("data/features_temporal")
OUT_DIR = Path("models/v28")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("TRAIN LightGBM v28 — HDS-ROI (v2)")
print("=" * 60)

# ── Leer parquet o CSV ──────────────────────────────────────
def leer(nombre):
    for ext in ['.parquet', '.csv']:
        p = IN_DIR / f"{nombre}_temporal{ext}"
        if p.exists():
            df = pd.read_parquet(p) if ext == '.parquet' \
                 else pd.read_csv(p, low_memory=False, on_bad_lines='skip')
            print(f"  ✅ {nombre}: {len(df):,} filas [{ext[1:]}]")
            return df
    # Fallback: usar processed_v27b (el mejor split previo)
    p2 = Path(f"data/processed_v27b/{nombre}.csv")
    if p2.exists():
        df = pd.read_csv(p2, low_memory=False, on_bad_lines='skip')
        print(f"  ⚠️  {nombre}: usando processed_v27b ({len(df):,} filas)")
        return df
    raise FileNotFoundError(f"No se encontró ningún split para {nombre}")

print("\n[1/5] Cargando datos...")
df_train = leer('train')
df_val   = leer('val')
df_test  = leer('test')

TARGET = 'price_usd'

# ── Detectar features disponibles automáticamente ──────────
print("\n[2/5] Detectando features disponibles...")

# Features candidatas (en orden de prioridad)
FEATURES_CANDIDATAS = [
    # Encodings categóricos
    'hw_type_enc', 'brand_enc', 'source_enc',
    # Features base
    'discount_pct', 'has_discount', 'rating', 'log_reviews',
    'is_hiraoka', 'has_orig_price', 'markup_ratio',
    # Calendario
    'mes', 'dow', 'semana_anio', 'es_fin_de_mes', 'hora_dia',
    'dias_en_dataset',
    # Specs de hardware
    'spec_gb', 'spec_tb', 'spec_ghz', 'spec_hz', 'spec_inch',
    'spec_cores', 'spec_ddr', 'spec_nvme', 'spec_pcie_gen',
    'spec_ips', 'spec_va', 'spec_curved', 'spec_gaming',
    'spec_intel_gen', 'spec_ryzen_gen',
    'log_capacity', 'gb_x_ddr', 'ghz_x_cores', 'inch_x_hz',
    'nvme_x_tb', 'gaming_x_hz',
    'ssd_is_nvme', 'ssd_is_sata', 'ssd_is_pcie4', 'ssd_is_pcie5',
    'is_4k', 'is_ultrawide', 'is_oled',
    'is_amd', 'is_intel', 'cpu_gen_score',
    'has_rtx', 'has_gtx', 'has_rx', 'has_gpu',
    'is_ultrabook', 'lap_ram_gb', 'lap_storage_tb',
    'ram_is_kit', 'ram_mhz', 'ram_score',
    # ROI features (del v27b)
    'tiene_roi', 'roi_med_modelo', 'roi_min_modelo',
    'margen_med_modelo', 'ali_med_modelo', 'ali_n_modelo',
    'viable_modelo', 'delta_vs_ali',
    # ★ NUEVAS features temporales (solo en v28)
    'ma7', 'ma30', 'vol30',
    'cambio_1obs', 'cambio_7obs', 'cambio_30obs',
    'pct_desde_max_hist', 'pct_desde_min_hist',
    'rj_empirico',
    'precio_rel_categoria', 'log_precio_rel',
    'n_competidores',
]

# Filtrar las que existen en el dataset
features_ok      = [f for f in FEATURES_CANDIDATAS if f in df_train.columns]
features_nuevas  = [f for f in features_ok if f in [
    'ma7','ma30','vol30','cambio_1obs','cambio_7obs','cambio_30obs',
    'pct_desde_max_hist','pct_desde_min_hist','rj_empirico',
    'precio_rel_categoria','log_precio_rel','n_competidores',
    'semana_anio','es_fin_de_mes','hora_dia','dias_en_dataset'
]]

print(f"  Features totales disponibles: {len(features_ok)}")
print(f"  Features temporales nuevas:   {len(features_nuevas)}")
print(f"  Features nuevas: {features_nuevas}")

# ── Preparar matrices ───────────────────────────────────────
print("\n[3/5] Preparando matrices X, y...")

def preparar(df, features, target):
    df_c = df.copy()
    df_c[target] = pd.to_numeric(df_c[target], errors='coerce')
    df_c = df_c.dropna(subset=[target])
    df_c = df_c[df_c[target] > 0]
    X = df_c[features].copy()
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')
        if X[col].isna().any():
            med = X[col].median()
            X[col] = X[col].fillna(med if not np.isnan(med) else 0)
    y = df_c[target].values
    return X.values, y

X_train, y_train = preparar(df_train, features_ok, TARGET)
X_val,   y_val   = preparar(df_val,   features_ok, TARGET)
X_test,  y_test  = preparar(df_test,  features_ok, TARGET)

print(f"  X_train: {X_train.shape}  |  y range: [{y_train.min():.0f}, {y_train.max():.0f}]")
print(f"  X_val:   {X_val.shape}")
print(f"  X_test:  {X_test.shape}")

# ── Datasets LightGBM ───────────────────────────────────────
dtrain = lgb.Dataset(X_train, label=y_train,
                     feature_name=features_ok, free_raw_data=False)
dval   = lgb.Dataset(X_val,   label=y_val,
                     reference=dtrain, free_raw_data=False)

# ── Parámetros ──────────────────────────────────────────────
params = {
    'objective':         'regression',
    'metric':            ['rmse'],
    'boosting_type':     'gbdt',
    'num_leaves':        255,
    'learning_rate':     0.01,
    'feature_fraction':  0.8,
    'bagging_fraction':  0.8,
    'bagging_freq':      5,
    'lambda_l1':         0.1,
    'lambda_l2':         0.5,
    'min_child_samples': 30,
    'n_jobs':            -1,
    'seed':              42,
    'verbose':           -1,
}

print("\n[4/5] Entrenando LightGBM v28...")
model = lgb.train(
    params,
    dtrain,
    num_boost_round=5000,
    valid_sets=[dtrain, dval],
    valid_names=['train', 'val'],
    callbacks=[
        lgb.early_stopping(stopping_rounds=100, verbose=True),
        lgb.log_evaluation(period=500),
    ],
)

# ── Evaluación ──────────────────────────────────────────────
print("\n[5/5] Evaluando...")

def evaluar(model, X, y, nombre):
    pred  = np.maximum(model.predict(X), 0)
    mae   = np.mean(np.abs(y - pred))
    medae = np.median(np.abs(y - pred))
    wmape = np.sum(np.abs(y - pred)) / np.sum(y) * 100
    mape  = np.mean(np.abs((y - pred) / (y + 1e-6))) * 100
    r2    = 1 - np.sum((y-pred)**2) / np.sum((y-np.mean(y))**2)
    print(f"\n  [{nombre}] n={len(y):,}")
    print(f"    WMAPE: {wmape:.4f}%  |  MAPE: {mape:.4f}%")
    print(f"    MAE:   ${mae:.2f}    |  MedAE: ${medae:.2f}")
    print(f"    R²:    {r2:.4f}")
    return dict(wmape=round(wmape,4), mape=round(mape,4),
                mae=round(mae,2), medae=round(medae,2),
                r2=round(r2,4), n=int(len(y)))

m_train = evaluar(model, X_train, y_train, "TRAIN")
m_val   = evaluar(model, X_val,   y_val,   "VAL")
m_test  = evaluar(model, X_test,  y_test,  "TEST")

# Comparación
v26_wmape = 13.9889
mejora    = v26_wmape - m_test['wmape']
print(f"\n  📊 COMPARACIÓN vs v26:")
print(f"    v26 WMAPE TEST: {v26_wmape}%")
print(f"    v28 WMAPE TEST: {m_test['wmape']}%")
print(f"    Mejora: {mejora:+.4f} pp  {'✅ MEJOR' if mejora > 0 else '❌ PEOR'}")

# Feature importance
fi = pd.DataFrame({
    'feature':    features_ok,
    'importance': model.feature_importance(importance_type='gain')
}).sort_values('importance', ascending=False)

print(f"\n  Top 10 features:")
for _, row in fi.head(10).iterrows():
    tag = "★" if row['feature'] in features_nuevas else " "
    print(f"    {tag} {row['feature']}: {row['importance']:.0f}")

# ── Guardar ─────────────────────────────────────────────────
model.save_model(str(OUT_DIR / "lgbm_v28_final.txt"))
fi.to_csv(OUT_DIR / "feature_importance_v28.csv", index=False)

reporte = {
    "version": "v28",
    "fecha": datetime.now().isoformat(),
    "n_features": len(features_ok),
    "features": features_ok,
    "features_temporales_nuevas": features_nuevas,
    "best_iter": int(model.best_iteration),
    "metricas": {"train": m_train, "val": m_val, "test": m_test},
    "v26_test": {"wmape": 13.9889, "r2": 0.8725, "mae": 120.65},
    "mejora_wmape_pp": round(mejora, 4),
    "cumple_mejora": mejora > 0
}

with open(OUT_DIR / "reporte_v28.json", 'w') as f:
    json.dump(reporte, f, indent=2)

print(f"\n✅ Modelo: {OUT_DIR}/lgbm_v28_final.txt")
print(f"✅ Reporte: {OUT_DIR}/reporte_v28.json")
print("🎯 PRÓXIMO PASO: ejecutar 05_chronos_benchmark.py")