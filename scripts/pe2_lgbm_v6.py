"""
pe2_lgbm_v6.py — OE2: LightGBM cross-seccional puro (sin lags)
===============================================================
Versión 6 — modelo cross-seccional honesto con la estructura del split.

CONTEXTO DEL SPLIT:
  - TRAIN: 9 fechas (12–22 jul 2026), 239,648 filas
  - VAL:   2 fechas (24–25 jul 2026),  55,239 filas, gap=2d
  - TEST:  2 fechas (5 ago + 3 oct),   40,182 filas, gap=14–73d
  - Gap mediano train→test por (sku,source): ~73 días
  - newegg_usa solo en train; ripley_pe solo en test

DECISIÓN DE DISEÑO:
  Con gap de 14–73 días, lag_1 no es un precio reciente sino la
  mediana de train (fallback). El modelo con lags colapsa a predecir
  sku_mean, que es equivalente al baseline. Se eliminan todos los
  lags y medias móviles. El modelo estima precio por perfil de
  producto: categoría, marca, fuente, specs del SKU.

FEATURES (cross-seccionales, sin información temporal del target):
  - Categóricas: sku_enc, source_enc, category_enc
  - Stats de train por (sku, source): sku_mean, sku_std, sku_min, sku_max
  - Stats de train por category: cat_mean, cat_std, cat_median
  - Stats de train por source:   src_mean, src_std, src_median
  - Temporales de la fecha de consulta: day_of_week, day_of_month,
    month, is_weekend (no del target, sino del momento de scraping)

FUGAS ELIMINADAS:
  - Sin lags (eliminan F2, F3 completamente)
  - sku_stats, cat_stats, src_stats calculadas solo sobre train
  - Sin fill con target en ningún punto
"""

import os, json, warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")
os.environ["PYTHONIOENCODING"] = "utf-8"

# ══════════════════════════════════════════════════════════════
# CONFIGURACIÓN
# ══════════════════════════════════════════════════════════════
CFG = {
    "data_dir"   : Path("data/processed"),
    "output_dir" : Path("models/pe2_lgbm"),
    "results_dir": Path("results"),

    "target"    : "price_usd",
    "group_ids" : ["sku", "source"],

    "price_min"  : 0.50,
    "price_max"  : 15_000.0,
    "price_p_low": 0.001,
    "price_p_high": 0.999,

    "lgbm_params": {
        "objective"        : "regression_l1",
        "metric"           : ["mae", "mse"],
        "learning_rate"    : 0.05,
        "num_leaves"       : 127,
        "max_depth"        : -1,
        "min_child_samples": 20,
        "feature_fraction" : 0.8,
        "bagging_fraction" : 0.8,
        "bagging_freq"     : 5,
        "reg_alpha"        : 0.1,
        "reg_lambda"       : 0.1,
        "n_jobs"           : -1,
        "verbose"          : -1,
        "seed"             : 42,
    },
    "num_boost_round": 2000,
    "early_stopping" : 100,
}

# ══════════════════════════════════════════════════════════════
# 1. CARGA Y LIMPIEZA
# ══════════════════════════════════════════════════════════════
def load_and_clean(cfg):
    print("\n" + "="*60)
    print("  1. CARGANDO Y LIMPIANDO DATOS")
    print("="*60)

    splits = {}
    for split in ["train", "val", "test"]:
        df = pd.read_csv(cfg["data_dir"] / f"{split}.csv", low_memory=False)
        splits[split] = df

    # Clipping derivado solo de train
    train_p = splits["train"][cfg["target"]].dropna()
    mask    = (train_p >= cfg["price_min"]) & (train_p <= cfg["price_max"])
    p_clean = train_p[mask]
    p_low   = float(p_clean.quantile(cfg["price_p_low"]))
    p_high  = float(p_clean.quantile(cfg["price_p_high"]))
    print(f"  Clipping desde train: [{p_low:.2f}, {p_high:.2f}]")

    cleaned = {}
    for split, df in splits.items():
        df = df.copy()
        df[cfg["target"]] = df[cfg["target"]].clip(lower=p_low, upper=p_high)
        df["price_date"]  = pd.to_datetime(df["price_date"], errors="coerce")
        df = df[
            df["price_date"].notna() &
            df[cfg["target"]].notna() &
            (df[cfg["target"]] >= cfg["price_min"])
        ].copy()
        for col in cfg["group_ids"]:
            if col in df.columns:
                df[col] = df[col].fillna("unknown").astype(str)
        p = df[cfg["target"]]
        print(f"  {split}: {len(df):,} filas | "
              f"min={p.min():.2f} | med={p.median():.2f} | max={p.max():.2f}")
        cleaned[split] = df

    return cleaned["train"], cleaned["val"], cleaned["test"], p_low, p_high


# ══════════════════════════════════════════════════════════════
# 2. STATS DE TRAIN (sin fuga, calculadas una sola vez)
# ══════════════════════════════════════════════════════════════
def compute_train_stats(train_df, cfg):
    """
    Calcula todas las estadísticas de agrupación EXCLUSIVAMENTE
    sobre train. Se propagan a val/test via merge (left join).
    Pares/categorías/fuentes no vistas en train → NaN → global_median.
    """
    target = cfg["target"]

    # Stats por (sku, source)
    sku_stats = (
        train_df
        .groupby(cfg["group_ids"])[target]
        .agg(sku_mean="mean", sku_std="std",
             sku_median="median", sku_min="min", sku_max="max",
             sku_count="count")
        .reset_index()
    )
    sku_stats["sku_std"] = sku_stats["sku_std"].fillna(0.0)

    # Stats por category
    cat_stats = pd.DataFrame()
    if "category" in train_df.columns:
        cat_stats = (
            train_df
            .groupby("category")[target]
            .agg(cat_mean="mean", cat_std="std", cat_median="median")
            .reset_index()
        )
        cat_stats["cat_std"] = cat_stats["cat_std"].fillna(0.0)

    # Stats por source
    src_stats = (
        train_df
        .groupby("source")[target]
        .agg(src_mean="mean", src_std="std", src_median="median")
        .reset_index()
    )
    src_stats["src_std"] = src_stats["src_std"].fillna(0.0)

    global_median = float(train_df[target].median())

    print(f"  Pares (sku,source) en train : {len(sku_stats):,}")
    if len(cat_stats):
        print(f"  Categorías en train         : {len(cat_stats):,}")
    print(f"  Fuentes en train            : {len(src_stats):,}")
    print(f"  Mediana global train        : {global_median:.2f}")

    return sku_stats, cat_stats, src_stats, global_median


# ══════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING CROSS-SECCIONAL (sin lags)
# ══════════════════════════════════════════════════════════════
def build_features(df, cfg, sku_stats, cat_stats, src_stats,
                   global_median, label_encoders=None, fit=False):
    """
    Features cross-seccionales puras — sin lags, sin medias móviles,
    sin ninguna referencia al target de la fila actual.

    Toda la información de precio proviene de las stats de TRAIN
    propagadas via merge.
    """
    df = df.copy()
    target = cfg["target"]

    # ── Features temporales de la fecha de consulta ──────────
    # Estas son del momento del scraping, no del precio histórico.
    df["day_of_week"]  = df["price_date"].dt.dayofweek
    df["day_of_month"] = df["price_date"].dt.day
    df["month"]        = df["price_date"].dt.month
    df["is_weekend"]   = (df["day_of_week"] >= 5).astype(int)

    # ── Stats por (sku, source) desde train ──────────────────
    df = df.merge(sku_stats, on=cfg["group_ids"], how="left")
    for col in ["sku_mean", "sku_median", "sku_min", "sku_max"]:
        df[col] = df[col].fillna(global_median)
    df["sku_std"]   = df["sku_std"].fillna(0.0)
    df["sku_count"] = df["sku_count"].fillna(0.0)

    # ── Stats por category desde train ───────────────────────
    if len(cat_stats) and "category" in df.columns:
        df = df.merge(cat_stats, on="category", how="left")
        for col in ["cat_mean", "cat_median"]:
            df[col] = df[col].fillna(global_median)
        df["cat_std"] = df["cat_std"].fillna(0.0)
    else:
        df["cat_mean"]   = global_median
        df["cat_std"]    = 0.0
        df["cat_median"] = global_median

    # ── Stats por source desde train ─────────────────────────
    df = df.merge(src_stats, on="source", how="left")
    for col in ["src_mean", "src_median"]:
        df[col] = df[col].fillna(global_median)
    df["src_std"] = df["src_std"].fillna(0.0)

    # ── Ratio features (sin target) ──────────────────────────
    # Relación entre stats de distintos niveles de agrupación
    eps = 1e-6
    df["sku_vs_cat_ratio"] = df["sku_mean"] / (df["cat_mean"] + eps)
    df["sku_vs_src_ratio"] = df["sku_mean"] / (df["src_mean"] + eps)
    df["sku_cv"]           = df["sku_std"]  / (df["sku_mean"] + eps)  # coef. variación

    # ── Encoders categóricos ──────────────────────────────────
    cat_cols = []
    for c in ["sku", "source", "category"]:
        if c in df.columns:
            cat_cols.append(c)

    if label_encoders is None:
        label_encoders = {}

    for col in cat_cols:
        df[col] = df[col].fillna("unknown").astype(str)
        if fit:
            le = LabelEncoder()
            df[f"{col}_enc"] = le.fit_transform(df[col])
            label_encoders[col] = le
        else:
            le = label_encoders.get(col)
            if le is not None:
                known = set(le.classes_)
                df[col] = df[col].apply(
                    lambda x: x if x in known else "unknown")
                if "unknown" not in known:
                    le.classes_ = np.append(le.classes_, "unknown")
                df[f"{col}_enc"] = le.transform(df[col])
            else:
                df[f"{col}_enc"] = 0

    # ── Verificación de integridad: sin fuga ─────────────────
    # Ninguna feature debe ser igual al target de la misma fila.
    # sku_mean puede aproximarse si el SKU tiene una sola observación
    # en train, pero no es el target de val/test.
    leak_cols = []
    for col in df.columns:
        if col == target:
            continue
        if df[col].dtype in [np.float64, np.float32, np.int64, np.int32]:
            eq_pct = float((np.abs(df[col] - df[target]) < 1e-6).mean() * 100)
            if eq_pct > 50:
                leak_cols.append((col, eq_pct))
    if leak_cols:
        print(f"  ⚠ Posible fuga detectada: {leak_cols}")
    else:
        print(f"  ✓ Verificación anti-fuga: OK")

    return df, label_encoders


def get_feature_cols(df, cfg):
    base = [
        # Stats por SKU (de train)
        "sku_mean", "sku_std", "sku_median", "sku_min", "sku_max", "sku_count",
        # Stats por categoría (de train)
        "cat_mean", "cat_std", "cat_median",
        # Stats por fuente (de train)
        "src_mean", "src_std", "src_median",
        # Ratios
        "sku_vs_cat_ratio", "sku_vs_src_ratio", "sku_cv",
        # Temporales (del momento de scraping)
        "day_of_week", "day_of_month", "month", "is_weekend",
    ]
    enc = [c for c in df.columns if c.endswith("_enc")]
    return [c for c in base + enc if c in df.columns]


# ══════════════════════════════════════════════════════════════
# 4. MÉTRICAS
# ══════════════════════════════════════════════════════════════
def compute_metrics(preds, actuals, label=""):
    mask  = (actuals > 0) & np.isfinite(preds) & np.isfinite(actuals)
    p, a  = preds[mask], actuals[mask]
    mae   = float(np.mean(np.abs(p - a)))
    rmse  = float(np.sqrt(np.mean((p - a)**2)))
    mape  = float(np.mean(np.abs((p - a) / a)) * 100)
    wmape = float(np.sum(np.abs(p - a)) / np.sum(a) * 100)
    r2    = float(r2_score(a, p))

    print(f"\n  {'─'*45}")
    print(f"  MÉTRICAS {label} ({mask.sum():,} muestras)")
    print(f"  {'─'*45}")
    print(f"  MAE   : {mae:.4f}")
    print(f"  RMSE  : {rmse:.4f}")
    print(f"  MAPE  : {mape:.4f}%")
    print(f"  WMAPE : {wmape:.4f}%")
    print(f"  R2    : {r2:.6f}")
    print(f"\n  METAS TESIS (cross-seccional):")
    print(f"  WMAPE < 35% : {'✓ OK' if wmape < 35.0 else '✗ NO'} ({wmape:.4f}%)")
    print(f"  R2    > 0.50: {'✓ OK' if r2    > 0.50 else '✗ NO'} ({r2:.6f})")

    print(f"\n  POR RANGO DE PRECIO:")
    print(f"  {'Rango':<22} {'N':>7} {'MAPE':>8} {'WMAPE':>8} {'R2':>8}")
    print(f"  {'─'*55}")
    for rng_label, lo, hi in [
        ("<$150",       0,    150),
        ("$150-$500",   150,  500),
        ("$500-$1500",  500,  1500),
        ("$1500-$5000", 1500, 5000),
        (">$5000",      5000, 99999),
    ]:
        m = (a >= lo) & (a < hi)
        if m.sum() < 5:
            continue
        pp, aa = p[m], a[m]
        mp  = float(np.mean(np.abs((pp - aa) / aa)) * 100)
        wmp = float(np.sum(np.abs(pp - aa)) / np.sum(aa) * 100)
        rr  = float(r2_score(aa, pp)) if len(aa) > 1 else 0.0
        print(f"  {rng_label:<22} {m.sum():>7,} {mp:>7.2f}% {wmp:>7.2f}% {rr:>8.4f}")

    return {
        "mae"  : round(mae,   4),
        "rmse" : round(rmse,  4),
        "mape" : round(mape,  4),
        "wmape": round(wmape, 4),
        "r2"   : round(r2,    6),
        "n"    : int(mask.sum()),
    }


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  OE2 v6: LightGBM Cross-Seccional — Sin Lags")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("  Estimación de precio por perfil de producto")
    print("=" * 60)

    CFG["output_dir"].mkdir(parents=True, exist_ok=True)
    CFG["results_dir"].mkdir(parents=True, exist_ok=True)

    # ── 1. Cargar ────────────────────────────────────────────
    train_df, val_df, test_df, p_low, p_high = load_and_clean(CFG)

    # ── 2. Stats de train ────────────────────────────────────
    print("\n" + "="*60)
    print("  2. STATS DE TRAIN (sin fuga)")
    print("="*60)
    sku_stats, cat_stats, src_stats, global_median = \
        compute_train_stats(train_df, CFG)

    # ── 3. Features ──────────────────────────────────────────
    print("\n" + "="*60)
    print("  3. FEATURES CROSS-SECCIONALES")
    print("="*60)

    print("  Train...")
    train_feat, le = build_features(
        train_df, CFG, sku_stats, cat_stats, src_stats,
        global_median, fit=True,
    )
    print("  Val...")
    val_feat, _ = build_features(
        val_df, CFG, sku_stats, cat_stats, src_stats,
        global_median, label_encoders=le,
    )
    print("  Test...")
    test_feat, _ = build_features(
        test_df, CFG, sku_stats, cat_stats, src_stats,
        global_median, label_encoders=le,
    )

    feat_cols = get_feature_cols(train_feat, CFG)
    print(f"\n  Features ({len(feat_cols)}): {feat_cols}")

    X_train = train_feat[feat_cols].values.astype(np.float32)
    y_train = train_feat[CFG["target"]].values
    X_val   = val_feat[feat_cols].values.astype(np.float32)
    y_val   = val_feat[CFG["target"]].values
    X_test  = test_feat[feat_cols].values.astype(np.float32)
    y_test  = test_feat[CFG["target"]].values

    print(f"\n  X_train: {X_train.shape}")
    print(f"  X_val  : {X_val.shape}")
    print(f"  X_test : {X_test.shape}")

    # ── Baselines ────────────────────────────────────────────
    print("\n" + "="*60)
    print("  BASELINES")
    print("="*60)

    # Baseline 1: mediana global de train
    bl_global = np.full_like(y_test, global_median)
    mask_t    = (y_test > 0) & np.isfinite(y_test)
    wmape_bl_global = float(
        np.sum(np.abs(bl_global[mask_t] - y_test[mask_t])) /
        np.sum(y_test[mask_t]) * 100
    )
    r2_bl_global = float(r2_score(y_test[mask_t], bl_global[mask_t]))
    print(f"  Baseline mediana global  → WMAPE: {wmape_bl_global:.4f}%  R²: {r2_bl_global:.4f}")

    # Baseline 2: sku_mean de train por (sku, source)
    bl_sku = test_feat["sku_mean"].values
    wmape_bl_sku = float(
        np.sum(np.abs(bl_sku[mask_t] - y_test[mask_t])) /
        np.sum(y_test[mask_t]) * 100
    )
    r2_bl_sku = float(r2_score(y_test[mask_t], bl_sku[mask_t]))
    print(f"  Baseline sku_mean train  → WMAPE: {wmape_bl_sku:.4f}%  R²: {r2_bl_sku:.4f}")

    # ── 4. Entrenar ──────────────────────────────────────────
    print("\n" + "="*60)
    print("  4. ENTRENANDO LightGBM")
    print("="*60)

    dtrain = lgb.Dataset(X_train, label=y_train,
                         feature_name=feat_cols, free_raw_data=False)
    dval   = lgb.Dataset(X_val,   label=y_val,
                         feature_name=feat_cols, free_raw_data=False,
                         reference=dtrain)

    model = lgb.train(
        CFG["lgbm_params"],
        dtrain,
        num_boost_round = CFG["num_boost_round"],
        valid_sets      = [dtrain, dval],
        valid_names     = ["train", "val"],
        callbacks       = [
            lgb.early_stopping(CFG["early_stopping"], verbose=True),
            lgb.log_evaluation(period=100),
        ],
    )
    best_iter = model.best_iteration
    print(f"\n  Mejor iteración: {best_iter}")

    # ── 5. Evaluar ───────────────────────────────────────────
    print("\n" + "="*60)
    print("  5. EVALUACIÓN")
    print("="*60)

    preds_val  = np.clip(
        model.predict(X_val,  num_iteration=best_iter), p_low, p_high)
    preds_test = np.clip(
        model.predict(X_test, num_iteration=best_iter), p_low, p_high)

    metrics_val  = compute_metrics(preds_val,  y_val,  "VAL")
    metrics_test = compute_metrics(preds_test, y_test, "TEST")

    # ── 6. Feature importance ────────────────────────────────
    print("\n" + "="*60)
    print("  6. IMPORTANCIA DE FEATURES (top 10)")
    print("="*60)
    imp = pd.DataFrame({
        "feature"   : model.feature_name(),
        "importance": model.feature_importance(importance_type="gain"),
    }).sort_values("importance", ascending=False)
    for _, row in imp.head(10).iterrows():
        bar = "█" * int(row["importance"] / imp["importance"].max() * 30)
        print(f"  {row['feature']:<22} {bar} {row['importance']:,.0f}")

    # ── 7. Guardar ───────────────────────────────────────────
    model_path = CFG["output_dir"] / "lgbm_pe2_v6.txt"
    model.save_model(str(model_path))

    # Guardar predicciones de test para OE3/OE6
    test_preds_df = test_feat[CFG["group_ids"] + ["price_date", CFG["target"]]].copy()
    test_preds_df["pred"] = preds_test
    test_preds_df.to_csv(
        CFG["results_dir"] / "test_predictions_v6.csv", index=False)

    results = {
        "model"  : "LightGBM",
        "version": "v6",
        "oe"     : "OE2",
        "timestamp": datetime.now().isoformat(),
        "diseño": {
            "tipo": "cross-seccional",
            "sin_lags": True,
            "justificacion": (
                "Gap mediano train→test ~73 días. Con ese gap, lag_1 "
                "colapsa a sku_mean (mediana de train), equivalente al "
                "baseline. Modelo cross-seccional estima precio por "
                "perfil de producto sin información temporal del target."
            ),
            "split": {
                "train": "9 fechas, 12–22 jul 2026",
                "val"  : "2 fechas, 24–25 jul 2026, gap=2d",
                "test" : "2 fechas, 5 ago + 3 oct 2026, gap=14–73d",
            },
        },
        "config": {
            "num_boost_round": CFG["num_boost_round"],
            "best_iteration" : best_iter,
            "features"       : feat_cols,
            "n_features"     : len(feat_cols),
            "clipping"       : [round(p_low, 2), round(p_high, 2)],
            **{k: v for k, v in CFG["lgbm_params"].items()
               if k in ["objective", "learning_rate", "num_leaves"]},
        },
        "baselines": {
            "mediana_global_train": {
                "test_wmape": round(wmape_bl_global, 4),
                "test_r2"   : round(r2_bl_global,   4),
            },
            "sku_mean_train": {
                "test_wmape": round(wmape_bl_sku, 4),
                "test_r2"   : round(r2_bl_sku,   4),
            },
        },
        "metrics_val" : metrics_val,
        "metrics_test": metrics_test,
        "metas_tesis" : {
            "descripcion"   : "Cross-seccional, estimación por perfil",
            "wmape_lt_35pct": metrics_test["wmape"] < 35.0,
            "r2_gt_050"     : metrics_test["r2"]    > 0.50,
            "supera_baseline_sku_mean": (
                metrics_test["wmape"] < wmape_bl_sku
            ),
        },
        "checkpoint"  : str(model_path),
        "predictions" : "results/test_predictions_v6.csv",
    }

    out = CFG["results_dir"] / "pe2_lgbm_metrics.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("  OE2 v6 COMPLETADO")
    print(f"  VAL  WMAPE: {metrics_val['wmape']:.4f}%  R²: {metrics_val['r2']:.6f}")
    print(f"  TEST WMAPE: {metrics_test['wmape']:.4f}%  R²: {metrics_test['r2']:.6f}")
    print(f"  Baseline sku_mean WMAPE: {wmape_bl_sku:.4f}%")
    print(f"  Supera baseline : {'✓ SÍ' if metrics_test['wmape'] < wmape_bl_sku else '✗ NO'}")
    print(f"  Meta WMAPE<35%  : {'✓ OK' if metrics_test['wmape'] < 35.0 else '✗ NO'}")
    print(f"  Meta R²>0.50    : {'✓ OK' if metrics_test['r2']    > 0.50 else '✗ NO'}")
    print(f"  Modelo : {model_path}")
    print(f"  JSON   : {out}")
    print("=" * 60)