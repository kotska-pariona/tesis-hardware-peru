"""
pe2_lgbm_v7.py — OE2: LightGBM cross-seccional con perfil de producto
======================================================================
Versión 7 (fix) — corrige typo 'cfg→CFG' y excluye sku_* del feature
set para forzar generalización via group_key/hw_type/condition.

PROBLEMA IDENTIFICADO EN v7 ORIGINAL:
  - sku_mean domina importancia (>80% del gain)
  - Early stopping en iter 232: modelo aprende solo sku_* en val
  - val tiene gap=2d → sku_mean perfecta en val pero no en test
  - Features de group_key/hw_type nunca se activan
  - gkcond_mean baseline (49.82%) supera al modelo (42.18%)

DECISIÓN:
  Excluir sku_mean/median/min/max/std/count del feature set.
  El modelo debe aprender de group_key, hw_type, brand, condition.
  sku_* se mantienen como baselines documentados pero no como features.
  Esto es honesto: en producción, un SKU nuevo no tiene sku_mean.

FEATURES ACTIVAS (cross-seccionales por perfil):
  - group_key stats: gk_mean, gk_std, gk_median, gk_min, gk_max, gk_count
  - hw_type stats: hwt_mean, hwt_std, hwt_median
  - brand_norm stats: brand_mean, brand_std, brand_median
  - source_rol stats: rol_mean, rol_median
  - condition_norm stats: cond_mean, cond_median
  - hw_type × condition: hwtcond_mean, hwtcond_median
  - group_key × condition: gkcond_mean, gkcond_median
  - Ratios: gk_vs_hwt_ratio, gk_vs_brand_ratio, gk_cv, cond_discount
  - Temporales: day_of_week, day_of_month, month, is_weekend
  - Encoders: hw_type_enc, brand_norm_enc, source_enc,
              source_rol_enc, condition_norm_enc, group_key_enc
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
# NORMALIZACIÓN DE CONDITION
# ══════════════════════════════════════════════════════════════
CONDITION_MAP = {
    "new": "new", "brand new": "new", "nuovo": "new",
    "neu": "new", "neuf": "new",
    "neu: sonstige (siehe artikelbeschreibung)": "new",
    "opened – never used": "new", "aperto - mai usato": "new",
    "used": "used", "gebraucht": "used", "usato": "used",
    "d'occasion": "used", "als ersatzteil / defekt": "used",
    "per parti di ricambio o non funzionante": "used",
    "for parts or not working": "used",
    "open box": "refurbished",
    "excellent - refurbished": "refurbished",
    "certified - refurbished": "refurbished",
    "very good - refurbished": "refurbished",
    "good - refurbished": "refurbished",
    "certified refurbished": "refurbished",
    "sehr gut - refurbished": "refurbished",
    "hervorragend - refurbished": "refurbished",
    "eccellente - ricondizionato": "refurbished",
    "vom verkäufer generalüberholt": "refurbished",
    "unknown": "unknown",
}

def normalize_condition(series):
    return (
        series.fillna("unknown")
        .str.lower().str.strip()
        .map(CONDITION_MAP)
        .fillna("unknown")
    )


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
        for col in cfg["group_ids"] + ["source", "hw_type", "brand_norm",
                                        "model_norm", "group_key", "source_rol"]:
            if col in df.columns:
                df[col] = df[col].fillna("unknown").astype(str).str.strip()
        if "condition" in df.columns:
            df["condition_norm"] = normalize_condition(df["condition"])
        else:
            df["condition_norm"] = "unknown"
        p = df[cfg["target"]]
        print(f"  {split}: {len(df):,} filas | "
              f"min={p.min():.2f} | med={p.median():.2f} | max={p.max():.2f}")
        cleaned[split] = df

    return cleaned["train"], cleaned["val"], cleaned["test"], p_low, p_high


# ══════════════════════════════════════════════════════════════
# 2. STATS DE TRAIN
# ══════════════════════════════════════════════════════════════
def compute_train_stats(train_df, cfg):
    target = cfg["target"]

    def agg(df, by, prefix):
        s = (df.groupby(by)[target]
             .agg(**{f"{prefix}_mean":"mean", f"{prefix}_std":"std",
                     f"{prefix}_median":"median", f"{prefix}_min":"min",
                     f"{prefix}_max":"max", f"{prefix}_count":"count"})
             .reset_index())
        s[f"{prefix}_std"] = s[f"{prefix}_std"].fillna(0.0)
        return s

    sku_stats   = agg(train_df, cfg["group_ids"],              "sku")
    gk_stats    = agg(train_df, "group_key",                   "gk")
    hwt_stats   = agg(train_df, "hw_type",                     "hwt")
    brand_stats = agg(train_df, "brand_norm",                  "brand")
    rol_stats   = agg(train_df, "source_rol",                  "rol")
    cond_stats  = agg(train_df, "condition_norm",              "cond")
    hwtcond     = agg(train_df, ["hw_type","condition_norm"],  "hwtcond")
    gkcond      = agg(train_df, ["group_key","condition_norm"],"gkcond")

    global_median = float(train_df[target].median())

    print(f"  group_key únicos  : {len(gk_stats):,}")
    print(f"  hw_type únicos    : {len(hwt_stats):,}")
    print(f"  brand_norm únicos : {len(brand_stats):,}")
    print(f"  Mediana global    : {global_median:.2f}")

    return {"sku": sku_stats, "gk": gk_stats, "hwt": hwt_stats,
            "brand": brand_stats, "rol": rol_stats, "cond": cond_stats,
            "hwtcond": hwtcond, "gkcond": gkcond,
            "global_median": global_median}


# ══════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════
def build_features(df, cfg, stats, label_encoders=None, fit=False):
    df     = df.copy()
    target = cfg["target"]
    gm     = stats["global_median"]
    eps    = 1e-6

    # Temporales
    df["day_of_week"]  = df["price_date"].dt.dayofweek
    df["day_of_month"] = df["price_date"].dt.day
    df["month"]        = df["price_date"].dt.month
    df["is_weekend"]   = (df["day_of_week"] >= 5).astype(int)

    # sku_stats: se calculan pero NO van al feature set
    # Se usan solo para baselines y diagnóstico
    df = df.merge(stats["sku"], on=cfg["group_ids"], how="left")
    for c in ["sku_mean","sku_median","sku_min","sku_max"]:
        df[c] = df[c].fillna(gm)
    df["sku_std"]   = df["sku_std"].fillna(0.0)
    df["sku_count"] = df["sku_count"].fillna(0.0)

    # group_key stats
    df = df.merge(stats["gk"], on="group_key", how="left")
    for c in ["gk_mean","gk_median","gk_min","gk_max"]:
        df[c] = df[c].fillna(gm)
    df["gk_std"]   = df["gk_std"].fillna(0.0)
    df["gk_count"] = df["gk_count"].fillna(0.0)

    # hw_type stats (100% cobertura)
    df = df.merge(stats["hwt"], on="hw_type", how="left")
    for c in ["hwt_mean","hwt_median","hwt_min","hwt_max"]:
        df[c] = df[c].fillna(gm)
    df["hwt_std"]   = df["hwt_std"].fillna(0.0)
    df["hwt_count"] = df["hwt_count"].fillna(0.0)

    # brand_norm stats
    df = df.merge(stats["brand"], on="brand_norm", how="left")
    for c in ["brand_mean","brand_median"]:
        df[c] = df[c].fillna(gm)
    df["brand_std"] = df["brand_std"].fillna(0.0)

    # source_rol stats
    df = df.merge(stats["rol"], on="source_rol", how="left")
    for c in ["rol_mean","rol_median"]:
        df[c] = df[c].fillna(gm)
    df["rol_std"] = df["rol_std"].fillna(0.0)

    # condition_norm stats
    df = df.merge(stats["cond"], on="condition_norm", how="left")
    for c in ["cond_mean","cond_median"]:
        df[c] = df[c].fillna(gm)
    df["cond_std"] = df["cond_std"].fillna(0.0)

    # hw_type × condition
    df = df.merge(stats["hwtcond"], on=["hw_type","condition_norm"], how="left")
    for c in ["hwtcond_mean","hwtcond_median"]:
        df[c] = df[c].fillna(df["hwt_mean"])
    df["hwtcond_std"] = df["hwtcond_std"].fillna(0.0)

    # group_key × condition
    df = df.merge(stats["gkcond"], on=["group_key","condition_norm"], how="left")
    for c in ["gkcond_mean","gkcond_median"]:
        df[c] = df[c].fillna(df["gk_mean"])
    df["gkcond_std"] = df["gkcond_std"].fillna(0.0)

    # Ratios
    df["gk_vs_hwt_ratio"]   = df["gk_mean"]  / (df["hwt_mean"]   + eps)
    df["gk_vs_brand_ratio"] = df["gk_mean"]  / (df["brand_mean"] + eps)
    df["gk_cv"]             = df["gk_std"]   / (df["gk_mean"]    + eps)
    df["cond_discount"]     = df["gkcond_mean"] / (df["gk_mean"] + eps)

    # Encoders
    cat_cols = ["hw_type", "brand_norm", "source", "source_rol",
                "condition_norm", "group_key"]
    if label_encoders is None:
        label_encoders = {}
    for col in cat_cols:
        if col not in df.columns:
            continue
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

    return df, label_encoders


def get_feature_cols(df):
    """
    EXCLUYE sku_mean/median/min/max/std/count del feature set.
    Estas features dominan en val (gap=2d) pero no generalizan a test.
    Se mantienen en el DataFrame solo para baselines y diagnóstico.
    """
    base = [
        # group_key (brand+model, cross-source)
        "gk_mean", "gk_std", "gk_median", "gk_min", "gk_max", "gk_count",
        # hw_type (100% cobertura)
        "hwt_mean", "hwt_std", "hwt_median",
        # brand_norm
        "brand_mean", "brand_std", "brand_median",
        # source_rol
        "rol_mean", "rol_median",
        # condition_norm
        "cond_mean", "cond_median",
        # hw_type × condition
        "hwtcond_mean", "hwtcond_median",
        # group_key × condition  ← feature más específica permitida
        "gkcond_mean", "gkcond_median",
        # Ratios
        "gk_vs_hwt_ratio", "gk_vs_brand_ratio", "gk_cv", "cond_discount",
        # Temporales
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

    return {"mae":round(mae,4), "rmse":round(rmse,4),
            "mape":round(mape,4), "wmape":round(wmape,4),
            "r2":round(r2,6), "n":int(mask.sum())}


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  OE2 v7 (fix): LightGBM — Perfil Producto sin sku_stats")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    CFG["output_dir"].mkdir(parents=True, exist_ok=True)
    CFG["results_dir"].mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df, p_low, p_high = load_and_clean(CFG)

    print("\n" + "="*60)
    print("  2. STATS DE TRAIN")
    print("="*60)
    stats = compute_train_stats(train_df, CFG)
    gm    = stats["global_median"]

    print("\n" + "="*60)
    print("  3. FEATURES (sin sku_*)")
    print("="*60)
    train_feat, le = build_features(train_df, CFG, stats, fit=True)
    val_feat,   _  = build_features(val_df,   CFG, stats, label_encoders=le)
    test_feat,  _  = build_features(test_df,  CFG, stats, label_encoders=le)

    feat_cols = get_feature_cols(train_feat)
    print(f"  Features ({len(feat_cols)}): {feat_cols}")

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
    mask_t = (y_test > 0) & np.isfinite(y_test)

    def wmape_r2(preds, actuals, mask):
        w = float(np.sum(np.abs(preds[mask]-actuals[mask]))/np.sum(actuals[mask])*100)
        r = float(r2_score(actuals[mask], preds[mask]))
        return w, r

    wg, rg = wmape_r2(np.full_like(y_test, gm), y_test, mask_t)
    ws, rs = wmape_r2(test_feat["sku_mean"].values,   y_test, mask_t)
    wk, rk = wmape_r2(test_feat["gk_mean"].values,    y_test, mask_t)
    wkc,rkc= wmape_r2(test_feat["gkcond_mean"].values,y_test, mask_t)
    print(f"  Mediana global   → WMAPE: {wg:.4f}%  R²: {rg:.4f}")
    print(f"  sku_mean         → WMAPE: {ws:.4f}%  R²: {rs:.4f}")
    print(f"  gk_mean          → WMAPE: {wk:.4f}%  R²: {rk:.4f}")
    print(f"  gkcond_mean      → WMAPE: {wkc:.4f}%  R²: {rkc:.4f}")

    # ── Entrenar ─────────────────────────────────────────────
    print("\n" + "="*60)
    print("  4. ENTRENANDO LightGBM")
    print("="*60)
    dtrain = lgb.Dataset(X_train, label=y_train,
                         feature_name=feat_cols, free_raw_data=False)
    dval   = lgb.Dataset(X_val, label=y_val,
                         feature_name=feat_cols, free_raw_data=False,
                         reference=dtrain)
    model = lgb.train(
        CFG["lgbm_params"], dtrain,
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

    # ── Evaluar ──────────────────────────────────────────────
    print("\n" + "="*60)
    print("  5. EVALUACIÓN")
    print("="*60)
    preds_val  = np.clip(model.predict(X_val,  num_iteration=best_iter), p_low, p_high)
    preds_test = np.clip(model.predict(X_test, num_iteration=best_iter), p_low, p_high)

    metrics_val  = compute_metrics(preds_val,  y_val,  "VAL")
    metrics_test = compute_metrics(preds_test, y_test, "TEST")

    # Análisis ripley_pe
    print(f"\n  ANÁLISIS ripley_pe:")
    rip_mask = (test_df["source"] == "ripley_pe").values
    if rip_mask.sum() > 0:
        rip_w, rip_r = wmape_r2(preds_test, y_test,
                                 rip_mask & (y_test > 0))
        print(f"  ripley_pe N={rip_mask.sum():,} | WMAPE: {rip_w:.2f}% | R²: {rip_r:.4f}")

    # ── Feature importance ───────────────────────────────────
    print("\n" + "="*60)
    print("  6. IMPORTANCIA DE FEATURES (top 15)")
    print("="*60)
    imp = pd.DataFrame({
        "feature"   : model.feature_name(),
        "importance": model.feature_importance(importance_type="gain"),
    }).sort_values("importance", ascending=False)
    for _, row in imp.head(15).iterrows():
        bar = "█" * int(row["importance"] / imp["importance"].max() * 30)
        print(f"  {row['feature']:<26} {bar} {row['importance']:,.0f}")

    # ── Guardar ──────────────────────────────────────────────
    model_path = CFG["output_dir"] / "lgbm_pe2_v7.txt"
    model.save_model(str(model_path))

    out_preds = CFG["results_dir"] / "test_predictions_v7.csv"
    pred_df = test_feat[
        CFG["group_ids"] + ["price_date", "group_key",
                             "hw_type", "condition_norm",
                             CFG["target"]]
    ].copy()
    pred_df["pred"] = preds_test
    pred_df.to_csv(out_preds, index=False)

    results = {
        "model": "LightGBM", "version": "v7_fix", "oe": "OE2",
        "timestamp": datetime.now().isoformat(),
        "diseño": {
            "tipo": "cross-seccional sin sku_stats en features",
            "sin_lags": True,
            "sin_sku_stats_en_features": True,
            "justificacion_exclusion_sku": (
                "sku_mean domina val (gap=2d) pero no generaliza a test "
                "(gap=14-73d). Excluida para forzar aprendizaje via "
                "group_key/hw_type/condition que generalizan a sources nuevas."
            ),
        },
        "baselines": {
            "mediana_global": {"wmape": round(wg,4),  "r2": round(rg,4)},
            "sku_mean"      : {"wmape": round(ws,4),  "r2": round(rs,4)},
            "gk_mean"       : {"wmape": round(wk,4),  "r2": round(rk,4)},
            "gkcond_mean"   : {"wmape": round(wkc,4), "r2": round(rkc,4)},
        },
        "config": {
            "num_boost_round": CFG["num_boost_round"],
            "best_iteration" : best_iter,
            "features"       : feat_cols,
            "n_features"     : len(feat_cols),
            "clipping"       : [round(p_low,2), round(p_high,2)],
            **{k: v for k, v in CFG["lgbm_params"].items()
               if k in ["objective","learning_rate","num_leaves"]},
        },
        "metrics_val" : metrics_val,
        "metrics_test": metrics_test,
        "metas_tesis" : {
            "wmape_lt_35pct"          : metrics_test["wmape"] < 35.0,
            "r2_gt_050"               : metrics_test["r2"]    > 0.50,
            "supera_gkcond_baseline"  : metrics_test["wmape"] < wkc,
            "supera_sku_mean_baseline": metrics_test["wmape"] < ws,
        },
        "checkpoint" : str(model_path),
        "predictions": str(out_preds),
    }
    out = CFG["results_dir"] / "pe2_lgbm_metrics.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("  OE2 v7 (fix) COMPLETADO")
    print(f"  VAL  WMAPE: {metrics_val['wmape']:.4f}%   R²: {metrics_val['r2']:.6f}")
    print(f"  TEST WMAPE: {metrics_test['wmape']:.4f}%  R²: {metrics_test['r2']:.6f}")
    print(f"  Baseline gkcond_mean: {wkc:.4f}%")
    print(f"  Supera gkcond_mean: {'✓ SÍ' if metrics_test['wmape'] < wkc else '✗ NO'}")
    print(f"  Meta WMAPE<35%    : {'✓ OK' if metrics_test['wmape'] < 35.0 else '✗ NO'}")
    print(f"  Meta R²>0.50      : {'✓ OK' if metrics_test['r2']    > 0.50 else '✗ NO'}")
    print(f"  Modelo : {model_path}")
    print(f"  JSON   : {out}")
    print("=" * 60)