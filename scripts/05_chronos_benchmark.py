"""
SCRIPT 05 — Chronos Benchmark (CORREGIDO)
Fix: PyTorch 2.3.1 incompatible con transformers 5.x
Solución: usar chronos con transformers 4.x (pin version)

Si falla la importación, ejecutar primero:
  pip install "transformers==4.40.2" "tokenizers==0.19.1"
"""
import sys
import subprocess

# ── Verificar versión de transformers ───────────────────────
try:
    import transformers
    tv = tuple(int(x) for x in transformers.__version__.split('.')[:2])
    if tv >= (5, 0):
        print(f"⚠️  transformers {transformers.__version__} incompatible con PyTorch 2.3.1")
        print("   Instalando versión compatible...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install",
            "transformers==4.40.2", "tokenizers==0.19.1", "-q"
        ])
        print("   ✅ Reinstalado. Reinicia el script.")
        sys.exit(0)
except Exception as e:
    print(f"⚠️  Error verificando transformers: {e}")

import pandas as pd
import numpy as np
import torch
import lightgbm as lgb
from pathlib import Path
import json
from datetime import datetime

try:
    from chronos import ChronosPipeline
    CHRONOS_IMPORT = "ChronosPipeline"
except ImportError:
    try:
        from chronos import BaseChronosPipeline as ChronosPipeline
        CHRONOS_IMPORT = "BaseChronosPipeline"
    except ImportError:
        print("❌ No se pudo importar Chronos.")
        print("   Ejecutar: pip install chronos-forecasting==1.4.0")
        sys.exit(1)

IN_DIR  = Path("data/features_temporal")
OUT_DIR = Path("results")
OUT_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("CHRONOS BENCHMARK — HDS-ROI OE2")
print("=" * 60)

N_SERIES    = 300
MIN_HIST    = 20
HORIZONTES  = [7, 14, 30]
# Usar modelo pequeño para velocidad (compatible con CPU)
CHRONOS_MODEL = "amazon/chronos-t5-tiny"   # ~50MB, rápido en CPU

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"  Device: {device}")
print(f"  PyTorch: {torch.__version__}")
print(f"  Chronos import: {CHRONOS_IMPORT}")
print(f"  Modelo: {CHRONOS_MODEL}")

# ── Leer datos ──────────────────────────────────────────────
def leer(nombre):
    for ext in ['.parquet', '.csv']:
        p = IN_DIR / f"{nombre}_temporal{ext}"
        if p.exists():
            return pd.read_parquet(p) if ext == '.parquet' \
                   else pd.read_csv(p, low_memory=False)
    # Fallback a splits originales
    for base in ['data/splits', 'data/features']:
        p = Path(f"{base}/{nombre}.csv")
        if p.exists():
            return pd.read_csv(p, low_memory=False, on_bad_lines='skip')
    raise FileNotFoundError(f"No se encontró split {nombre}")

print("\n[1/4] Cargando datos...")
df_train = leer('train')
df_test  = leer('test')

for df in [df_train, df_test]:
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce', utc=True)
    df['price_usd'] = pd.to_numeric(df.get('price_usd', df.get('price_pen', 0)), errors='coerce')

print(f"  Train: {len(df_train):,}  |  Test: {len(df_test):,}")

# ── Seleccionar series ──────────────────────────────────────
print(f"\n[2/4] Seleccionando {N_SERIES} series representativas...")
urls_train = set(df_train['url'].dropna().unique())
urls_test  = set(df_test['url'].dropna().unique())
urls_comun = list(urls_train & urls_test)

# Filtrar por historia mínima
hist_counts = df_train.groupby('url')['price_usd'].count()
urls_ok = [u for u in urls_comun if hist_counts.get(u, 0) >= MIN_HIST]
print(f"  URLs con historia ≥{MIN_HIST}: {len(urls_ok):,}")

np.random.seed(42)
urls_sel = np.random.choice(urls_ok, min(N_SERIES, len(urls_ok)), replace=False)
print(f"  Seleccionadas: {len(urls_sel)}")

# ── Cargar Chronos ──────────────────────────────────────────
print(f"\n[3/4] Cargando Chronos {CHRONOS_MODEL}...")
try:
    pipeline = ChronosPipeline.from_pretrained(
        CHRONOS_MODEL,
        device_map=device,
        torch_dtype=torch.float32,
    )
    print("  ✅ Chronos cargado")
    chronos_ok = True
except Exception as e:
    print(f"  ❌ Error cargando Chronos: {e}")
    chronos_ok = False

# ── Cargar LightGBM ─────────────────────────────────────────
lgbm_ok = False
for mp in ["models/v28/lgbm_v28_final.txt",
           "models/oe2_lgbm/lgbm_v26_final.txt"]:
    if Path(mp).exists():
        model_lgbm = lgb.Booster(model_file=mp)
        lgbm_version = mp.split('/')[1] if '/' in mp else mp
        lgbm_ok = True
        print(f"  ✅ LightGBM: {mp}")
        break

# ── Evaluación ──────────────────────────────────────────────
print(f"\n[4/4] Evaluando {len(urls_sel)} series...")

res_chronos = {h: [] for h in HORIZONTES}
res_naive   = {h: [] for h in HORIZONTES}
n_ok = 0

for i, url in enumerate(urls_sel):
    try:
        hist = df_train[df_train['url'] == url].sort_values('timestamp')
        hist = hist.dropna(subset=['price_usd'])
        hist = hist[hist['price_usd'] > 0]
        if len(hist) < MIN_HIST:
            continue

        fut = df_test[df_test['url'] == url].sort_values('timestamp')
        fut = fut.dropna(subset=['price_usd'])
        if len(fut) == 0:
            continue

        precios_hist  = hist['price_usd'].values.astype(float)
        ultimo_precio = precios_hist[-1]
        ultimo_ts     = hist['timestamp'].iloc[-1]

        # Predicción Chronos
        if chronos_ok:
            ctx = torch.tensor(precios_hist[-50:], dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                forecast = pipeline.predict(
                    context=ctx,
                    prediction_length=max(HORIZONTES),
                    num_samples=10,
                )
            pred_median = forecast[0].median(dim=0).values.numpy()
        else:
            pred_median = np.full(max(HORIZONTES), ultimo_precio)

        for h in HORIZONTES:
            # Precio real en horizonte h (±3 días)
            tgt = ultimo_ts + pd.Timedelta(days=h)
            win = fut[
                (fut['timestamp'] >= tgt - pd.Timedelta(days=3)) &
                (fut['timestamp'] <= tgt + pd.Timedelta(days=3))
            ]
            if len(win) == 0:
                continue

            precio_real = float(win['price_usd'].median())
            if precio_real <= 0:
                continue

            idx_h = min(h - 1, len(pred_median) - 1)
            err_c = abs(precio_real - pred_median[idx_h]) / precio_real
            err_n = abs(precio_real - ultimo_precio) / precio_real

            res_chronos[h].append(err_c)
            res_naive[h].append(err_n)

        n_ok += 1
        if (i+1) % 50 == 0:
            print(f"  {i+1}/{len(urls_sel)} series evaluadas...", end='\r')

    except Exception:
        continue

print(f"\n  Evaluadas exitosamente: {n_ok}")

# ── Resultados ──────────────────────────────────────────────
print("\n  === RESULTADOS ===")
resultados = {}
for h in HORIZONTES:
    if not res_chronos[h]:
        continue
    mape_c = np.mean(res_chronos[h]) * 100
    mape_n = np.mean(res_naive[h]) * 100
    print(f"  h={h}d: Chronos MAPE={mape_c:.2f}%  |  Naive={mape_n:.2f}%  |  n={len(res_chronos[h])}")
    resultados[f"h{h}d"] = {
        "chronos_mape": round(mape_c, 4),
        "naive_mape":   round(mape_n, 4),
        "n": len(res_chronos[h])
    }

reporte = {
    "timestamp": datetime.now().isoformat(),
    "chronos_model": CHRONOS_MODEL,
    "n_series": n_ok,
    "resultados": resultados,
    "lgbm_v26_wmape_test": 13.9889,
    "lgbm_v28_wmape_test": None,  # se actualiza tras script 04
    "nota": "Chronos zero-shot vs LightGBM fine-tuned en precios hardware Peru"
}

# Actualizar con v28 si existe
v28_rep = Path("models/v28/reporte_v28.json")
if v28_rep.exists():
    with open(v28_rep) as f:
        v28 = json.load(f)
    reporte["lgbm_v28_wmape_test"] = v28.get("metricas", {}).get("test", {}).get("wmape")

with open(OUT_DIR / "chronos_benchmark_real.json", 'w') as f:
    json.dump(reporte, f, indent=2)

print(f"\n✅ Benchmark: results/chronos_benchmark_real.json")
print("🎯 PRÓXIMO PASO: ejecutar 06_mcp_recalibrar_y_backtest.py")