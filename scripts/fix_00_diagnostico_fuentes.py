"""
fix_00_diagnostico_fuentes.py
Diagnóstico rápido: distribución de fuentes por período temporal.
Identifica si los datos de importación/ebay están concentrados en TEST.
"""
import pandas as pd
import json
from pathlib import Path

FEATURES_DIR = Path("data/features_temporal")
RESULTS_DIR  = Path("results")

print("=" * 60)
print("DIAGNÓSTICO DE FUENTES POR SPLIT")
print("=" * 60)

report = {}

for split in ["train", "val", "test"]:
    path = FEATURES_DIR / f"{split}_temporal.parquet"
    df = pd.read_parquet(path, columns=['source', 'price_pen', 'scraped_at'])
    
    # Distribución de fuentes
    src_dist = df['source'].value_counts()
    
    # Rango temporal
    df['ts'] = pd.to_datetime(df['scraped_at'], utc=True, errors='coerce')
    ts_min = df['ts'].min()
    ts_max = df['ts'].max()
    
    # Precio promedio por fuente
    price_by_src = df.groupby('source')['price_pen'].agg(['median', 'mean', 'count'])
    
    print(f"\n[{split.upper()}] {len(df):,} filas | {ts_min.date()} → {ts_max.date()}")
    print(f"  Fuentes:")
    for src, cnt in src_dist.items():
        med = price_by_src.loc[src, 'median'] if src in price_by_src.index else 0
        print(f"    {src:<30} {cnt:>8,} filas  |  mediana S/{med:,.0f}")
    
    report[split] = {
        "n_rows": int(len(df)),
        "date_range": [str(ts_min.date()), str(ts_max.date())],
        "sources": src_dist.to_dict(),
        "price_by_source": {
            src: {
                "median": float(row['median']),
                "mean":   float(row['mean']),
                "count":  int(row['count'])
            }
            for src, row in price_by_src.iterrows()
        }
    }

# Guardar
with open(RESULTS_DIR / "diagnostico_fuentes.json", "w") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

print("\n" + "=" * 60)
print("DIAGNÓSTICO DE MONEDA (price_pen por fuente)")
print("=" * 60)

# Cargar todo el test para ver si hay mezcla USD/PEN
df_test = pd.read_parquet(FEATURES_DIR / "test_temporal.parquet",
                           columns=['source', 'price_pen', 'price_usd'])

print("\nMediana de price_pen por fuente en TEST:")
print(df_test.groupby('source')['price_pen'].median().sort_values())

if 'price_usd' in df_test.columns:
    print("\nMediana de price_usd por fuente en TEST:")
    print(df_test.groupby('source')['price_usd'].median().sort_values())

print(f"\n✅ Reporte: results/diagnostico_fuentes.json")
print("\n🎯 Revisar:")
print("  1. ¿Las fuentes 'importacion'/'ebay' tienen filas en TRAIN?")
print("  2. ¿price_pen de importacion es ~3.75x mayor que price_usd?")
print("     Si no → hay mezcla de monedas")