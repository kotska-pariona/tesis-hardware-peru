"""
fix_09_filtrar_producto_tipo.py

Problema: el matching compra↔venta mezcla:
  - CPU sola (compra en eBay/Amazon) 
  - PC completa ensamblada (venta en Falabella)

Solución:
  1. Detectar si el producto es "componente solo" vs "sistema completo"
  2. Para el matching ROI, exigir que AMBOS lados sean el mismo tipo
  3. Añadir flag `es_sistema_completo` como feature y filtro

Criterios de "sistema completo":
  - Título contiene: "pc ", "desktop", "computadora", "equipo", 
    "torre", "all in one", "laptop" (para CPUs), "notebook"
  - Y además contiene specs de múltiples componentes:
    RAM + SSD/HDD + (GPU o pantalla)
"""

import pandas as pd
import numpy as np
import json
import re
from pathlib import Path
from datetime import datetime

RESULTS_DIR = Path("results")

print("=" * 60)
print("FIX: FILTRO PRODUCTO TIPO — HDS-ROI")
print("=" * 60)

# ─────────────────────────────────────────────
# DETECTOR DE SISTEMA COMPLETO
# ─────────────────────────────────────────────

# Palabras que indican sistema completo
SISTEMA_KW = [
    "pc ", " pc,", "desktop pc", "gaming pc", "computadora",
    "equipo de computo", "torre ", "all in one", "aio ",
    "workstation", "mini pc", "nuc ", "sistema completo",
    "pc gamer", "pc gaming",
]

# Palabras que indican múltiples componentes en un solo producto
MULTI_COMPONENT_KW = [
    # Combinaciones típicas de PC completa
    ("gb ram", "ssd"),
    ("gb ram", "hdd"),
    ("gb ddr", "ssd"),
    ("gb ddr", "hdd"),
    ("core i", "rtx"),
    ("core i", "gtx"),
    ("ryzen", "rtx"),
    ("ryzen", "gtx"),
    ("core i", "monitor"),
    ("ryzen", "monitor"),
    ("core i", '24"'),
    ("core i", '27"'),
    ("ryzen", '24"'),
]

# Palabras que indican componente individual (no sistema)
COMPONENTE_KW = [
    "processor only", "cpu only", "boxed processor",
    "tray processor", "oem processor",
    "desktop processor",  # Intel usa esto para CPUs solas
    "gaming desktop processor",  # Intel marketing para CPU
]

def es_sistema_completo(title: str) -> bool:
    """
    Retorna True si el título indica un sistema completo (PC ensamblada).
    """
    t = str(title).lower()
    
    # Primero verificar si es explícitamente un componente
    for kw in COMPONENTE_KW:
        if kw in t:
            return False
    
    # Verificar palabras de sistema completo
    for kw in SISTEMA_KW:
        if kw in t:
            return True
    
    # Verificar combinaciones de múltiples componentes
    for kw1, kw2 in MULTI_COMPONENT_KW:
        if kw1 in t and kw2 in t:
            return True
    
    return False

def tipo_producto(title: str) -> str:
    """Clasifica el producto como 'componente' o 'sistema'."""
    if es_sistema_completo(title):
        return "sistema"
    return "componente"

# ─────────────────────────────────────────────
# APLICAR AL ROI CLEAN
# ─────────────────────────────────────────────

roi = pd.read_parquet(RESULTS_DIR / "roi_por_sku_v32_clean.parquet")
print(f"\nSKUs en ROI clean: {len(roi)}")

# Cargar datos de TEST para verificar títulos
print("\nCargando datos TEST para verificar títulos...")
df_test = pd.read_parquet(
    Path("data/features_v2") / "test_fe.parquet",
    columns=['title', 'source', 'price_pen', 'price_usd']
)

# Añadir hw_cat y sku_key al test
# (re-usar la lógica de extracción)
import sys
sys.path.insert(0, str(Path("scripts")))

# Función inline para no depender de imports externos
BRANDS_MAP_SIMPLE = {
    "nvidia": "NVIDIA", "rtx ": "NVIDIA", "gtx ": "NVIDIA",
    "amd": "AMD", "radeon": "AMD", "ryzen": "AMD",
    "intel": "Intel", "core i": "Intel",
    "msi": "MSI", "asus": "ASUS", "gigabyte": "GIGABYTE",
    "kingston": "Kingston", "corsair": "Corsair", "crucial": "Crucial",
    "samsung": "Samsung", "wd ": "WD", "seagate": "Seagate",
    "lenovo": "Lenovo", "hp ": "HP", "dell": "Dell",
    "lg ": "LG",
}

# Verificar cada SKU del ROI
print("\nVerificando tipo de producto por SKU...")

sku_analysis = []

for _, row in roi.iterrows():
    sku = row['sku_key']
    hw_cat = row['hw_cat']
    
    # Buscar títulos de compra (fuentes internacionales)
    sources_intl = ['aliexpress', 'ebay_usa', 'amazon_usa', 'newegg_usa', 'newegg']
    sources_local = ['falabella_pe', 'falabella', 'coolbox_pe', 
                     'hiraoka_pe', 'ripley_pe']
    
    # Extraer brand y series del sku_key
    parts = sku.split('|')
    brand_key = parts[0].lower().replace('_', ' ') if len(parts) > 0 else ""
    series_key = parts[1].lower().replace('_', ' ') if len(parts) > 1 else ""
    
    # Buscar en TEST los títulos que corresponden a este SKU
    # Filtro por brand + series en el título
    brand_clean = brand_key.replace('_', ' ').strip()
    series_clean = series_key.replace('_', ' ').strip()
    
    if len(series_clean) < 3 or series_clean == 'unknown':
        sku_analysis.append({
            'sku_key': sku, 'hw_cat': hw_cat,
            'n_compra_sistema': 0, 'n_venta_sistema': 0,
            'pct_compra_sistema': 0.0, 'pct_venta_sistema': 0.0,
            'flag': 'series_corta'
        })
        continue
    
    # Buscar títulos con esta serie
    mask_series = df_test['title'].str.contains(
        series_clean, case=False, na=False, regex=False
    )
    df_sku = df_test[mask_series]
    
    if len(df_sku) == 0:
        sku_analysis.append({
            'sku_key': sku, 'hw_cat': hw_cat,
            'n_compra_sistema': 0, 'n_venta_sistema': 0,
            'pct_compra_sistema': 0.0, 'pct_venta_sistema': 0.0,
            'flag': 'sin_titulos'
        })
        continue
    
    # Separar compra y venta
    df_compra = df_sku[df_sku['source'].isin(sources_intl)]
    df_venta  = df_sku[df_sku['source'].isin(sources_local)]
    
    # Detectar sistemas completos
    n_compra_total   = len(df_compra)
    n_venta_total    = len(df_venta)
    n_compra_sistema = df_compra['title'].apply(es_sistema_completo).sum()
    n_venta_sistema  = df_venta['title'].apply(es_sistema_completo).sum()
    
    pct_c = n_compra_sistema / max(n_compra_total, 1)
    pct_v = n_venta_sistema  / max(n_venta_total, 1)
    
    # Flag de problema
    if pct_v > 0.3 and pct_c < 0.1:
        flag = "MEZCLA_COMPONENTE_SISTEMA"
    elif pct_v > 0.5:
        flag = "MAYORIA_SISTEMAS_EN_VENTA"
    elif pct_c > 0.3:
        flag = "SISTEMAS_EN_COMPRA"
    else:
        flag = "OK"
    
    sku_analysis.append({
        'sku_key': sku, 'hw_cat': hw_cat,
        'n_compra_total': n_compra_total,
        'n_venta_total': n_venta_total,
        'n_compra_sistema': int(n_compra_sistema),
        'n_venta_sistema': int(n_venta_sistema),
        'pct_compra_sistema': round(pct_c * 100, 1),
        'pct_venta_sistema': round(pct_v * 100, 1),
        'flag': flag
    })

df_analysis = pd.DataFrame(sku_analysis)

# Mostrar problemáticos
problematicos = df_analysis[df_analysis['flag'].isin([
    'MEZCLA_COMPONENTE_SISTEMA', 'MAYORIA_SISTEMAS_EN_VENTA'
])]

print(f"\n── SKUs con mezcla componente/sistema: {len(problematicos)} ──")
if len(problematicos) > 0:
    print(problematicos[['sku_key', 'hw_cat', 'pct_compra_sistema', 
                           'pct_venta_sistema', 'flag']].to_string(index=False))

# SKUs limpios (sin mezcla)
skus_ok = df_analysis[df_analysis['flag'] == 'OK']['sku_key'].tolist()
skus_ok += df_analysis[df_analysis['flag'].isin([
    'series_corta', 'sin_titulos'
])]['sku_key'].tolist()

roi_final = roi[roi['sku_key'].isin(skus_ok)].copy()
roi_excluidos_mezcla = roi[~roi['sku_key'].isin(skus_ok)].copy()

print(f"\n── Resultado final ──")
print(f"  SKUs antes: {len(roi)}")
print(f"  Excluidos por mezcla: {len(roi_excluidos_mezcla)}")
print(f"  SKUs finales válidos: {len(roi_final)}")

if len(roi_excluidos_mezcla) > 0:
    print(f"\n  Excluidos:")
    for _, r in roi_excluidos_mezcla.iterrows():
        print(f"    {r['sku_key']:<45} ROI_pred={r['roi_pred_pct']:.0f}%  ROI_real={r['roi_real_pct']:.0f}%")

# Estadísticas finales
print(f"\n── Estadísticas ROI final ──")
print(f"  ROI mediano predicho: {roi_final['roi_pred_pct'].median():.1f}%")
print(f"  ROI mediano real:     {roi_final['roi_real_pct'].median():.1f}%")
print(f"  SKUs ROI > 30%:       {(roi_final['roi_pred_pct'] > 30).sum()}")
print(f"  SKUs ROI > 50%:       {(roi_final['roi_pred_pct'] > 50).sum()}")
print(f"  SKUs ROI > 100%:      {(roi_final['roi_pred_pct'] > 100).sum()}")

print(f"\n  Por categoría:")
for cat, grp in roi_final.groupby('hw_cat'):
    corr = grp[['roi_pred_pct','roi_real_pct']].corr().iloc[0,1] if len(grp)>=3 else np.nan
    print(f"    {cat:<15} n={len(grp):>3} ROI_med={grp['roi_pred_pct'].median():>7.1f}% "
          f"ROI>30%={(grp['roi_pred_pct']>30).sum():>2} corr={corr:.3f}")

print(f"\n  Top 15 SKUs finales:")
cols = ['sku_key','hw_cat','pred_compra_med','pred_venta_med',
        'roi_pred_pct','roi_real_pct','n_compra','n_venta']
print(roi_final[cols].head(15).to_string(index=False))

# Guardar
roi_final.to_parquet(RESULTS_DIR / "roi_por_sku_FINAL.parquet", index=False)
roi_final.to_csv(RESULTS_DIR / "roi_por_sku_FINAL.csv", index=False)

# Reporte JSON
reporte = {
    "version": "v32_final",
    "timestamp": datetime.now().isoformat(),
    "pipeline": "fix_09_filtrar_producto_tipo",
    "n_skus_entrada": int(len(roi)),
    "n_excluidos_mezcla": int(len(roi_excluidos_mezcla)),
    "n_skus_final": int(len(roi_final)),
    "roi_mediano_pred": float(roi_final['roi_pred_pct'].median()),
    "roi_mediano_real": float(roi_final['roi_real_pct'].median()),
    "skus_roi_gt30":  int((roi_final['roi_pred_pct'] > 30).sum()),
    "skus_roi_gt50":  int((roi_final['roi_pred_pct'] > 50).sum()),
    "skus_roi_gt100": int((roi_final['roi_pred_pct'] > 100).sum()),
    "por_categoria": {
        cat: {
            "n": int(len(grp)),
            "roi_med_pred": float(grp['roi_pred_pct'].median()),
            "roi_med_real": float(grp['roi_real_pct'].median()),
            "roi_gt30": int((grp['roi_pred_pct']>30).sum()),
            "corr": float(grp[['roi_pred_pct','roi_real_pct']].corr().iloc[0,1]) 
                    if len(grp)>=3 else None,
        }
        for cat, grp in roi_final.groupby('hw_cat')
    },
    "excluidos_mezcla": roi_excluidos_mezcla['sku_key'].tolist() if len(roi_excluidos_mezcla)>0 else [],
    "top_15": roi_final.head(15)[cols].to_dict('records'),
}

with open(RESULTS_DIR / "reporte_roi_FINAL.json", "w", encoding="utf-8") as f:
    json.dump(reporte, f, indent=2, ensure_ascii=False, default=float)

print(f"\n✅ ROI final:    results/roi_por_sku_FINAL.parquet")
print(f"✅ CSV final:    results/roi_por_sku_FINAL.csv")
print(f"✅ Reporte:      results/reporte_roi_FINAL.json")
print("=" * 60)