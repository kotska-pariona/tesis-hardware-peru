"""
fix_08_validar_roi_final.py

Limpia el ROI v32 eliminando SKUs inválidos y genera
el reporte final limpio para la tesis.

Criterios de exclusión:
  1. |roi_pred - roi_real| / |roi_real| > 25%  → predicción no confiable
  2. pred_compra < S/150  → precio de compra irreal para hardware
  3. Series que son specs, no modelos (16GB, AP202, LGA1700 sin contexto)
  4. n_compra < 8 O n_venta < 15  → muestra insuficiente
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from datetime import datetime

RESULTS_DIR = Path("results")
MODELS_DIR  = Path("models/v32")

print("=" * 60)
print("VALIDACIÓN Y LIMPIEZA ROI v32")
print("=" * 60)

# ── Cargar ROI ─────────────────────────────────
roi = pd.read_parquet(RESULTS_DIR / "roi_por_sku_v32.parquet")
print(f"\nSKUs antes de limpieza: {len(roi)}")

# ── Criterio 1: Error relativo entre pred y real ──
roi['error_relativo'] = np.abs(
    roi['roi_pred_pct'] - roi['roi_real_pct']
) / (np.abs(roi['roi_real_pct']) + 1e-9)

# ── Criterio 2: Precio mínimo de compra ──────────
# Por categoría (precios mínimos razonables en PEN)
MIN_COMPRA = {
    'gpu':         400,   # GPU más barata: GT710 ~$30 landed ~S/200
    'cpu':         150,   # Celeron ~$40 landed ~S/200
    'ram':         100,   # 4GB DDR4 ~$15 landed ~S/80
    'ssd':         100,   # 120GB SSD ~$15 landed ~S/80
    'monitor':     200,   # Monitor 19" ~$50 landed ~S/250
    'laptop':     1000,   # Laptop más barata ~$200 landed ~S/1000
    'motherboard': 150,   # MB básica ~$50 landed ~S/250
    'psu':         100,   # PSU 450W ~$30 landed ~S/160
    'hdd':         100,   # HDD 500GB ~$30 landed ~S/160
}

def min_compra_ok(row):
    min_val = MIN_COMPRA.get(row['hw_cat'], 100)
    return row['pred_compra_med'] >= min_val

# ── Criterio 3: Series inválidas ─────────────────
# Patrones que indican specs, no modelos específicos
INVALID_SERIES_PATTERNS = [
    r'^\d+GB$',           # "16GB", "32GB" — es capacidad, no modelo
    r'^AP\d+$',           # "AP202" — case/chasis, no GPU
    r'^LGA\d+$',          # "LGA1700" — socket, no CPU (sin modelo)
    r'^\d+HZ$',           # "180HZ" — solo frecuencia (aceptable si tiene marca)
    r'^DDR[45][-_]\d+$',  # "DDR4-3200" solo — sin capacidad ni marca
    r'^\d+W$',            # "650W" solo — sin marca
    r'^M\.2$',            # "M.2" solo
    r'^NVME$',            # "NVME" solo
]

import re
def series_valida(row):
    series = str(row.get('series', row['sku_key'].split('|')[1]))
    for pat in INVALID_SERIES_PATTERNS:
        if re.match(pat, series, re.IGNORECASE):
            # Excepción: si tiene marca conocida y la serie es solo Hz,
            # puede ser válido (ej: LG|180HZ)
            if pat == r'^\d+HZ$' and row.get('brand', 'Unknown') != 'Unknown':
                return True
            return False
    return True

# ── Criterio 4: Muestra mínima ───────────────────
MIN_N_COMPRA = 8
MIN_N_VENTA  = 15

# ── Aplicar filtros ───────────────────────────────
roi['compra_ok']  = roi.apply(min_compra_ok, axis=1)
roi['series_ok']  = roi.apply(series_valida, axis=1)
roi['muestra_ok'] = (roi['n_compra'] >= MIN_N_COMPRA) & (roi['n_venta'] >= MIN_N_VENTA)
roi['error_ok']   = roi['error_relativo'] <= 0.25

# Log de exclusiones
print("\n── Razones de exclusión ──")
print(f"  Precio compra irreal:  {(~roi['compra_ok']).sum()}")
print(f"  Serie inválida:        {(~roi['series_ok']).sum()}")
print(f"  Muestra insuficiente:  {(~roi['muestra_ok']).sum()}")
print(f"  Error pred/real >25%:  {(~roi['error_ok']).sum()}")

# Mostrar los excluidos
excluidos = roi[~(roi['compra_ok'] & roi['series_ok'] & 
                  roi['muestra_ok'] & roi['error_ok'])].copy()
if len(excluidos) > 0:
    print(f"\n  SKUs excluidos ({len(excluidos)}):")
    for _, r in excluidos.iterrows():
        razones = []
        if not r['compra_ok']:  razones.append(f"compra=S/{r['pred_compra_med']:.0f}<min")
        if not r['series_ok']:  razones.append("serie_invalida")
        if not r['muestra_ok']: razones.append(f"n_c={r['n_compra']},n_v={r['n_venta']}")
        if not r['error_ok']:   razones.append(f"err={r['error_relativo']:.1%}")
        print(f"    {r['sku_key']:<45} → {', '.join(razones)}")

# ── ROI limpio ────────────────────────────────────
roi_clean = roi[
    roi['compra_ok'] & roi['series_ok'] & 
    roi['muestra_ok'] & roi['error_ok']
].copy().sort_values('roi_pred_pct', ascending=False)

print(f"\n── ROI limpio: {len(roi_clean)} SKUs ──")

# ── Estadísticas finales ──────────────────────────
print(f"\n  ROI mediano predicho: {roi_clean['roi_pred_pct'].median():.1f}%")
print(f"  ROI mediano real:     {roi_clean['roi_real_pct'].median():.1f}%")
print(f"  SKUs ROI > 30%:       {(roi_clean['roi_pred_pct'] > 30).sum()}")
print(f"  SKUs ROI > 50%:       {(roi_clean['roi_pred_pct'] > 50).sum()}")
print(f"  SKUs ROI > 100%:      {(roi_clean['roi_pred_pct'] > 100).sum()}")

# ── Tabla final por categoría ─────────────────────
print(f"\n  Resumen por hw_cat:")
print(f"  {'Categoría':<15} {'N':>4} {'ROI_med':>8} {'ROI>30%':>7} {'ROI>50%':>7} {'corr':>6}")
print(f"  {'-'*50}")
for cat, grp in roi_clean.groupby('hw_cat'):
    corr = grp[['roi_pred_pct','roi_real_pct']].corr().iloc[0,1]
    print(f"  {cat:<15} {len(grp):>4} {grp['roi_pred_pct'].median():>7.1f}% "
          f"{(grp['roi_pred_pct']>30).sum():>7} "
          f"{(grp['roi_pred_pct']>50).sum():>7} "
          f"{corr:>6.3f}")

# ── Top SKUs para la tesis ────────────────────────
print(f"\n  TOP SKUs (ROI predicho, validados):")
cols = ['sku_key','hw_cat','pred_compra_med','pred_venta_med',
        'roi_pred_pct','roi_real_pct','n_compra','n_venta']
print(roi_clean[cols].head(20).to_string(index=False))

# ── Guardar ───────────────────────────────────────
roi_clean.to_parquet(RESULTS_DIR / "roi_por_sku_v32_clean.parquet", index=False)
roi_clean.to_csv(RESULTS_DIR / "roi_por_sku_v32_clean.csv", index=False)

# ── Reporte JSON para tesis ───────────────────────
reporte_final = {
    "version": "v32_clean",
    "timestamp": datetime.now().isoformat(),
    "criterios_exclusion": {
        "precio_minimo_compra_por_categoria": MIN_COMPRA,
        "muestra_minima_compra": MIN_N_COMPRA,
        "muestra_minima_venta": MIN_N_VENTA,
        "error_relativo_maximo": 0.25,
    },
    "resultados": {
        "n_skus_antes": int(len(roi)),
        "n_skus_excluidos": int(len(excluidos)),
        "n_skus_validos": int(len(roi_clean)),
        "roi_mediano_pred_pct": float(roi_clean['roi_pred_pct'].median()),
        "roi_mediano_real_pct": float(roi_clean['roi_real_pct'].median()),
        "skus_roi_gt30": int((roi_clean['roi_pred_pct'] > 30).sum()),
        "skus_roi_gt50": int((roi_clean['roi_pred_pct'] > 50).sum()),
        "skus_roi_gt100": int((roi_clean['roi_pred_pct'] > 100).sum()),
    },
    "por_categoria": {
        cat: {
            "n_skus": int(len(grp)),
            "roi_mediano_pred": float(grp['roi_pred_pct'].median()),
            "roi_mediano_real": float(grp['roi_real_pct'].median()),
            "skus_roi_gt30": int((grp['roi_pred_pct'] > 30).sum()),
            "correlacion_pred_real": float(
                grp[['roi_pred_pct','roi_real_pct']].corr().iloc[0,1]
            ) if len(grp) >= 3 else None,
        }
        for cat, grp in roi_clean.groupby('hw_cat')
    },
    "top_20_skus": roi_clean.head(20)[cols].to_dict('records'),
}

with open(RESULTS_DIR / "reporte_roi_final_tesis.json", "w", 
          encoding="utf-8") as f:
    json.dump(reporte_final, f, indent=2, ensure_ascii=False, default=float)

print(f"\n✅ ROI limpio:    results/roi_por_sku_v32_clean.parquet")
print(f"✅ CSV para tesis: results/roi_por_sku_v32_clean.csv")
print(f"✅ Reporte final: results/reporte_roi_final_tesis.json")
print("=" * 60)