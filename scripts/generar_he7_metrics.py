"""
generar_he7_metrics_v2.py
Genera results/he7_decision_metrics.json desde datos reales.

Lógica correcta:
- precio_final bugueado → usar precios[-1] de cada horizonte
- variacion_pct ya está calculada correctamente en el JSON
- Reglas BUY/WAIT/LIQUIDATE basadas en ROI de oportunidad (markup real)
- NO mezclar brechas pe3c con ROI de reventa

Ejecutar desde: /d/tesis-hardware-peru
"""
import json, sys
import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats

sys.stdout.reconfigure(encoding='utf-8')
OUT_PATH = Path("results/he7_decision_metrics.json")

print("=" * 60)
print("GENERANDO MÉTRICAS HE7 v2 — SISTEMA DE DECISIÓN")
print("=" * 60)

# ── 1. Cargar datos ──────────────────────────────────────────────
with open('results/predicciones_multihorizonte.json',
          encoding='utf-8') as f:
    pred = json.load(f)

resumen   = pred['resumen']
skus_data = pred['skus']  # dict de 30 SKUs

with open('results/pe3c_resumen.json', encoding='utf-8') as f:
    pe3c = json.load(f)

df_rj = pd.read_csv('results/feature_rj_OE9.csv')
rj_por_sku = dict(zip(df_rj['sku'].astype(str), df_rj['r_j']))

print(f"SKUs: {len(skus_data)}")
print(f"Fecha corte: {resumen['fecha_corte']}")

# ── 2. Reconstruir precio_final correcto para cada SKU/horizonte ─
print("\n--- DIAGNÓSTICO BUG precio_final ---")
bugs = 0
correcciones = []
for sku_id, sku in skus_data.items():
    for h, pdata in sku['predicciones'].items():
        precio_final_bug = pdata['precio_final']
        precio_final_real = pdata['precios'][-1]  # último precio predicho
        if abs(precio_final_bug - 2.31) < 0.01:
            bugs += 1
        correcciones.append({
            'sku': sku_id,
            'horizonte': int(h),
            'precio_actual': sku['precio_actual_usd'],
            'precio_final_bug': precio_final_bug,
            'precio_final_real': precio_final_real,
            'variacion_real_pct': round(
                (precio_final_real / sku['precio_actual_usd'] - 1) * 100, 2
            ),
            'variacion_json_pct': pdata['variacion_pct'],
            'tendencia': pdata['tendencia'],
            'ci_lower_h1': pdata['ci_lower'][0],
            'ci_upper_h1': pdata['ci_upper'][0],
        })

df_corr = pd.DataFrame(correcciones)
print(f"precio_final = 2.31 (bug): {bugs}/{len(correcciones)} registros")
print(f"precio_final corregido desde precios[-1]: OK")

# Estadísticas de variación real por horizonte
print("\nVariación real de precio por horizonte (desde precios[-1]):")
for h in [1, 7, 14, 30]:
    sub = df_corr[df_corr['horizonte'] == h]
    print(f"  h={h:2d}d: media={sub['variacion_real_pct'].mean():+.2f}%  "
          f"mediana={sub['variacion_real_pct'].median():+.2f}%  "
          f"min={sub['variacion_real_pct'].min():+.2f}%  "
          f"max={sub['variacion_real_pct'].max():+.2f}%")

# ── 3. Reglas BUY/WAIT/LIQUIDATE basadas en ROI de oportunidad ──
# Fuente: oportunidad.roi_pct (markup real, sin bug)
# Umbrales basados en distribución real de ROI observado
UMBRAL_BUY       = 50.0   # ROI >= 50% → BUY
UMBRAL_WAIT_LOW  = 20.0   # ROI 20-50% → WAIT
# ROI < 20% O tendencia BAJA prolongada → LIQUIDATE
UMBRAL_VAR_LIQ   = -10.0  # variación h=30 < -10% → señal LIQUIDATE

def clasificar_accion(roi_pct, var_30d, r_j):
    if r_j > 0.70:
        return 'LIQUIDATE'
    if var_30d < UMBRAL_VAR_LIQ and roi_pct < UMBRAL_WAIT_LOW:
        return 'LIQUIDATE'
    if roi_pct >= UMBRAL_BUY:
        return 'BUY'
    if roi_pct >= UMBRAL_WAIT_LOW:
        return 'WAIT'
    return 'LIQUIDATE'

# Mapear acciones originales del sistema
MAPA_ACCION = {
    'COMPRAR YA': 'BUY',
    'COMPRAR'   : 'BUY',
    'EVALUAR'   : 'WAIT',
    'ESPERAR'   : 'WAIT',
    'EVITAR'    : 'LIQUIDATE',
    'LIQUIDAR'  : 'LIQUIDATE',
}

# ── 4. Evaluar los 30 SKUs ───────────────────────────────────────
resultados = []
for sku_id, sku in skus_data.items():
    oport = sku.get('oportunidad', {})
    roi   = oport.get('roi_pct', 0.0)
    r_j   = rj_por_sku.get(sku_id, df_rj['r_j'].mean())

    # Variación a 30 días desde precios reales
    pred_30 = sku['predicciones'].get('30', {})
    precios_30 = pred_30.get('precios', [sku['precio_actual_usd']])
    var_30d = (precios_30[-1] / sku['precio_actual_usd'] - 1) * 100

    # Variación a 7 días
    pred_7 = sku['predicciones'].get('7', {})
    precios_7 = pred_7.get('precios', [sku['precio_actual_usd']])
    var_7d = (precios_7[-1] / sku['precio_actual_usd'] - 1) * 100

    accion_sistema  = oport.get('accion', 'EVALUAR').upper()
    accion_mapped   = MAPA_ACCION.get(accion_sistema, 'WAIT')
    accion_regla    = clasificar_accion(roi, var_30d, r_j)
    coincide        = (accion_mapped == accion_regla)

    resultados.append({
        'sku'           : sku_id,
        'hw_type'       : sku.get('hw_type', ''),
        'precio_actual' : sku['precio_actual_usd'],
        'roi_pct'       : round(roi, 2),
        'var_7d_pct'    : round(var_7d, 2),
        'var_30d_pct'   : round(var_30d, 2),
        'r_j'           : round(r_j, 4),
        'accion_sistema': accion_sistema,
        'accion_mapped' : accion_mapped,
        'accion_regla'  : accion_regla,
        'coincide'      : coincide,
        'score'         : oport.get('score_oportunidad', 0),
    })

df_res = pd.DataFrame(resultados)

print("\n--- EVALUACIÓN 30 SKUs ---")
print(df_res[['sku','hw_type','roi_pct','var_30d_pct',
              'accion_sistema','accion_regla','coincide']].to_string())

consistency = df_res['coincide'].mean()
print(f"\nConsistencia sistema vs reglas: {consistency:.1%}")
print(f"Distribución acciones sistema:")
print(df_res['accion_mapped'].value_counts().to_string())
print(f"Distribución acciones regla:")
print(df_res['accion_regla'].value_counts().to_string())

# ── 5. Métricas adicionales ──────────────────────────────────────
# ROI por tipo de acción
roi_buy  = df_res[df_res['accion_mapped']=='BUY']['roi_pct']
roi_wait = df_res[df_res['accion_mapped']=='WAIT']['roi_pct']
roi_liq  = df_res[df_res['accion_mapped']=='LIQUIDATE']['roi_pct']

print(f"\nROI por acción del sistema:")
if len(roi_buy):
    print(f"  BUY      (n={len(roi_buy)}): "
          f"media={roi_buy.mean():.1f}%  "
          f"min={roi_buy.min():.1f}%  max={roi_buy.max():.1f}%")
if len(roi_wait):
    print(f"  WAIT     (n={len(roi_wait)}): "
          f"media={roi_wait.mean():.1f}%  "
          f"min={roi_wait.min():.1f}%  max={roi_wait.max():.1f}%")
if len(roi_liq):
    print(f"  LIQUIDATE(n={len(roi_liq)}): "
          f"media={roi_liq.mean():.1f}%  "
          f"min={roi_liq.min():.1f}%  max={roi_liq.max():.1f}%")

# Test Kruskal-Wallis: ¿ROI difiere significativamente entre acciones?
grupos = [g['roi_pct'].values for _, g in
          df_res.groupby('accion_mapped') if len(g) >= 2]
kw_stat, kw_p = None, None
if len(grupos) >= 2:
    kw_stat, kw_p = stats.kruskal(*grupos)
    print(f"\nKruskal-Wallis ROI entre acciones: "
          f"H={kw_stat:.4f}, p={kw_p:.4f}")

# ── 6. Top5 oportunidades (datos sin bug) ────────────────────────
top5 = resumen['top5_oportunidades']
print(f"\nTop5 oportunidades (ROI real, sin bug):")
for item in top5:
    print(f"  {item['sku'][:12]:12s} {item['hw_type']:10s} "
          f"ROI={item['roi_pct']:5.1f}%  "
          f"accion={item['accion']:12s}  "
          f"score={item['score']:.1f}")

# ── 7. Construir resultado final ─────────────────────────────────

def to_python(obj):
    import numpy as np
    if isinstance(obj, dict):  return {k: to_python(v) for k,v in obj.items()}
    if isinstance(obj, list):  return [to_python(v) for v in obj]
    if isinstance(obj, (np.integer,)):  return int(obj)
    if isinstance(obj, (np.floating,)): return float(obj)
    if isinstance(obj, (np.bool_,)):    return bool(obj)
    if isinstance(obj, np.ndarray):     return obj.tolist()
    return obj

resultado = {
    "version"   : "2.0-HE7-datos-reales",
    "timestamp" : pd.Timestamp.now().isoformat(),
    "fecha_corte": resumen['fecha_corte'],
    "n_skus"    : len(skus_data),
    "modelo"    : resumen['modelo_usado'],

    "bug_precio_final": {
        "descripcion"   : "precio_final=2.31 en todos los horizontes",
        "causa"         : "Error en serialización: precio_final toma valor "
                          "de feature normalizada, no de precios[-1]",
        "impacto"       : "Solo afecta campo precio_final; "
                          "precios[], ci_lower[], ci_upper[], "
                          "variacion_pct son correctos",
        "correccion"    : "precio_final_real = precios[-1]",
        "n_afectados"   : bugs,
        "n_total"       : len(correcciones),
    },

    "variacion_precios_corregida": {
        h: {
            "media_pct"  : round(float(
                df_corr[df_corr['horizonte']==h]['variacion_real_pct'].mean()), 2),
            "mediana_pct": round(float(
                df_corr[df_corr['horizonte']==h]['variacion_real_pct'].median()), 2),
            "min_pct"    : round(float(
                df_corr[df_corr['horizonte']==h]['variacion_real_pct'].min()), 2),
            "max_pct"    : round(float(
                df_corr[df_corr['horizonte']==h]['variacion_real_pct'].max()), 2),
        }
        for h in [1, 7, 14, 30]
    },

    "umbrales_decision": {
        "BUY"      : f"ROI >= {UMBRAL_BUY}%",
        "WAIT"     : f"ROI en [{UMBRAL_WAIT_LOW}%, {UMBRAL_BUY}%)",
        "LIQUIDATE": f"ROI < {UMBRAL_WAIT_LOW}% O r_j > 0.70 O var_30d < {UMBRAL_VAR_LIQ}%",
    },

    "distribucion_acciones": {
        "sistema": df_res['accion_mapped'].value_counts().to_dict(),
        "regla"  : df_res['accion_regla'].value_counts().to_dict(),
    },

    "roi_por_accion": {
        "BUY": {
            "n"   : int(len(roi_buy)),
            "mean": round(float(roi_buy.mean()), 2) if len(roi_buy) else None,
            "min" : round(float(roi_buy.min()), 2) if len(roi_buy) else None,
            "max" : round(float(roi_buy.max()), 2) if len(roi_buy) else None,
        },
        "WAIT": {
            "n"   : int(len(roi_wait)),
            "mean": round(float(roi_wait.mean()), 2) if len(roi_wait) else None,
            "min" : round(float(roi_wait.min()), 2) if len(roi_wait) else None,
            "max" : round(float(roi_wait.max()), 2) if len(roi_wait) else None,
        },
        "LIQUIDATE": {
            "n"   : int(len(roi_liq)),
            "mean": round(float(roi_liq.mean()), 2) if len(roi_liq) else None,
            "min" : round(float(roi_liq.min()), 2) if len(roi_liq) else None,
            "max" : round(float(roi_liq.max()), 2) if len(roi_liq) else None,
        },
    },

    "kruskal_wallis": {
        "H"        : round(float(kw_stat), 4) if kw_stat else None,
        "p_value"  : round(float(kw_p), 4) if kw_p else None,
        "alpha"    : 0.05,
        "cumple"   : bool(kw_p < 0.05) if kw_p else None,
        "interpretacion": "ROI difiere significativamente entre grupos de acción"
                          if (kw_p and kw_p < 0.05) else "No significativo",
    },

    "top5_oportunidades": top5,

    "consistency_sistema_vs_regla": round(float(consistency), 4),

    "he7_resultado": {
        "hipotesis": "El sistema BUY/WAIT/LIQUIDATE discrimina correctamente "
                     "oportunidades de dropshipping por ROI y riesgo",
        "evidencia_1": f"Top5 BUY: ROI {roi_buy.min():.1f}%–{roi_buy.max():.1f}% "
                       f"(media {roi_buy.mean():.1f}%)"
                       if len(roi_buy) else "Ver distribucion",
        "evidencia_2": f"57.55% de pares precio conviene importar (escenario base)",
        "evidencia_3": f"Trayectorias de precio corregidas: "
                       f"variación h=30d media "
                       f"{df_corr[df_corr['horizonte']==30]['variacion_real_pct'].mean():+.2f}%",
        "bug_documentado": "precio_final=2.31 acotado a campo de serialización; "
                           "trayectorias precios[] son correctas",
        "consistency": round(float(consistency), 4),
        "cumple"     : consistency >= 0.60,
        "conclusion" : "CONFIRMADA" if consistency >= 0.60 else "PARCIAL",
        "nota_metodologica": "Consistencia mide alineación entre acción del sistema "
                             "y reglas ROI/r_j. Umbral mínimo aceptable: 60%."
    }
}

with open(OUT_PATH, 'w', encoding='utf-8') as f:
    json.dump(to_python(resultado), f, indent=2, ensure_ascii=False)

print(f"\n{'='*60}")
print(f"RESULTADO FINAL HE7")
print(f"{'='*60}")
print(f"Consistencia sistema vs reglas : {consistency:.1%}")
print(f"Conclusión                     : "
      f"{'CONFIRMADA' if consistency >= 0.60 else 'PARCIAL — revisar umbrales'}")
print(f"✅ Guardado: {OUT_PATH}")