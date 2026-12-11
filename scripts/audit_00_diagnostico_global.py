"""
audit_00_diagnostico_global.py

Audita el estado actual de TODOS los componentes de la tesis
antes de reentrenar. Genera un reporte de qué está roto,
qué está desactualizado y qué puede reutilizarse.

NO modifica ningún archivo. Solo lee y reporta.
"""

import pandas as pd
import numpy as np
import json
import pickle
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

print("=" * 70)
print("AUDITORÍA GLOBAL — TESIS HDS-ROI")
print(f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)

ISSUES   = []   # problemas encontrados
OK_LIST  = []   # componentes en buen estado
SKIP_LIST = []  # componentes ausentes / no aplicables

def ok(msg):
    print(f"  ✅ {msg}")
    OK_LIST.append(msg)

def warn(msg):
    print(f"  ⚠️  {msg}")
    ISSUES.append(("WARN", msg))

def err(msg):
    print(f"  ❌ {msg}")
    ISSUES.append(("ERROR", msg))

def skip(msg):
    print(f"  ⏭️  {msg}")
    SKIP_LIST.append(msg)

# ════════════════════════════════════════════════════════════
# 1. DATOS Y SPLITS
# ════════════════════════════════════════════════════════════
print("\n── [1] DATOS Y SPLITS ──────────────────────────────────────")

# MASTER
master_path = Path("data/raw/MASTER_hardware_peru_FULL.csv")
if master_path.exists():
    size_gb = master_path.stat().st_size / 1e9
    ok(f"MASTER FULL existe ({size_gb:.2f} GB)")
else:
    err("MASTER FULL no encontrado en data/raw/")

# Features v2
for split in ['train', 'val', 'test']:
    p = Path(f"data/features_v2/{split}_fe.parquet")
    if p.exists():
        df = pd.read_parquet(p, columns=['price_pen'])
        ok(f"features_v2/{split}_fe.parquet — {len(df):,} filas")
    else:
        err(f"features_v2/{split}_fe.parquet NO EXISTE")

# Verificar leakage temporal
try:
    tr = pd.read_parquet("data/features_v2/train_fe.parquet",
                         columns=['scraped_at'])
    va = pd.read_parquet("data/features_v2/val_fe.parquet",
                         columns=['scraped_at'])
    te = pd.read_parquet("data/features_v2/test_fe.parquet",
                         columns=['scraped_at'])
    
    tr_ts = pd.to_datetime(tr['scraped_at'], utc=True, errors='coerce').dropna()
    va_ts = pd.to_datetime(va['scraped_at'], utc=True, errors='coerce').dropna()
    te_ts = pd.to_datetime(te['scraped_at'], utc=True, errors='coerce').dropna()
    
    max_tr = tr_ts.max()
    min_va = va_ts.min()
    max_va = va_ts.max()
    min_te = te_ts.min()
    
    print(f"    TRAIN: {tr_ts.min().date()} → {max_tr.date()}")
    print(f"    VAL:   {min_va.date()} → {max_va.date()}")
    print(f"    TEST:  {min_te.date()} → {te_ts.max().date()}")
    
    if max_tr < min_va and max_va < min_te:
        ok("Split temporal sin leakage ✓")
    else:
        err(f"LEAKAGE DETECTADO: max_train={max_tr.date()} min_val={min_va.date()}")
except Exception as e:
    warn(f"No se pudo verificar leakage: {e}")

# ════════════════════════════════════════════════════════════
# 2. MODELOS v32 (LightGBM)
# ════════════════════════════════════════════════════════════
print("\n── [2] MODELOS v32 (LightGBM) ──────────────────────────────")

cats = ['gpu','cpu','ram','ssd','monitor','laptop','motherboard','psu']
tipos = ['compra','venta']
modelos_ok = []
modelos_faltantes = []

for cat in cats:
    for tipo in tipos:
        p = Path(f"models/v32/lgbm_v32_{cat}_{tipo}.txt")
        if p.exists():
            modelos_ok.append(f"{cat}_{tipo}")
        else:
            modelos_faltantes.append(f"{cat}_{tipo}")

ok(f"Modelos v32 presentes: {len(modelos_ok)}/{len(cats)*len(tipos)}")
if modelos_faltantes:
    warn(f"Modelos faltantes: {modelos_faltantes}")

# Reporte v32
rep_path = Path("models/v32/reporte_v32.json")
if rep_path.exists():
    with open(rep_path) as f:
        rep = json.load(f)
    ok(f"Reporte v32 existe — {len(rep.get('modelos',{}))} categorías")
    
    # Verificar métricas clave
    for cat in ['cpu','gpu','ram','ssd','motherboard']:
        cat_data = rep.get('modelos', {}).get(cat, {})
        for tipo in ['compra','venta']:
            m = cat_data.get(tipo, {}).get('test', {})
            if m:
                wmape = m.get('wmape_pct', 999)
                r2    = m.get('r2', -999)
                if wmape < 10 and r2 > 0.5:
                    ok(f"  {cat}/{tipo} TEST: WMAPE={wmape:.2f}% R²={r2:.4f}")
                elif wmape < 20:
                    warn(f"  {cat}/{tipo} TEST: WMAPE={wmape:.2f}% R²={r2:.4f}")
                else:
                    err(f"  {cat}/{tipo} TEST: WMAPE={wmape:.2f}% R²={r2:.4f}")
else:
    err("Reporte v32 no encontrado")

# ROI final
roi_path = Path("results/roi_por_sku_FINAL.parquet")
if roi_path.exists():
    roi = pd.read_parquet(roi_path)
    corr_min = roi[['roi_pred_pct','roi_real_pct']].corr().iloc[0,1]
    ok(f"ROI FINAL: {len(roi)} SKUs | corr={corr_min:.3f} | "
       f"ROI_med={roi['roi_pred_pct'].median():.1f}%")
else:
    err("ROI FINAL no encontrado")

# ════════════════════════════════════════════════════════════
# 3. OE3 — CONFORMAL PREDICTION (MCP)
# ════════════════════════════════════════════════════════════
print("\n── [3] OE3 — CONFORMAL PREDICTION ─────────────────────────")

mcp_paths = list(Path(".").rglob("*conformal*")) + \
            list(Path(".").rglob("*mcp*")) + \
            list(Path(".").rglob("*mondrian*"))

mcp_paths = [p for p in mcp_paths if p.suffix in ['.pkl','.json','.parquet','.py']]

if mcp_paths:
    print(f"    Archivos MCP encontrados:")
    for p in sorted(mcp_paths)[:15]:
        print(f"      {p}")
    
    # Buscar reporte MCP
    mcp_reports = [p for p in mcp_paths if p.suffix == '.json']
    if mcp_reports:
        for rp in mcp_reports[:3]:
            try:
                with open(rp) as f:
                    r = json.load(f)
                coverage = r.get('coverage', r.get('cobertura', None))
                alpha    = r.get('alpha', r.get('nivel', None))
                n_test   = r.get('n_test', r.get('n', None))
                print(f"    [{rp.name}] coverage={coverage} alpha={alpha} n={n_test}")
                
                # Verificar si usa splits v2/v32 o los antiguos
                split_ref = str(r.get('split', r.get('data_path', '')))
                if 'v2' in split_ref or 'v32' in split_ref:
                    ok(f"MCP usa splits v2/v32")
                elif split_ref:
                    warn(f"MCP usa splits ANTIGUOS: {split_ref}")
                else:
                    warn(f"MCP sin referencia de split — verificar manualmente")
            except Exception as e:
                warn(f"No se pudo leer {rp.name}: {e}")
    else:
        warn("No hay reportes JSON de MCP — necesita recalibración")
else:
    err("No se encontraron archivos de conformal prediction")
    warn("OE3 necesita ser implementado/recalibrado con modelos v32")

# ════════════════════════════════════════════════════════════
# 4. OE4 — E5-LARGE EMBEDDINGS
# ════════════════════════════════════════════════════════════
print("\n── [4] OE4 — E5-LARGE EMBEDDINGS ──────────────────────────")

e5_paths = list(Path(".").rglob("*e5*")) + \
           list(Path(".").rglob("*embed*")) + \
           list(Path(".").rglob("*bert*"))
e5_paths = [p for p in e5_paths if p.suffix in ['.pkl','.json','.pt','.bin','.py']]

if e5_paths:
    print(f"    Archivos E5/BERT encontrados:")
    for p in sorted(e5_paths)[:10]:
        print(f"      {p}")
    
    # Buscar reporte con F1
    e5_reports = [p for p in e5_paths if p.suffix == '.json']
    for rp in e5_reports[:3]:
        try:
            with open(rp) as f:
                r = json.load(f)
            f1 = r.get('f1_macro', r.get('f1', r.get('test_f1', None)))
            n  = r.get('n_test', r.get('n', None))
            labels = r.get('labels', r.get('clases', None))
            print(f"    [{rp.name}] F1_macro={f1} n={n} labels={labels}")
            
            if f1 and float(f1) > 0.93:
                ok(f"E5 F1_macro={f1} ≥ 0.93 ✓")
            elif f1:
                err(f"E5 F1_macro={f1} < 0.93 — necesita reentrenamiento")
            
            # Verificar leakage de labels
            if labels:
                warn("Verificar manualmente que labels no provienen de predicciones "
                     "del mismo modelo (leakage circular)")
        except Exception as e:
            warn(f"No se pudo leer {rp.name}: {e}")
else:
    err("No se encontraron archivos de E5/BERT")
    warn("OE4 necesita ser implementado")

# ════════════════════════════════════════════════════════════
# 5. OE5 — NSGA-III (OPTIMIZACIÓN MULTIOBJETIVO)
# ════════════════════════════════════════════════════════════
print("\n── [5] OE5 — NSGA-III ──────────────────────────────────────")

nsga_paths = list(Path(".").rglob("*nsga*")) + \
             list(Path(".").rglob("*pareto*")) + \
             list(Path(".").rglob("*moea*")) + \
             list(Path(".").rglob("*pymoo*"))
nsga_paths = [p for p in nsga_paths if p.suffix in ['.pkl','.json','.parquet','.py','.npy']]

if nsga_paths:
    print(f"    Archivos NSGA-III encontrados:")
    for p in sorted(nsga_paths)[:10]:
        print(f"      {p}")
    
    nsga_reports = [p for p in nsga_paths if p.suffix == '.json']
    for rp in nsga_reports[:3]:
        try:
            with open(rp) as f:
                r = json.load(f)
            hv  = r.get('hypervolume', r.get('hv', None))
            ref = r.get('ref_point', r.get('reference_point', None))
            n_p = r.get('n_pareto', r.get('pareto_size', None))
            roi_src = r.get('roi_source', r.get('data_version', None))
            print(f"    [{rp.name}] HV={hv} ref={ref} n_pareto={n_p} src={roi_src}")
            
            if hv and float(hv) > 0.85:
                ok(f"NSGA-III HV={hv} ≥ 0.85 ✓")
            elif hv:
                warn(f"NSGA-III HV={hv} — verificar normalización")
            
            # Verificar si usa ROI v32
            if roi_src and ('v32' in str(roi_src) or 'FINAL' in str(roi_src)):
                ok("NSGA-III usa ROI v32/FINAL")
            elif roi_src:
                warn(f"NSGA-III usa ROI ANTIGUO: {roi_src} — necesita actualización")
            else:
                warn("NSGA-III sin referencia de ROI — verificar manualmente")
        except Exception as e:
            warn(f"No se pudo leer {rp.name}: {e}")
else:
    err("No se encontraron archivos de NSGA-III")
    warn("OE5 necesita ser implementado/actualizado")

# ════════════════════════════════════════════════════════════
# 6. OE6/OE7 — DECISION ENGINE
# ════════════════════════════════════════════════════════════
print("\n── [6] OE6/OE7 — DECISION ENGINE ──────────────────────────")

de_paths = list(Path(".").rglob("*decision*")) + \
           list(Path(".").rglob("*engine*")) + \
           list(Path(".").rglob("*oe[67]*"))
de_paths = [p for p in de_paths if p.suffix in ['.pkl','.json','.parquet','.py']]

if de_paths:
    print(f"    Archivos Decision Engine encontrados:")
    for p in sorted(de_paths)[:10]:
        print(f"      {p}")
    
    de_reports = [p for p in de_paths if p.suffix == '.json']
    for rp in de_reports[:3]:
        try:
            with open(rp) as f:
                r = json.load(f)
            acc     = r.get('accuracy', r.get('acc', None))
            consist = r.get('consistencia', r.get('consistency', None))
            n       = r.get('n', r.get('n_test', None))
            print(f"    [{rp.name}] acc={acc} consistencia={consist} n={n}")
            
            if acc and float(acc) >= 0.88:
                ok(f"Decision Engine accuracy={acc} ≥ 0.88 ✓")
            elif acc:
                err(f"Decision Engine accuracy={acc} < 0.88 — necesita fix")
        except Exception as e:
            warn(f"No se pudo leer {rp.name}: {e}")
else:
    err("No se encontraron archivos de Decision Engine")
    warn("OE6/OE7 necesita ser implementado/actualizado")

# ════════════════════════════════════════════════════════════
# 7. RESUMEN FINAL
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("RESUMEN DE AUDITORÍA")
print("=" * 70)

print(f"\n✅ OK     ({len(OK_LIST):>2}): {len(OK_LIST)} componentes en buen estado")
print(f"⚠️  WARN  ({len([x for x in ISSUES if x[0]=='WARN']):>2}): requieren verificación")
print(f"❌ ERROR  ({len([x for x in ISSUES if x[0]=='ERROR']):>2}): requieren acción")

errors = [x for x in ISSUES if x[0] == 'ERROR']
warns  = [x for x in ISSUES if x[0] == 'WARN']

if errors:
    print(f"\n── ERRORES (acción requerida) ──")
    for _, msg in errors:
        print(f"  ❌ {msg}")

if warns:
    print(f"\n── ADVERTENCIAS (verificar) ──")
    for _, msg in warns:
        print(f"  ⚠️  {msg}")

# Plan de acción priorizado
print(f"\n── PLAN DE ACCIÓN PRIORIZADO ──")

componentes_pendientes = []

if any('conformal' in str(e).lower() or 'mcp' in str(e).lower() 
       for _, e in ISSUES):
    componentes_pendientes.append(
        ("OE3", "MCP Conformal Prediction", 
         "Recalibrar con residuos de modelos v32"))

if any('e5' in str(e).lower() or 'bert' in str(e).lower() or 
       'embed' in str(e).lower() for _, e in ISSUES):
    componentes_pendientes.append(
        ("OE4", "E5-large Embeddings",
         "Auditar labels y leakage; reentrenar si necesario"))

if any('nsga' in str(e).lower() or 'pareto' in str(e).lower() 
       for _, e in ISSUES):
    componentes_pendientes.append(
        ("OE5", "NSGA-III Optimización",
         "Actualizar con ROI FINAL (40 SKUs validados)"))

if any('decision' in str(e).lower() or 'engine' in str(e).lower() 
       for _, e in ISSUES):
    componentes_pendientes.append(
        ("OE6/7", "Decision Engine",
         "Actualizar predicciones con v32 + ROI FINAL"))

if not componentes_pendientes:
    componentes_pendientes = [
        ("OE3", "MCP Conformal Prediction", "Recalibrar con v32"),
        ("OE5", "NSGA-III", "Actualizar con ROI FINAL"),
        ("OE6/7", "Decision Engine", "Actualizar con v32"),
    ]

for i, (oe, nombre, accion) in enumerate(componentes_pendientes, 1):
    print(f"  {i}. [{oe}] {nombre}")
    print(f"       → {accion}")

# Guardar reporte
reporte = {
    "timestamp": datetime.now().isoformat(),
    "n_ok": len(OK_LIST),
    "n_warn": len(warns),
    "n_error": len(errors),
    "ok": OK_LIST,
    "warnings": [m for _, m in warns],
    "errors": [m for _, m in errors],
    "plan_accion": [
        {"oe": oe, "nombre": nombre, "accion": accion}
        for oe, nombre, accion in componentes_pendientes
    ]
}

Path("results").mkdir(exist_ok=True)
with open("results/auditoria_global.json", "w", encoding="utf-8") as f:
    json.dump(reporte, f, indent=2, ensure_ascii=False)

print(f"\n✅ Reporte guardado: results/auditoria_global.json")
print("=" * 70)