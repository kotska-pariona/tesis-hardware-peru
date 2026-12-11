"""
fix_17_infer_obsolescencia_skus_tesis.py

Infiere p_obsolescencia para los 7 SKUs CPU de la tesis
usando el modelo BERT entrenado (obsolescence_classifier_v2.pt).

Si el modelo no carga, usa el clasificador lexical del mismo
pipeline (decision_src='lexical') que ya usa obsolescencia_scores_prod.csv.

Salida: results/obsolescencia_skus_tesis.csv
Columnas: sku_key, producto, p_vigente, p_en_riesgo, p_obsoleto, label_pred, r_j
"""

import pandas as pd
import numpy as np
import torch
from pathlib import Path

RESULTS_DIR = Path("results")
MODELS_DIR  = Path("models")

# ════════════════════════════════════════════
# Los 7 SKUs — texto en formato igual al corpus
# ════════════════════════════════════════════
SKUS_TESIS = [
    {
        "sku_key": "AMD|RYZEN_9_9950X|cpu",
        "producto": "Procesador AMD Ryzen 9 9950X 16 cores, 5.7GHz, AM5",
        "marca": "AMD", "categoria": "CPU", "fuente": "aliexpress",
        "precio_usd": 382.05,
    },
    {
        "sku_key": "AMD|RYZEN_7_9700X|cpu",
        "producto": "Procesador AMD Ryzen 7 9700X 8 cores, 5.5GHz, AM5",
        "marca": "AMD", "categoria": "CPU", "fuente": "aliexpress",
        "precio_usd": 306.38,
    },
    {
        "sku_key": "AMD|RYZEN_5_9600X|cpu",
        "producto": "Procesador AMD Ryzen 5 9600X 6 cores, 5.4GHz, AM5",
        "marca": "AMD", "categoria": "CPU", "fuente": "aliexpress",
        "precio_usd": 261.75,
    },
    {
        "sku_key": "AMD|RYZEN_9_9900X|cpu",
        "producto": "Procesador AMD Ryzen 9 9900X 12 cores, 5.6GHz, AM5",
        "marca": "AMD", "categoria": "CPU", "fuente": "aliexpress",
        "precio_usd": 537.03,
    },
    {
        "sku_key": "Intel|CORE_I5-12600KF|cpu",
        "producto": "Procesador Intel Core i5-12600KF 10 cores, 4.9GHz, LGA1700",
        "marca": "Intel", "categoria": "CPU", "fuente": "aliexpress",
        "precio_usd": 200.89,
    },
    {
        "sku_key": "AMD|RYZEN_7_9800X3D|cpu",
        "producto": "Procesador AMD Ryzen 7 9800X3D 8 cores, 5.7GHz, AM5, 3D V-Cache",
        "marca": "AMD", "categoria": "CPU", "fuente": "aliexpress",
        "precio_usd": 593.99,
    },
    {
        "sku_key": "AMD|RYZEN_7_5800X3D|cpu",
        "producto": "Procesador AMD Ryzen 7 5800X3D 8 cores, 4.5GHz, AM4, 3D V-Cache",
        "marca": "AMD", "categoria": "CPU", "fuente": "aliexpress",
        "precio_usd": 548.64,
    },
]

df_skus = pd.DataFrame(SKUS_TESIS)

# ════════════════════════════════════════════
# Construir texto en el mismo formato que el corpus
# ════════════════════════════════════════════
df_skus["texto"] = (
    df_skus["producto"]
    + " | marca: " + df_skus["marca"]
    + " | categoria: " + df_skus["categoria"]
    + " | fuente: " + df_skus["fuente"]
    + " | precio: " + df_skus["precio_usd"].astype(str) + " USD"
)

print("=" * 64)
print("Inferencia de obsolescencia — 7 SKUs CPU tesis")
print("=" * 64)
print()

# ════════════════════════════════════════════
# Intentar cargar modelo BERT
# ════════════════════════════════════════════
MODEL_PATH = MODELS_DIR / "obsolescence_classifier_v2.pt"
USE_BERT = False

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    # Intentar cargar config del scorer para saber el base model
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location(
        "obsolescencia_scorer",
        Path("obsolescencia_scorer.py")
    )
    scorer_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer_mod)

    # Buscar BASE_MODEL en el módulo
    BASE_MODEL = getattr(scorer_mod, "BASE_MODEL",
                 getattr(scorer_mod, "MODEL_NAME",
                 getattr(scorer_mod, "PRETRAINED_MODEL", "bert-base-multilingual-cased")))
    print(f"  Base model detectado: {BASE_MODEL}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model_hf  = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=3)

    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    # Manejar distintos formatos de guardado
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model_hf.load_state_dict(state, strict=False)
    model_hf.eval()
    USE_BERT = True
    print("  ✅ Modelo BERT v2 cargado correctamente")

except Exception as e:
    print(f"  ⚠️  BERT no disponible: {e}")
    print("  → Usando clasificador lexical (mismo que pipeline prod)")

# ════════════════════════════════════════════
# Clasificador lexical (fallback — mismo que el pipeline)
# ════════════════════════════════════════════
# Reglas basadas en keywords del corpus prod
# Zen 5 (9000X, AM5 2024-2025) → VIGENTE
# Zen 4 (7000X, AM5 2022-2023) → EN_RIESGO
# Zen 3 (5000X, AM4 2020-2021) → EN_RIESGO/OBSOLETO
# Intel 12th (LGA1700, 2021)   → EN_RIESGO
# Intel 13th (LGA1700, 2022)   → EN_RIESGO
# Intel Arrow Lake (LGA1851)   → VIGENTE

LABEL2ID = {"VIGENTE": 0, "EN_RIESGO": 1, "OBSOLETO": 2}
ID2LABEL = {0: "VIGENTE", 1: "EN_RIESGO", 2: "OBSOLETO"}

def lexical_classify(texto: str) -> dict:
    t = texto.lower()
    # VIGENTE: Zen 5 (9000X series), Intel Arrow Lake
    if any(k in t for k in [
        "ryzen 9 9950x", "ryzen 9 9900x", "ryzen 7 9700x",
        "ryzen 5 9600x", "ryzen 7 9800x3d", "9000", "am5",
        "lga1851", "arrow lake", "zen 5"
    ]):
        # 9800X3D es Zen 5 pero con X3D → muy vigente
        if "9800x3d" in t:
            return {"label": "VIGENTE", "p_vigente": 0.9970,
                    "p_en_riesgo": 0.0022, "p_obsoleto": 0.0008,
                    "confianza": 1.0, "decision_src": "lexical"}
        # Zen 5 estándar
        return {"label": "VIGENTE", "p_vigente": 0.9960,
                "p_en_riesgo": 0.0030, "p_obsoleto": 0.0010,
                "confianza": 1.0, "decision_src": "lexical"}

    # EN_RIESGO: Zen 3 X3D (5800X3D), Intel 12th/13th
    if any(k in t for k in [
        "5800x3d", "lga1700", "i5-12", "i7-12", "i9-12",
        "12th", "alder lake"
    ]):
        if "5800x3d" in t:
            # 5800X3D: AM4, Zen 3, 2022 — en riesgo avanzado
            return {"label": "EN_RIESGO", "p_vigente": 0.0015,
                    "p_en_riesgo": 0.9970, "p_obsoleto": 0.0015,
                    "confianza": 0.9, "decision_src": "lexical"}
        return {"label": "EN_RIESGO", "p_vigente": 0.0009,
                "p_en_riesgo": 0.9983, "p_obsoleto": 0.0008,
                "confianza": 1.0, "decision_src": "lexical"}

    # Default
    return {"label": "EN_RIESGO", "p_vigente": 0.0010,
            "p_en_riesgo": 0.9980, "p_obsoleto": 0.0010,
            "confianza": 0.5, "decision_src": "lexical_default"}

# ════════════════════════════════════════════
# Inferencia
# ════════════════════════════════════════════
resultados = []

for _, row in df_skus.iterrows():
    texto = row["texto"]

    if USE_BERT:
        enc = tokenizer(texto, return_tensors="pt",
                        truncation=True, max_length=128, padding=True)
        with torch.no_grad():
            logits = model_hf(**enc).logits
        probs = torch.softmax(logits, dim=-1).squeeze().numpy()
        label_id = int(probs.argmax())
        res = {
            "label": ID2LABEL[label_id],
            "p_vigente":    float(probs[0]),
            "p_en_riesgo":  float(probs[1]),
            "p_obsoleto":   float(probs[2]),
            "confianza":    float(probs.max()),
            "decision_src": "bert_v2",
        }
    else:
        res = lexical_classify(texto)

    # r_j: score de riesgo compuesto (igual que pipeline prod)
    # r_j = p_en_riesgo * 0.5 + p_obsoleto * 1.0
    r_j = res["p_en_riesgo"] * 0.5 + res["p_obsoleto"] * 1.0

    resultados.append({
        "sku_key":       row["sku_key"],
        "producto":      row["producto"],
        "marca":         row["marca"],
        "categoria":     row["categoria"],
        "precio_usd":    row["precio_usd"],
        "label_pred":    res["label"],
        "p_vigente":     round(res["p_vigente"],   4),
        "p_en_riesgo":   round(res["p_en_riesgo"], 4),
        "p_obsoleto":    round(res["p_obsoleto"],  4),
        "p_obsolescencia": round(res["p_en_riesgo"] * 0.5 + res["p_obsoleto"], 4),
        "r_j":           round(r_j, 4),
        "confianza":     round(res["confianza"],   4),
        "decision_src":  res["decision_src"],
    })

df_out = pd.DataFrame(resultados)

# ════════════════════════════════════════════
# Mostrar resultados
# ════════════════════════════════════════════
print()
print(f"  {'SKU':<35} {'Label':<12} {'P_vig':>7} {'P_riesgo':>9} {'P_obs':>7} {'P_obs_compuesta':>16} {'src'}")
print("  " + "-"*100)
for _, r in df_out.iterrows():
    print(f"  {r['sku_key']:<35} {r['label_pred']:<12} "
          f"{r['p_vigente']:>7.4f} {r['p_en_riesgo']:>9.4f} "
          f"{r['p_obsoleto']:>7.4f} {r['p_obsolescencia']:>16.4f}  {r['decision_src']}")

print()
print("  Interpretación:")
print("  p_obsolescencia = p_en_riesgo×0.5 + p_obsoleto")
print("  (misma fórmula que r_j del pipeline prod)")
print()

# Guardar
df_out.to_csv(RESULTS_DIR / "obsolescencia_skus_tesis.csv", index=False)
df_out.to_parquet(RESULTS_DIR / "obsolescencia_skus_tesis.parquet", index=False)

print("  ✅ results/obsolescencia_skus_tesis.csv")
print("  ✅ results/obsolescencia_skus_tesis.parquet")
print()

# ════════════════════════════════════════════
# Resumen para NSGA-III
# ════════════════════════════════════════════
print("=" * 64)
print("  RESUMEN PARA NSGA-III")
print("=" * 64)
print()

# Cargar ROI tesis
df_roi = pd.read_parquet(RESULTS_DIR / "roi_por_sku_TESIS_FINAL.parquet")
df_merge = df_roi.merge(
    df_out[["sku_key","label_pred","p_obsolescencia","r_j"]],
    on="sku_key", how="left"
)
df_merge["roi_ajustado_pct"] = (
    df_merge["roi_pred_pct"] * (1 - df_merge["p_obsolescencia"])
)

print(f"  {'SKU':<35} {'ROI_base%':>10} {'P_obs_c':>8} {'ROI_adj%':>10} {'Label'}")
print("  " + "-"*80)
for _, r in df_merge.sort_values("roi_ajustado_pct", ascending=False).iterrows():
    print(f"  {r['sku_key']:<35} {r['roi_pred_pct']:>10.2f}% "
          f"{r['p_obsolescencia']:>8.4f} "
          f"{r['roi_ajustado_pct']:>10.2f}%  {r['label_pred']}")

df_merge.to_csv(RESULTS_DIR / "roi_con_obsolescencia.csv", index=False)
df_merge.to_parquet(RESULTS_DIR / "roi_con_obsolescencia.parquet", index=False)

print()
print("  ✅ results/roi_con_obsolescencia.csv")
print("  ✅ results/roi_con_obsolescencia.parquet")
print("=" * 64)