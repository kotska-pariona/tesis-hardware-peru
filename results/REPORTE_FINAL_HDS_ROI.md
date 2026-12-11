# Reporte Final — Sistema HDS-ROI
## Hardware Dropshipping ROI Optimization — Perú

**Autor:** Kotska Rony Pariona Martinez  
**Código:** UNI 20247327D  
**Repositorio:** https://github.com/kotska-pariona/tesis-hardware-peru  
**Generado:** 2026-12-11 12:19  

---

## 1. Resumen Ejecutivo

El sistema HDS-ROI integra cuatro componentes para optimizar
decisiones de importación de hardware tecnológico en Perú:

| Componente | Tecnología | Resultado |
|---|---|---|
| Predicción de precios | LightGBM 16 modelos (v32) | WMAPE CPU 4.9% |
| Riesgo de obsolescencia | BERT multilingüe (lexical fallback) | 7 SKUs clasificados |
| Estimación de ROI | Precio compra AliExpress + predicción venta | Error medio 4.1 pp |
| Optimización portafolio | NSGA-III 3 objetivos | 8–56 soluciones Pareto |

## 2. Universo de Decisión — 7 SKUs CPU

| SKU | ROI base | P_obs | ROI ajustado | Label | Costo landed |
|---|---:|---:|---:|---|---:|
| RYZEN 9 9950X | 94.38% | 0.0025 | 94.14% | VIGENTE | S/ 1,604.61 |
| RYZEN 7 9700X | 44.35% | 0.0025 | 44.24% | VIGENTE | S/ 1,286.80 |
| RYZEN 5 9600X | 25.65% | 0.0025 | 25.59% | VIGENTE | S/ 1,099.35 |
| RYZEN 9 9900X | 7.56% | 0.0025 | 7.54% | VIGENTE | S/ 2,255.53 |
| CORE I5-12600KF | 6.92% | 0.5000 | 3.46% | EN_RIESGO | S/ 843.74 |
| RYZEN 7 9800X3D | 1.04% | 0.0019 | 1.04% | VIGENTE | S/ 2,494.76 |
| RYZEN 7 5800X3D | -12.36% | 0.5000 | -6.18% | EN_RIESGO | S/ 2,304.27 |

> **Nota:** P_obs = p_en_riesgo × 0.5 + p_obsoleto (clasificador lexical,
> mismo pipeline que corpus prod). BERT no disponible por conflicto TensorFlow.

## 3. Formulación del Problema de Optimización

**Variables:** $x_i \in \mathbb{Z}_{\geq 0}$ unidades del SKU $i$, $i=1,\ldots,7$

**Objetivos (minimización):**

$$f_1(\mathbf{x}) = -\sum_i w_i \cdot ROI_i^{adj}$$
$$f_2(\mathbf{x}) = \sum_i w_i \cdot \sigma_i^2$$
$$f_3(\mathbf{x}) = -\frac{|\{i : x_i > 0\}|}{n}$$

donde $w_i = x_i c_i / \sum_j x_j c_j$ y $ROI_i^{adj} = ROI_i^{base} \cdot (1 - p_i^{obs})$

**Restricciones:**

- $\sum_i x_i c_i \leq B$ (presupuesto)
- $\sum_i x_i c_i \geq c_{min}$ (al menos 1 SKU activo)

**Parámetros NSGA-III:**

| Parámetro | Valor |
|---|---|
| Población | 300 |
| Generaciones | 400 |
| Ref. directions | Das-Dennis, 3 obj., 12 particiones (91 dirs.) |
| Cruce | SBX η=15, p=0.9 |
| Mutación | PM η=20, p=1/7 |
| Semilla | 42 |

## 4. Resultados NSGA-III v3

### 4.1 Frente de Pareto

| Presupuesto | Soluciones Pareto | ROI_adj mín | ROI_adj máx | SKUs mín | SKUs máx |
|---|---:|---:|---:|---:|---:|
| S/ 5,000 | 13 | 15.10% | 94.14% | 1 | 4 |
| S/ 10,000 | 22 | 16.27% | 94.14% | 1 | 6 |
| S/ 20,000 | 31 | 25.49% | 94.14% | 1 | 7 |
| S/ 50,000 | 56 | 36.84% | 94.14% | 1 | 7 |

### 4.2 Soluciones representativas

| Presupuesto | Estrategia | ROI_adj port. | Riesgo | SKUs | Inversión | G. bruta | G. neta |
|---|---|---:|---:|---:|---:|---:|---:|
| S/ 5,000 | MAX_ROI_ADJ | **94.14%** | 0.006770 | 1 | S/ 3,209 | S/ 3,029 | S/ 2,574 |
| S/ 5,000 | MIN_RIESGO | **44.24%** | 0.000001 | 1 | S/ 2,574 | S/ 1,141 | S/ 970 |
| S/ 5,000 | MAX_DIVERSIF | **49.44%** | 0.003575 | 4 | S/ 4,834 | S/ 2,425 | S/ 2,062 |
| S/ 10,000 | MAX_ROI_ADJ | **94.14%** | 0.006770 | 1 | S/ 1,605 | S/ 1,514 | S/ 1,287 |
| S/ 10,000 | MIN_RIESGO | **44.24%** | 0.000001 | 1 | S/ 1,287 | S/ 571 | S/ 485 |
| S/ 10,000 | MAX_DIVERSIF | **25.74%** | 0.002117 | 6 | S/ 9,394 | S/ 2,311 | S/ 1,964 |
| S/ 20,000 | MAX_ROI_ADJ | **94.14%** | 0.006770 | 1 | S/ 3,209 | S/ 3,029 | S/ 2,574 |
| S/ 20,000 | MIN_RIESGO | **43.17%** | 0.000051 | 2 | S/ 19,114 | S/ 8,272 | S/ 7,031 |
| S/ 20,000 | MAX_DIVERSIF | **34.13%** | 0.001869 | 7 | S/ 19,928 | S/ 6,705 | S/ 5,699 |
| S/ 50,000 | MAX_ROI_ADJ | **94.14%** | 0.006770 | 1 | S/ 8,023 | S/ 7,572 | S/ 6,436 |
| S/ 50,000 | MIN_RIESGO | **44.24%** | 0.000001 | 1 | S/ 42,464 | S/ 18,832 | S/ 16,008 |
| S/ 50,000 | MAX_DIVERSIF | **38.52%** | 0.000537 | 7 | S/ 49,206 | S/ 18,887 | S/ 16,054 |

## 5. Hallazgos Principales

### H1 — Trade-off ROI vs Diversificación
Maximizar ROI concentra en 1 SKU (Ryzen 9 9950X, 94.14%).
Maximizar diversificación distribuye entre 4–7 SKUs reduciendo
ROI a 34–57% pero disminuyendo riesgo de concentración.

### H2 — Efecto de la obsolescencia en la selección
El i5-12600KF (EN_RIESGO, P_obs=0.50) aparece **solo** en
MAX_DIVERSIF con peso mínimo (~1.7–17.5%). Nunca en MAX_ROI_ADJ
ni MIN_RIESGO. El clasificador de obsolescencia penaliza
efectivamente los SKUs en riesgo sin eliminarlos del universo.

### H3 — Ryzen 7 5800X3D: ROI negativo ajustado
ROI base −12.36% → ROI ajustado −6.18% (AM4, Zen 3, EN_RIESGO).
El sistema lo incluye solo en MAX_DIVERSIF con presupuesto
≥ S/10,000 como diversificador de último recurso.

### H4 — Escalabilidad del frente de Pareto
Soluciones Pareto: 13 → 22 → 31 → 56 con presupuesto creciente.
Mayor presupuesto amplía el espacio de decisión factible.

### H5 — Ganancia neta vs bruta
Descontando 15% costos operativos, la ganancia neta representa
~85% de la bruta. Para S/50,000 MAX_DIVERSIF:
G.bruta S/18,887 → G.neta S/16,054 (retorno total S/65,260).

## 6. Limitaciones y Trabajo Futuro

| # | Limitación | Impacto | Trabajo futuro |
|---|---|---|---|
| L1 | BERT no disponible (conflicto TF) | Scores lexicales, no neurales | Aislar env TF/PyTorch |
| L2 | Solo 7 SKUs CPU | Universo limitado | Ampliar a GPU, RAM, SSD |
| L3 | n_compra máx. 19 por SKU | ROI base con alta varianza | Más observaciones de compra |
| L4 | Costos operativos fijos 15% | No refleja economías de escala | Modelo de costos variable |
| L5 | Fuga potencial en LightGBM | Métricas optimistas | Auditoría pipeline + eval prospectiva |
| L6 | Matching por texto parcial | Confusión de productos | Matching por SKU exacto |

## 7. Figuras

![Frente de Pareto 2D — ROI ajustado vs Riesgo (4 presupuestos)](figures/fig1_pareto_roi_riesgo.png)
*Figura: Frente de Pareto 2D — ROI ajustado vs Riesgo (4 presupuestos)*

![Frente de Pareto 2D — ROI ajustado vs Diversificación](figures/fig2_pareto_roi_diversif.png)
*Figura: Frente de Pareto 2D — ROI ajustado vs Diversificación*

![ROI ajustado por estrategia y presupuesto](figures/fig3_barras_roi_estrategia.png)
*Figura: ROI ajustado por estrategia y presupuesto*

![Composición del portafolio — Estrategia MAX_DIVERSIF](figures/fig4_composicion_diversif.png)
*Figura: Composición del portafolio — Estrategia MAX_DIVERSIF*

![Frente de Pareto 3D — 3 objetivos (S/20,000)](figures/fig5_pareto_3d.png)
*Figura: Frente de Pareto 3D — 3 objetivos (S/20,000)*

![Tabla resumen de resultados NSGA-III v3](figures/fig6_tabla_resumen.png)
*Figura: Tabla resumen de resultados NSGA-III v3*

## 8. Archivos Generados

| Archivo | Descripción |
|---|---|
| `data/raw/MASTER_hardware_peru_FULL.csv` | ✅ Dataset principal scrapeado |
| `data/features_v2/train_fe.parquet` | ✅ Features entrenamiento (1,529,020 filas) |
| `data/features_v2/val_fe.parquet` | ✅ Features validación (3,675,336 filas) |
| `data/features_v2/test_fe.parquet` | ✅ Features test (2,257,647 filas) |
| `results/roi_por_sku_TESIS_FINAL.parquet` | ✅ ROI observado — 7 SKUs CPU |
| `results/obsolescencia_skus_tesis.parquet` | ✅ Scores obsolescencia — 7 SKUs |
| `results/roi_con_obsolescencia.parquet` | ✅ ROI ajustado por obsolescencia |
| `results/nsga3_v3_final.parquet` | ✅ Soluciones representativas NSGA-III v3 |
| `results/nsga3_v3_pareto_completo.parquet` | ✅ Frente de Pareto completo |
| `results/figures/fig1_pareto_roi_riesgo.png` | ✅ Figura 1 — Pareto ROI vs Riesgo |
| `results/figures/fig2_pareto_roi_diversif.png` | ✅ Figura 2 — Pareto ROI vs Diversif. |
| `results/figures/fig3_barras_roi_estrategia.png` | ✅ Figura 3 — Barras ROI estrategia |
| `results/figures/fig4_composicion_diversif.png` | ✅ Figura 4 — Composición portafolio |
| `results/figures/fig5_pareto_3d.png` | ✅ Figura 5 — Pareto 3D |
| `results/figures/fig6_tabla_resumen.png` | ✅ Figura 6 — Tabla resumen |
