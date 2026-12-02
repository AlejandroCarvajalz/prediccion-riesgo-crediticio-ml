# Resumen de Evidencias Técnicas para Informe — Grupo 21 (Solemne III)

**Proyecto:** Sistema de Alerta Temprana de Mora Crediticia (*Default of Credit Card Clients*)  
**Metodología:** CRISP-DM (Fases 1 a 7)  
**Semilla aleatoria obligatoria:** `21` en todo proceso estocástico  
**Destinatario de negocio:** Jefe de Riesgo Crediticio  

---

## 1. Evidencias de Fases 1, 2 y 3 (`01_EDA_y_Preparacion.ipynb`)

### 1.1 Carga del Dataset y Muestreo Estratificado 80% (`random_state=21`)
- **Fuente:** UCI Machine Learning Repository, ID 350 (*Default of Credit Card Clients*, Yeh & Lien, 2009), cargado mediante `ucimlrepo.fetch_ucirepo(id=350)` y respaldado en `data/datos_crudos_uci350.csv` (**Celdas 4 y 6**).
- **Dimensiones originales:** `30.000` filas × `25` columnas (`ID`, `23` variables predictoras y variable objetivo renombrada a `DEFAULT`).
- **Muestra de trabajo (80% estratificada sobre `DEFAULT`, `random_state=21`):** `24.000` filas guardadas en `data/muestra_80_grupo21.csv` (**Celda 6**).

| Clase `DEFAULT` | Población Original (`n=30.000`) | Proporción Original (%) | Muestra 80% (`n=24.000`) | Proporción Muestra (%) |
| :--- | ---: | ---: | ---: | ---: |
| `0` — Sin Mora (Cumplidor) | 23.364 | 77,88% | 18.691 | 77,88% |
| `1` — Con Mora (Default) | 6.636 | 22,12% | 5.309 | 22,12% |
| **Total** | **30.000** | **100,00%** | **24.000** | **100,00%** |

### 1.2 Auditoría de Calidad de Datos (**Celda 8**)
| Indicador de Calidad | Valor Observado en Muestra (`n=24.000`) | Decisión Metodológica |
| :--- | ---: | :--- |
| Valores nulos totales | 0 | No requiere imputación |
| Filas duplicadas exactas (con `ID`) | 0 | Sin duplicados reales |
| Filas con perfil idéntico (sin `ID`) | 23 | Clientes distintos (`ID` único) con cuentas inactivas; se conservan tras remover `ID` |
| Códigos no documentados en `EDUCATION` `{0, 5, 6}` | 263 (`0`: 9, `5`: 213, `6`: 41) | Reagrupados en `4` (*Otros*) en `src/features.py` |
| Códigos no documentados en `MARRIAGE` `{0}` | 43 | Reagrupados en `3` (*Otros*) en `src/features.py` |
| Registros con algún `BILL_AMT < 0` | 1.549 | Saldos a favor válidos; se acotan a `>= 0` solo al calcular razones |
| Registros con algún `PAY_AMT < 0` | 0 | Integridad verificada (cota `>= 0` en transformador) |

### 1.3 Hallazgos Clave del Análisis Exploratorio (**Celdas 10, 11 y 12**)
- **Cupo (`LIMIT_BAL`):** Los clientes cumplidores tienen un cupo promedio de `NT$ 178.471,78` (mediana `NT$ 150.000`), frente a `NT$ 130.841,53` (mediana `NT$ 90.000`) en los clientes morosos (**Celda 10**).
- **Pago reciente (`PAY_0`):** Cuando `PAY_0 = 0` (revolvente al día, `11.771` clientes), la tasa de mora es de `12,79%`; cuando `PAY_0 = 1` (`2.949` clientes) sube a `34,11%`, y con `PAY_0 = 2` (`2.128` clientes) se dispara a **`68,66%`** (**Celda 10**).
- **Visualizaciones EDA:** Gráficos de balance de clases, mora por `PAY_0`, distribución de `LIMIT_BAL` y tasa por `EDUCATION` en **Celda 11**; matriz de correlación de Pearson y progresión de mora por meses en atraso en **Celda 12**.

### 1.4 Ingeniería de Características (`src/features.py` — **Celda 14**)
El transformador `TransformadorRiesgoCrediticio` generó `data/datos_preparados_grupo21.csv` (`24.000 × 27`) agregando 3 variables de negocio cuyo poder discriminativo es:

| Variable Nueva | Media Cumplidor (`0`) | Mediana Cumplidor (`0`) | Media Moroso (`1`) | Mediana Moroso (`1`) | Interpretación de Riesgo |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `UTILIZACION_PROM_CUPO` | 0,3520 | 0,2431 | 0,4476 | 0,4634 | Morosos duplican la mediana de utilización de cupo |
| `RATIO_PAGO_FACTURA` | 0,4204 | 0,1126 | 0,2987 | 0,0561 | Morosos amortizan la mitad en mediana respecto a su deuda |
| `MESES_EN_MORA` | 0,5085 | 0,0000 | 1,9689 | 1,0000 | Morosos acumulan casi **3,9x** más meses con atraso |

---

## 2. Evidencias de Fases 4, 5, 6 y 7 (`02_Modelado_y_Evaluacion.ipynb`)

### 2.1 Partición Train / Test (`random_state=21`, **Celdas 1 y 3**)
- **Entrenamiento (80% de muestra):** `19.200` clientes (`22,12%` mora).
- **Prueba / Test (20% de muestra):** `4.800` clientes (`22,12%` mora; `1.062` morosos reales y `3.738` cumplidores).

### 2.2 Comparación de Modelos en Validación Cruzada 5-Fold (`StratifiedKFold`, `random_state=21`, **Celda 4**)
| Modelo Candidato | ROC-AUC (CV) | Desv. Std | PR-AUC (CV) | F1 (`τ=0.50`) | Recall (`τ=0.50`) | Precision (`τ=0.50`) | Accuracy (`τ=0.50`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** | 0,7798 | 0,0063 | 0,5449 | 0,4627 | 0,3546 | 0,6656 | 0,8178 |
| **HistGradientBoosting** | 0,7788 | 0,0057 | **0,5462** | 0,4589 | 0,3480 | **0,6741** | **0,8185** |
| **Extra Trees** | 0,7748 | 0,0027 | 0,5315 | 0,4214 | 0,3096 | 0,6597 | 0,8119 |
| **Regresión Logística** | 0,7500 | 0,0064 | 0,5043 | 0,3889 | 0,2783 | 0,6459 | 0,8066 |

### 2.3 Optimización de Hiperparámetros (**Celda 6**)
- **Método:** `RandomizedSearchCV` (`15` iteraciones, `cv=5`, `scoring="roc_auc"`, `random_state=21`) sobre `HistGradientBoostingClassifier`.
- **Mejor ROC-AUC en CV:** **`0,7807`** (supera a todos los modelos base).
- **Hiperparámetros seleccionados:** `learning_rate=0.02`, `max_iter=250`, `max_leaf_nodes=15`, `min_samples_leaf=50`, `l2_regularization=0.5`, `max_bins=255`.

### 2.4 Evaluación Final en Conjunto Test (`n=4.800`) y Calibración de Umbral (**Celdas 8 y 9**)
Para el **Jefe de Riesgo Crediticio**, se definió la función de costo operativo sobre probabilidades *Out-Of-Fold* (OOF) de entrenamiento con `Costo(FN) = 5` y `Costo(FP) = 1`, obteniendo un **umbral óptimo de negocio `τ* = 0,16`**.

| Escenario en Test (`n=4.800`) | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1-Score | TP | FP | FN | TN | Costo (`5·FN + FP`) | Alertas (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Umbral Estándar (`0,50`) | 0,7870 | 0,5670 | 0,8196 | 0,6775 | 0,3522 | 0,4634 | 374 | 178 | 688 | 3.560 | 3.618 | 11,50% |
| **Umbral Óptimo Negocio (`0,16`)** | **0,7870** | **0,5670** | 0,6404 | 0,3581 | **0,7891** | **0,4927** | **838** | 1.502 | **224** | 2.236 | **2.622** | 48,75% |

- **Impacto directo al negocio:** Al calibrar el umbral a `0,16`, la detección temprana de clientes que caerán en mora sube de **35,22% a 78,91%** (`838` de `1.062` morosos capturados oportunamente), logrando una **reducción del 27,53% en el costo/pérdida operativa esperada** (`3.618` → `2.622`).
- **Curvas de evaluación:** Curva ROC, Curva Precision-Recall, Matriz de Confusión y Sensibilidad de Umbral disponibles en **Celda 9**.

### 2.5 Importancia de Variables por Permutación en Test (`random_state=21`, **Celda 10**)
Las **3 variables creadas en `src/features.py` se posicionaron en el Top 5** de importancia global sobre `ROC-AUC` tras la transformación:

| Ranking | Variable Transformada | Origen | Caída Media ROC-AUC | Desv. Std |
| ---: | :--- | :--- | ---: | ---: |
| **1** | **`MESES_EN_MORA`** | **Creada (`src/features.py`)** | **0,05689** | 0,00521 |
| 2 | `PAY_0` | Original | 0,04350 | 0,00297 |
| **3** | **`UTILIZACION_PROM_CUPO`** | **Creada (`src/features.py`)** | **0,01164** | 0,00237 |
| 4 | `BILL_AMT1` | Original | 0,01064 | 0,00183 |
| **5** | **`RATIO_PAGO_FACTURA`** | **Creada (`src/features.py`)** | **0,00344** | 0,00086 |
| 6 | `LIMIT_BAL` | Original | 0,00335 | 0,00108 |

### 2.6 Artefactos Productivos Generados (**Celda 12**)
- `models/pipeline_riesgo_grupo21.joblib` — Pipeline completo verificado con recarga exacta (`diferencia máxima de probabilidad = 0,00e+00`).
- `models/metadatos_modelo.json` — Trazabilidad de métricas, hiperparámetros y curvas OOF.
- `data/predicciones_test_dashboard.csv` — `4.800` filas × `31` columnas listas para consumo del dashboard `app.py`.

---

## 3. Verificación de Reproducibilidad y Despliegue (`app.py`)
- **Semilla `21` verificada** en: muestreo 80% (`01_EDA_y_Preparacion.ipynb` Celda 6), partición Train/Test (`02_Modelado_y_Evaluacion.ipynb` Celda 3), `StratifiedKFold` (Celda 3), los 4 estimadores candidatos (Celda 3), `RandomizedSearchCV` (Celda 6) y `permutation_importance` (Celda 10).
- **Dashboard Interactivo (`app.py`):** Implementado en Streamlit + Plotly con 4 pestañas (*Resumen Ejecutivo*, *Factores y Diagnóstico*, *Simulador de Cliente* y *Gestión Preventiva y Modelo*), slider dinámico de umbral, filtros de cartera y exportación CSV de cartera priorizada.
