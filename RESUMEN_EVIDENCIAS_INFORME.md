# Resumen Completo de Evidencias Técnicas para Informe — Grupo 21 (Solemne III)

**Proyecto:** Sistema de Alerta Temprana de Mora Crediticia (*Default of Credit Card Clients*)  
**Metodología:** CRISP-DM 1.0 (Requisitos `1.1` a `9.6` de la rúbrica USS)  
**Semilla aleatoria obligatoria:** `21` (`n_jobs = 1`) en todo proceso estocástico  
**Destinatario de negocio:** Jefe de Riesgo Crediticio  
**Integrantes Grupo 21:** Luis Vergara, Sebastián Flores, Clemente Mera, Alejandro Carvajal  

---

## Sección 1: Comprensión del Negocio (`1.1` – `1.5`, `Cuaderno 1, Celda 1`)

- **1.1 Preguntas CRISP-DM:** (1) *Determine Business Objectives*: anticipar cesación de pagos mediante cobranza preventiva y control de cupos, dado que omitir a un moroso cuesta ~5x frente a una falsa alarma preventiva; (2) *Assess Situation*: `30.000` registros UCI (ID 350, abril–septiembre 2005) sin nulos, muestra estratificada 80% (`24.000` filas, `SEMILLA=21`, `n_jobs=1`); (3) *Determine Data Mining Goals*: clasificador binario supervisado sobre `DEFAULT = 1` con `ROC-AUC >= 0,76` y `Recall >= 0,70` calibrado bajo costos `5:1` (`Cuaderno 1, Celda 1`).
- **1.2 Contexto organizacional:** Cierre mensual de cartera de tarjetas de crédito consolidando 6 meses de historial de pagos, facturación y cupo para segmentar y priorizar cobranza preventiva antes del vencimiento siguiente (`Cuaderno 1, Celda 1`).
- **1.3 Usuario y decisión:** **Jefe de Riesgo Crediticio**; priorizar cobranza preventiva y congelar aumentos o reducir cupos cuando `P(DEFAULT=1 | X) >= τ*` (`Cuaderno 1, Celda 1`).
- **1.4 Pregunta analítica formal:** Clasificación supervisada binaria para estimar `P(DEFAULT = 1)` dados `LIMIT_BAL`, perfil sociodemográfico, `PAY_0..6`, `BILL_AMT1..6`, `PAY_AMT1..6` y variables derivadas (`Cuaderno 1, Celda 1`).
- **1.5 Criterios de éxito previos:** Primario **`Recall (Clase 1) >= 0,70`** (asimetría `FN:FP = 5:1`); Secundario **`ROC-AUC >= 0,76`** y `PR-AUC > 0,221` (`Cuaderno 1, Celda 1`).

---

## Sección 2: Comprensión de los Datos (`2.1` – `2.7`, `Cuaderno 1, Celdas 3–20`)

### 2.1–2.2 Ficha Técnica Oficial (`Cuaderno 1, Celdas 3 y 4`)
- **Dataset:** *Default of Credit Card Clients* (UCI Machine Learning Repository, **ID 350**; I-Cheng Yeh y Che-hui Lien, 2009; DOI: `10.24432/C55S3H`).
- **Dimensiones originales:** `30.000` clientes en Taiwán (abril–septiembre 2005) × `25` columnas (`ID`, `23` predictoras en `NT$` y `DEFAULT`, renombrada desde `default payment next month`), descargado vía `ucimlrepo` y respaldado en `data/datos_crudos_uci350.csv`.

### 2.7 Muestreo Estratificado del 80% (`random_state = 21`, `Cuaderno 1, Celdas 5 y 6`)
Se extrajo una submuestra estratificada del **80%** (`data/muestra_80_grupo21.csv`) usando `DEFAULT` como variable de estratificación para preservar exactamente la prevalencia real (`22,12%`):

| Clase `DEFAULT` | Población Original (`n=30.000`) | Proporción Original (%) | Muestra 80% (`n=24.000`) | Proporción Muestra (%) |
| :--- | ---: | ---: | ---: | ---: |
| `0` — Sin Mora (Cumplidor) | 23.364 | 77,88% | 18.691 | 77,88% |
| `1` — Con Mora (Default) | 6.636 | 22,12% | 5.309 | 22,12% |
| **Total** | **30.000** | **100,00%** | **24.000** | **100,00%** |

### 2.3 Diccionario de las 24 Variables (`LIMIT_BAL` a `DEFAULT`, `Cuaderno 1, Celdas 7 y 8`)
En `Cuaderno 1, Celda 8` se documentan programáticamente las 24 variables de análisis (`int64`, **`0,00%` faltantes** en todas):
- `LIMIT_BAL` (Numérica continua): Cupo crediticio otorgado (`NT$`).
- `SEX`, `EDUCATION`, `MARRIAGE` (Categóricas nominales) y `AGE` (Numérica discreta): Perfil sociodemográfico (`EDUCATION {0,5,6}` y `MARRIAGE {0}` no documentados).
- `PAY_0, PAY_2..PAY_6` (Ordinales / estado de pago abr–sep 2005): `-2` sin consumo, `-1` al día, `0` revolvente al día, `>=1` meses de atraso.
- `BILL_AMT1..BILL_AMT6` (Numéricas continuas): Monto facturado mensual (`NT$`, abr–sep 2005).
- `PAY_AMT1..PAY_AMT6` (Numéricas continuas): Monto efectivamente pagado mensual (`NT$`, abr–sep 2005).
- `DEFAULT` (Binaria objetivo): Incumplimiento al mes siguiente (`1` Mora, `0` Sin Mora).

### 2.4 Auditoría de Calidad, Hallazgos EDA y Outliers IQR (`Cuaderno 1, Celdas 10–19`)

| Indicador de Calidad (`n=24.000`, `Cuaderno 1, Celda 10`) | Resultado | Decisión |
| :--- | :--- | :--- |
| Valores faltantes totales | `0` (`0,00%` en 25 columnas) | Sin imputación |
| Filas duplicadas exactas (con `ID`) | `0` | Integridad de clientes confirmada |
| Filas con perfil idéntico (sin `ID` / sin `ID` ni `DEFAULT`) | `23` / `38` | Clientes distintos con cuentas inactivas; se conservan |
| Códigos no documentados `EDUCATION {0,5,6}` / `MARRIAGE {0}` | `263` (`0:9, 5:213, 6:41`) / `43` | Reagrupados en `4` y `3` (*Otros*) en `src/features.py` |
| Registros con `BILL_AMT < 0` / `PAY_AMT < 0` | `1.549` / `0` | Saldos a favor legítimos; cota `>= 0` en razones |

- **Hallazgos EDA (`Cuaderno 1, Celdas 10–19`):** La mediana de cupo en cumplidores es `NT$ 150.000` (media `178.471,78`) frente a `NT$ 90.000` (media `130.841,53`) en morosos. La tasa de mora sube de `12,79%` (`PAY_0 = 0`, `n=11.771`) a `34,11%` (`PAY_0 = 1`, `n=2.949`) y **`68,66%`** (`PAY_0 = 2`, `n=2.128`), y crece monotónicamente de `11,9%` (`0` meses en mora) a `70,4%` (`6` meses). En correlación de Pearson, `PAY_0` exhibe `r = 0,32` y `LIMIT_BAL` `r = -0,15` frente a `DEFAULT`.
- **Outliers por método IQR (`Cuaderno 1, Celda 11`):** `LIMIT_BAL` `130` (`0,54%`, `>525.000`); `AGE` `231` (`0,96%`, `>60,5`); `BILL_AMT1..6` entre `1.902` (`7,92%`) y `2.173` (`9,05%`); `PAY_AMT1..6` entre `2.063` (`8,60%`) y `2.408` (`10,03%`). Se conservan por representar clientes reales de alta línea o pagos totales puntuales.

### 2.5–2.6 Datos Sintéticos y Limitaciones (`Cuaderno 1, Celda 20`)
- **2.5 Sin datos sintéticos:** 100% registros reales anonimizados de Taiwán (abr–sep 2005); no se usa `SMOTE` ni observaciones sintéticas.
- **2.6 Limitaciones:** (1) desfase temporal 2005 (*concept drift*); (2) escala monetaria taiwanesa (`NT$`); (3) ausencia de ingresos declarados, deuda total del sistema y buró externo; (4) `306` códigos no documentados en educación/estado civil.

---

## Sección 3: Preparación de los Datos (`3.1` – `3.6`, `Cuaderno 1, Celdas 21–25`)

- **3.1–3.2 Transformaciones (`Cuaderno 1, Celda 21`):** (1) Muestreo 80% estratificado (`30.000 → 24.000`); (2) Exclusión de `ID` (`25 → 24` cols); (3) Limpieza `EDUCATION {0,5,6}→4` y `MARRIAGE {0}→3`; (4) Resguardo de cotas `LIMIT_BAL>=1`, `PAY_AMT>=0`, `BILL_AMT<0` acotado a `0` solo en ratios; (5) Creación de `3` variables de negocio (`24 → 27` columnas en `data/datos_preparados_grupo21.csv`).
- **3.3 Diagnóstico PCA sin fuga (`Cuaderno 1, Celdas 22 y 23`):** Ajustado exclusivamente sobre Train (`19.200 × 23` numéricas/ordinales post-transformador, `random_state=21`). **`9` componentes alcanzan `82,85%` de varianza acumulada** (`CP1=31,78%`, `CP2=20,10%`, `CP3=6,83%`, `CP4=4,66%`, `CP5=4,27%`, `CP6=4,10%`, `CP7=3,87%`, `CP8=3,72%`, `CP9=3,52%`). **Decisión:** NO usar PCA en el modelo productivo para no sacrificar la explicabilidad ante el Jefe de Riesgo Crediticio.
- **3.4 Ingeniería de Características (`src/features.py`, `Cuaderno 1, Celdas 24–25` y `Cuaderno 2, Celda 10`):**

| Variable Nueva | Media / Mediana Cumplidor (`0`) | Media / Mediana Moroso (`1`) | Interpretación de Riesgo |
| :--- | :---: | :---: | :--- |
| `UTILIZACION_PROM_CUPO` | `0,3520` / `0,2431` | `0,4476` / `0,4634` | Morosos casi duplican mediana de utilización |
| `RATIO_PAGO_FACTURA` | `0,4204` / `0,1126` | `0,2987` / `0,0561` | Morosos amortizan la mitad en mediana |
| `MESES_EN_MORA` | `0,5085` / `0,0000` | `1,9689` / `1,0000` | Morosos acumulan ~`3,9x` más meses en mora |

  - **Ablación en 5-fold CV (`Cuaderno 2, Celda 10`):** Con las 3 nuevas variables (`26` vars): `ROC-AUC = 0,78068`, `PR-AUC = 0,54792`; sin ellas (`23` vars): `ROC-AUC = 0,77775`, `PR-AUC = 0,54471` (ganancia atribuible **`+0,00293` ROC-AUC** y **`+0,00321` PR-AUC**).
- **3.5 Tres decisiones críticas:** (1) Conservar outliers IQR válidos; (2) No usar `SMOTE` y calibrar umbral por costo `5:1`; (3) Reagrupar `306` códigos anómalos en `"Otros"`.
- **3.6 Vigencia:** Se ratifican sin cambios la pregunta analítica (`1.4`) y criterios de éxito (`1.5`).

---

## Sección 4: Modelado (`4.1` – `4.6`, `Cuaderno 2, Celdas 2–12`)

- **4.1–4.3 Validación y `Pipeline` (`Cuaderno 2, Celdas 2–4`):** Partición estratificada `80/20` (`random_state=21`): **`19.200` Train** (`4.247` morosos, `22,12%`) y **`4.800` Test** (`1.062` morosos, `22,12%`). `StratifiedKFold(5, shuffle=True, random_state=21)` y calibración OOF exclusivamente en Train. `Pipeline` unificado: `TransformadorRiesgoCrediticio` + `ColumnTransformer` (`StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`) + clasificador (`n_jobs=1`).
- **4.4–4.5 Comparación en Validación Cruzada 5-Fold (`Cuaderno 2, Celdas 6, 8 y 9`):**

| Modelo (5-fold CV en Train, `n=19.200`) | ROC-AUC (CV) | Std | PR-AUC (CV) | F1 (`τ=0,50`) | Recall (`τ=0,50`) | Precision | Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** (`n_est=200, depth=12`) | 0,7798 | 0,0063 | 0,5449 | 0,4627 | 0,3546 | 0,6656 | 0,8178 |
| **HistGradientBoosting** (base) | 0,7788 | 0,0057 | **0,5462** | 0,4589 | 0,3480 | 0,6741 | **0,8185** |
| **Extra Trees** (`n_est=200, depth=14`) | 0,7748 | 0,0027 | 0,5315 | 0,4214 | 0,3096 | 0,6597 | 0,8119 |
| **Regresión Logística** (`C=1.0`) | 0,7500 | 0,0064 | 0,5043 | 0,3889 | 0,2783 | 0,6459 | 0,8066 |
| **Árbol Simple (`max_depth=3`)** | 0,7475 | 0,0069 | 0,4785 | 0,4465 | 0,3318 | **0,6892** | **0,8185** |
| **DummyClassifier (Mayoritario)** | 0,5000 | 0,0000 | 0,2212 | 0,0000 | 0,0000 | 0,0000 | 0,7788 |

  - **Optimización (`RandomizedSearchCV`, `15` iter, `cv=5`, `roc_auc`, `Cuaderno 2, Celda 9`):** Mejor **`ROC-AUC CV = 0,7807`** (`std=0,0059`) con `learning_rate=0.02`, `max_iter=250`, `max_leaf_nodes=15`, `min_samples_leaf=50`, `l2_regularization=0.5`, `max_bins=255`.
- **4.6 Auditoría de Fuga de Datos (`Cuaderno 2, Celdas 11 y 12`):** Sin `ID` ni `DEFAULT` en `X`, predictores limitados a 6 meses previos, ajuste aislado en Train (`19.200`). Solo **`11` filas (`0,23%`)** de Test comparten tupla exacta de 23 predictores con Train (`DEFAULT {0: 7, 1: 4}`, cuentas inactivas); excluirlas cambia `ROC-AUC` de `0,786999` a `0,787043` (`+0,000044`, sin sesgo optimista).

---

## Sección 5: Evaluación Final (`5.1` – `5.3`, `Cuaderno 2, Celdas 13–17`)

### 5.1 Calibración OOF y Comparativa Oficial en Test (`n=4.800`, `Cuaderno 2, Celda 14`)
Minimizando `C(τ) = 5·FN(τ) + 1·FP(τ)` en OOF (`n=19.200`), el umbral óptimo es **`τ* = 0,16`** (OOF: `Recall=0,7817`, `Precision=0,3553`, `F1=0,4886`, `Costo=10.659`):

| Modelo en Test (`n=4.800`) | Umbral | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1-Score | TP | FP | FN | TN | Costo (`5·FN+FP`) | Alertas (%) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `DummyClassifier` | 0,50 | 0,5000 | 0,2212 | 0,7788 | 0,0000 | 0,0000 | 0,0000 | 0 | 0 | 1.062 | 3.738 | 5.310 | 0,00% |
| `Árbol Simple (max_depth=3)` | 0,50 | 0,7493 | 0,4918 | 0,8188 | 0,6967 | 0,3202 | 0,4387 | 340 | 148 | 722 | 3.590 | 3.758 | 10,17% |
| `Árbol Simple (max_depth=3)` | 0,16 | 0,7493 | 0,4918 | 0,5375 | 0,3025 | 0,8352 | 0,4442 | 887 | 2.045 | 175 | 1.693 | 2.920 | 61,08% |
| `Regresión Logística` | 0,50 | 0,7487 | 0,5156 | 0,8060 | 0,6513 | 0,2655 | 0,3773 | 282 | 151 | 780 | 3.587 | 4.051 | 9,02% |
| `Regresión Logística` | 0,16 | 0,7487 | 0,5156 | 0,6498 | 0,3553 | 0,7156 | 0,4749 | 760 | 1.379 | 302 | 2.359 | 2.889 | 44,56% |
| `HistGradientBoosting Opt.` | 0,50 | **0,7870** | **0,5670** | **0,8196** | 0,6775 | 0,3522 | 0,4634 | 374 | 178 | 688 | 3.560 | 3.618 | 11,50% |
| **`HistGradientBoosting Opt.`** | **0,16** | **0,7870** | **0,5670** | 0,6404 | 0,3581 | **0,7891** | **0,4927** | **838** | 1.502 | **224** | 2.236 | **2.622** | 48,75% |

- **Ahorro operativo:** **`27,53%`** vs umbral `0,50` (`3.618 → 2.622`) y **`50,62%`** vs `DummyClassifier` (`5.310 → 2.622`).

### 5.2 Métricas por Clase (`τ*=0,16`) e Importancia por Permutación (`Cuaderno 2, Celdas 15–16`)

| Clase / Promedio (Test, `n=4.800`) | Precisión | Recall | F1-Score | Soporte |
| :--- | ---: | ---: | ---: | ---: |
| **Clase 0 — Sin Mora** | 0,9089 | 0,5982 | 0,7215 | 3.738 |
| **Clase 1 — En Mora** | 0,3581 | 0,7891 | 0,4927 | 1.062 |
| **Promedio Macro** | 0,6335 | 0,6936 | 0,6071 | 4.800 |
| **Promedio Ponderado** | 0,7871 | 0,6404 | 0,6709 | 4.800 |

- **Importancia por permutación sobre `ROC-AUC` (`Cuaderno 2, Celda 16`):** **1.** `MESES_EN_MORA` (`0,05689`, creada); **2.** `PAY_0` (`0,04350`); **3.** `UTILIZACION_PROM_CUPO` (`0,01164`, creada); **4.** `BILL_AMT1` (`0,01064`); **5.** `RATIO_PAGO_FACTURA` (`0,00344`, creada); **6.** `LIMIT_BAL` (`0,00335`).
- **5.3 Elección final (`Cuaderno 2, Celda 17`):** `HistGradientBoostingClassifier` optimizado con umbral `τ* = 0,16`.

---

## Secciones 6, 7 y 8: Criterios, Decisión Operativa y Revisión Crítica IA (`Cuaderno 2, Celdas 18–20`)

- **6.1 Cumplimiento (`Cuaderno 2, Celda 18`):** `ROC-AUC >= 0,76` (**Sí**, `0,7870`); `Recall Clase 1 >= 0,70` (**Sí**, `0,7891`); `PR-AUC > 0,2212` (**Sí**, `0,5670`, `2,56x` azar); carga operativa de alertas (**Parcialmente**, `48,75%` alertas requiere segmentación escalonada); reproducibilidad (`dif_max = 0,00e+00`, **Sí**).
- **6.2 Limitaciones (`Cuaderno 2, Celda 18`):** Taiwán 2005 (`NT$`), sin ingresos ni buró externo, `1.502` FP en `τ*=0,16`, validación transversal sin prueba *out-of-time*.
- **7.1–7.2 Decisión operativa (`Cuaderno 2, Celda 19`):** Piloto aprobado por **Jefe de Riesgo Crediticio** con `τ* = 0,16` en 4 segmentos (`Bajo <10%`, `Moderado 10–16%`, `Alto 16–60%`, `Crítico >=60%`). Pruebas previas obligatorias: (1) validación *out-of-time* (3–6 meses reales, `PSI < 0,25`); (2) piloto controlado A/B de 60 días (`50/50`).
- **8.1–8.3 Revisión Crítica con IA (`Cuaderno 2, Celda 20`):** Herramienta `Asistente IA / Agente Revisor Técnico` (`2026-12-02`). Observaciones y acciones: (1) **Corregida** contradicción de `633` alertas en `[0,16, 0,20)` que caían en `"1. Bajo"` mediante `obtener_cortes_segmento(0.16)` en `src/features.py` (`0` alertas en `"1. Bajo"`, `Celda 22`); (2) **Aceptada** inclusión de PCA sin fuga (`Cuaderno 1, Celda 22`); (3) **Aceptada** comparativa completa de 4 modelos en Test (`Cuaderno 2, Celda 14`); (4) **Aceptada y mejorada** defensa ante errores en `app.py` (evolucionando de `st.stop()` inicial a bandera no bloqueante `hay_datos_filtrados = not df_f.empty` + validación estricta en `validar_registro_individual` y `validar_y_predecir_csv`).

---

## Sección 9: Producto Interactivo, Pruebas y Despliegue (`9.1` – `9.6`)

- **9.1 Despliegue y trazabilidad (`README.md`, `Cuaderno 2, Celda 22`):** Artefactos serializados (`models/pipeline_riesgo_grupo21.joblib`, `models/metadatos_modelo.json`, `data/predicciones_test_dashboard.csv`, `dif_max = 0,00e+00`). `README.md` documenta ejecución local (`pip install -r requirements.txt`, `streamlit run app.py`) y publicación pública sin credenciales en Streamlit Community Cloud desde repositorio privado.
- **9.2–9.3 Dashboard (`app.py`):** 4 pestañas en español (*Resumen Ejecutivo*, *Factores y Diagnóstico*, *Simulador de Cliente*, *Gestión Preventiva y Modelo*); en Tab 1 bloque expansible con contexto, fuente, hallazgo principal y limitaciones (`9.2`, `9.6`); en Tab 3 selector entre **Formulario Individual** y **Carga de Archivo CSV** con plantilla descargable de 2 filas (`COLUMNAS_BASE`) y salida `DEFAULT_PRED`, `PROBABILIDAD_MORA`, `SEGMENTO_RIESGO`, `ACCION_RECOMENDADA`; en Tab 4 tablas CV, métricas Test y `comparacion_test_modelos`.
- **9.4 Manejo robusto de errores y verificación:** Bandera `hay_datos_filtrados = not df_f.empty` con instrucciones claras y botón **Restablecer filtros** (sin bloquear Tabs 3 y 4); validación de tipos/nulos/dominio en `validar_registro_individual`, `leer_csv_subido` y `validar_y_predecir_csv`. Verificado con `py_compile` (`exit 0`) y `14` escenarios unitarios exitosos (`7` individuales + `7` CSV).
- **9.5 Roles del equipo (`README.md`):** Luis Vergara (Fases 1–2), Sebastián Flores (Fase 3 / `src/features.py`), Clemente Mera (Fases 4–5), Alejandro Carvajal (Fases 6–7 / `app.py` y despliegue).
