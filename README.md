# Proyecto: Sistema de Alerta Temprana de Mora Crediticia 

Solución integral de Ciencia de Datos desarrollada bajo la metodología **CRISP-DM** sobre el conjunto de datos *Default of Credit Card Clients* (UCI Machine Learning Repository, ID 350; Yeh & Lien, 2009), orientada al **Jefe de Riesgo Crediticio** de una entidad emisora de tarjetas de crédito.

---



## Parámetros y Alcance del Proyecto
- **Grupo:** 21 (`random_state=21` en absolutamente todo proceso estocástico).
- **Muestra de trabajo:** Submuestra estratificada del **80%** (`24.000` de `30.000` registros) sobre la variable objetivo `DEFAULT` (originalmente `default payment next month`), particionada en `19.200` clientes de entrenamiento y `4.800` de prueba (Test).
- **Hallazgo principal:** El modelo `HistGradientBoostingClassifier` alcanza `ROC-AUC = 0,787` en Test. Al calibrar el umbral de decisión a `τ* = 0,16` (costo asimétrico `FN = 5x`, `FP = 1x`), la captura de morosos (Recall) sube de `35,2%` a `78,9%` reduciendo el costo operativo esperado en `27,5%`.


---

## Estructura del Proyecto

```text
proyecto_solemne3_grupo21/
├── data/                              # Datos crudos UCI, muestra 80%, datos preparados y predicciones Test
├── models/                            # Pipeline serializado (.joblib) y metadatos JSON de evaluación
├── src/
│   └── features.py                    # Transformador scikit-learn (limpieza + 3 variables nuevas)
├── 01_EDA_y_Preparacion.ipynb         # Fases 1, 2 y 3 de CRISP-DM (ejecutado con salidas visibles)
├── 02_Modelado_y_Evaluacion.ipynb     # Fases 4, 5, 6 y 7 de CRISP-DM (ejecutado con salidas visibles)
├── app.py                             # Dashboard interactivo en Streamlit + Plotly (4 pestañas)
├── requirements.txt                   # Dependencias exactas para ejecución local y Streamlit Community Cloud
├── README.md                          # Guía de equipo, instalación local y despliegue público
└── RESUMEN_EVIDENCIAS_INFORME.md      # Reporte técnico con tablas, métricas y citas exactas de celdas
```

---

## Funcionalidades del Dashboard (`app.py`)
1. **Resumen Ejecutivo:** Incluye el contexto bancario, fuente (`UCI ID 350`, muestra `24.000`, Test `4.800`), hallazgo principal, interpretación y limitaciones; además de KPIs dinámicos, histograma de probabilidades, volumen por segmento y curva de sensibilidad OOF.
2. **Factores y Diagnóstico:** Análisis visual de `MESES_EN_MORA`, matriz de confusión interactiva, dispersión `UTILIZACION_PROM_CUPO` vs `RATIO_PAGO_FACTURA` e importancia por permutación. Si los filtros de la barra lateral dejan la cartera vacía, explica cómo restablecerlos sin bloquear el resto de la aplicación.
3. **Simulador de Cliente (Individual y Carga CSV):**
   - **Formulario Individual:** Evaluación en tiempo real con validación estricta de rangos (`LIMIT_BAL > 0`, `AGE` entre `18` y `100`, `PAY_AMT >= 0`) y mensajes de error claros ante entradas inválidas.
   - **Carga de Archivo CSV:** Botón de descarga de plantilla válida (`2` filas ejemplo con las `23` columnas de `COLUMNAS_BASE`), validación de archivos vacíos o mal formateados, columnas faltantes, nulos, texto no numérico y valores fuera de dominio, generando `DEFAULT_PRED`, `PROBABILIDAD_MORA`, `SEGMENTO_RIESGO` y `ACCION_RECOMENDADA` descargables en CSV.
4. **Gestión Preventiva y Modelo:** Cartera priorizada exportable y tablas de desempeño técnico (validación cruzada, métricas en Test y comparativa multi-modelo cuando está disponible en los metadatos).

---

##  Instalación y Ejecución Local

### 1. Ubicarse en el directorio del proyecto
```bash
cd proyecto_solemne3_grupo21
```

### 2. Crear un entorno virtual e instalar dependencias
**En Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**En macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Ejecutar el Dashboard Interactivo (Streamlit)
Los artefactos preentrenados (`models/pipeline_riesgo_grupo21.joblib`, `models/metadatos_modelo.json` y `data/predicciones_test_dashboard.csv`) ya se encuentran generados y listos en el repositorio:
```bash
streamlit run app.py
```
Luego abre en tu navegador la URL indicada en consola (por defecto `http://localhost:8501`).

### 4. Re-ejecutar los Cuadernos CRISP-DM (opcional)
Si deseas reproducir todo el flujo desde la descarga del dataset UCI hasta el entrenamiento y exportación de artefactos:
```bash
jupyter nbconvert --to notebook --execute --inplace 01_EDA_y_Preparacion.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_Modelado_y_Evaluacion.ipynb
```

---


