# Proyecto Solemne III: Sistema de Alerta Temprana de Mora Crediticia (Grupo 21)

Solución integral de Ciencia de Datos desarrollada bajo la metodología **CRISP-DM** sobre el conjunto de datos *Default of Credit Card Clients* (UCI Machine Learning Repository, ID 350; Yeh & Lien, 2009), orientada al **Jefe de Riesgo Crediticio** de una entidad emisora de tarjetas de crédito.

---

## 👥 Integrantes y Roles — Grupo 21

| Integrante | Rol Principal en el Proyecto (CRISP-DM) |
| :--- | :--- |
| **Luis Vergara** | Entendimiento del Negocio, Análisis Exploratorio de Datos (EDA) y Auditoría de Calidad (Fases 1–2) |
| **Sebastián Flores** | Preparación de Datos e Ingeniería de Características en `src/features.py` (Fase 3) |
| **Clemente Mera** | Entrenamiento, Validación Cruzada Estratificada, Optimización de Hiperparámetros y Calibración de Umbral (Fases 4–5) |
| **Alejandro Carvajal** | Desarrollo del Dashboard Interactivo en Streamlit (`app.py`), Validación de Entradas y Despliegue (Fases 6–7) |

---

## 🎯 Parámetros y Alcance del Proyecto
- **Grupo:** 21 (`random_state=21` en absolutamente todo proceso estocástico).
- **Muestra de trabajo:** Submuestra estratificada del **80%** (`24.000` de `30.000` registros) sobre la variable objetivo `DEFAULT` (originalmente `default payment next month`), particionada en `19.200` clientes de entrenamiento y `4.800` de prueba (Test).
- **Hallazgo principal:** El modelo `HistGradientBoostingClassifier` alcanza `ROC-AUC = 0,787` en Test. Al calibrar el umbral de decisión a `τ* = 0,16` (costo asimétrico `FN = 5x`, `FP = 1x`), la captura de morosos (Recall) sube de `35,2%` a `78,9%` reduciendo el costo operativo esperado en `27,5%`.
- **Idioma:** Todo el código, gráficos, validaciones, documentación y dashboard están redactados en **español**.

---

## 📁 Estructura del Proyecto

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

## 🖥️ Funcionalidades del Dashboard (`app.py`)
1. **📊 Resumen Ejecutivo:** Incluye el contexto bancario, fuente (`UCI ID 350`, muestra `24.000`, Test `4.800`), hallazgo principal, interpretación y limitaciones; además de KPIs dinámicos, histograma de probabilidades, volumen por segmento y curva de sensibilidad OOF.
2. **🔎 Factores y Diagnóstico:** Análisis visual de `MESES_EN_MORA`, matriz de confusión interactiva, dispersión `UTILIZACION_PROM_CUPO` vs `RATIO_PAGO_FACTURA` e importancia por permutación. Si los filtros de la barra lateral dejan la cartera vacía, explica cómo restablecerlos sin bloquear el resto de la aplicación.
3. **🧮 Simulador de Cliente (Individual y Carga CSV):**
   - **Formulario Individual:** Evaluación en tiempo real con validación estricta de rangos (`LIMIT_BAL > 0`, `AGE` entre `18` y `100`, `PAY_AMT >= 0`) y mensajes de error claros ante entradas inválidas.
   - **Carga de Archivo CSV:** Botón de descarga de plantilla válida (`2` filas ejemplo con las `23` columnas de `COLUMNAS_BASE`), validación de archivos vacíos o mal formateados, columnas faltantes, nulos, texto no numérico y valores fuera de dominio, generando `DEFAULT_PRED`, `PROBABILIDAD_MORA`, `SEGMENTO_RIESGO` y `ACCION_RECOMENDADA` descargables en CSV.
4. **📋 Gestión Preventiva y Modelo:** Cartera priorizada exportable y tablas de desempeño técnico (validación cruzada, métricas en Test y comparativa multi-modelo cuando está disponible en los metadatos).

---

## ⚙️ Instalación y Ejecución Local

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

## ☁️ Despliegue en Streamlit Community Cloud (Repositorio Privado con Acceso Público sin Credenciales)

Para publicar la aplicación en la nube manteniendo el código en un repositorio privado de GitHub pero permitiendo el acceso público sin inicio de sesión para evaluación (Requisitos 9.1 y 9.5):

1. **Preparar el repositorio privado en GitHub:**
   - Crea un repositorio **Private** en GitHub y sube la carpeta completa `proyecto_solemne3_grupo21/` verificando que queden versionados `app.py`, `requirements.txt`, `src/features.py`, `models/pipeline_riesgo_grupo21.joblib`, `models/metadatos_modelo.json` y `data/predicciones_test_dashboard.csv`.
   - No se requieren *Secrets* ni claves de API externas, ya que todos los artefactos de inferencia y evaluación residen dentro del repositorio.
2. **Conectar en Streamlit Community Cloud:**
   - Ingresa a [share.streamlit.io](https://share.streamlit.io/) con tu cuenta vinculada a GitHub y autoriza el acceso de Streamlit al repositorio privado correspondiente.
   - Haz clic en **Create app** → selecciona el **repositorio privado**, la rama (`main`) y define `app.py` (o la ruta relativa `proyecto_solemne3_grupo21/app.py` si el repositorio contiene subcarpetas) como **Main file path**.
   - Streamlit instalará automáticamente las versiones fijadas en `requirements.txt`.
3. **Configurar acceso público sin credenciales (*App Sharing*):**
   - Una vez desplegada la aplicación, abre el menú **Manage app / Settings (⚙️) → Sharing**.
   - En la sección **Who can view this app**, selecciona **This app is public and searchable** (acceso público para cualquier persona con el enlace, **sin requerir credenciales ni inicio de sesión** en GitHub o Streamlit).
   - El código fuente permanece **privado** en GitHub mientras la URL pública `https://<tu-app>.streamlit.app` queda abierta para revisión.
4. **Verificación previa a la entrega:**
   - Abre el enlace público `.streamlit.app` en una **ventana privada/incógnito** del navegador (sin sesión activa) y comprueba que carga directamente sin solicitar login, que las 4 pestañas funcionan, y que tanto el simulador individual como la carga de CSV responden correctamente.
