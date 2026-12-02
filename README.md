# Proyecto Solemne III: Sistema de Alerta Temprana de Mora Crediticia (Grupo 21)

Solución integral de Ciencia de Datos desarrollada bajo la metodología **CRISP-DM** sobre el conjunto de datos *Default of Credit Card Clients* (UCI Machine Learning Repository, ID 350; Yeh & Lien, 2009), orientada al **Jefe de Riesgo Crediticio** de una entidad emisora de tarjetas de crédito.

---

## 🎯 Parámetros del Proyecto
- **Grupo:** 21 (`random_state=21` en absolutamente todo proceso estocástico).
- **Muestra de trabajo:** Submuestra estratificada del **80%** (`24.000` de `30.000` registros) sobre la variable objetivo `DEFAULT` (originalmente `default payment next month`).
- **Enfoque:** Clasificación supervisada binaria para priorizar cobranza preventiva, ajustar cupos y simular riesgo individual en tiempo real.
- **Idioma:** Todo el código, gráficos, documentación y dashboard están redactados en **español**.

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
├── app.py                             # Dashboard interactivo en Streamlit + Plotly
├── requirements.txt                   # Dependencias exactas para ejecución local y Streamlit Community Cloud
├── README.md                          # Guía de instalación y ejecución
└── RESUMEN_EVIDENCIAS_INFORME.md      # Reporte técnico con tablas, métricas y citas exactas de celdas
```

---

## ⚙️ Instalación y Ejecución Local

### 1. Clonar o ubicarse en el directorio del proyecto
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
Los artefactos preentrenados (`models/pipeline_riesgo_grupo21.joblib`, `models/metadatos_modelo.json` y `data/predicciones_test_dashboard.csv`) ya se encuentran generados y listos:
```bash
streamlit run app.py
```
Luego abre en tu navegador la URL indicada (por defecto `http://localhost:8501`).

### 4. Re-ejecutar los Cuadernos CRISP-DM (opcional)
Si deseas reproducir todo el flujo desde la descarga del dataset UCI hasta el entrenamiento y exportación de artefactos:
```bash
jupyter nbconvert --to notebook --execute --inplace 01_EDA_y_Preparacion.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_Modelado_y_Evaluacion.ipynb
```

---

## ☁️ Despliegue en Streamlit Community Cloud
1. Sube la carpeta completa `proyecto_solemne3_grupo21/` a un repositorio de GitHub (asegurando incluir `models/`, `data/predicciones_test_dashboard.csv`, `src/features.py`, `app.py` y `requirements.txt`).
2. En [share.streamlit.io](https://share.streamlit.io/), selecciona el repositorio, rama principal y define `app.py` como archivo principal (*Main file path*).
3. Streamlit Community Cloud instalará automáticamente las dependencias exactas definidas en `requirements.txt`.
