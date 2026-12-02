"""
Dashboard Interactivo de Riesgo Crediticio — Grupo 21 (Solemne III)
Metodología CRISP-DM | Dataset: Default of Credit Card Clients (UCI ID 350)

Orientado al Jefe de Riesgo Crediticio para priorizar cobranza preventiva,
calibrar el umbral de decisión y simular el riesgo individual y por lotes.
"""

from __future__ import annotations

import io
import json
import sys
from collections.abc import Mapping
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Asegurar resolución del módulo src.features al deserializar el Pipeline
RAIZ_PROYECTO = Path(__file__).resolve().parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from src.features import (  # noqa: E402
    COLUMNAS_BASE,
    COLUMNAS_BILL,
    COLUMNAS_PAY,
    COLUMNAS_PAY_AMT,
    NUEVAS_VARIABLES,
    clasificar_riesgo_cliente,
    obtener_cortes_segmento,
)

RUTA_MODELO = RAIZ_PROYECTO / "models" / "pipeline_riesgo_grupo21.joblib"
RUTA_METADATOS = RAIZ_PROYECTO / "models" / "metadatos_modelo.json"
RUTA_PREDICCIONES = RAIZ_PROYECTO / "data" / "predicciones_test_dashboard.csv"

MAX_ERRORES_DETALLE_CSV = 25

MAPA_SEXO = {1: "Hombre", 2: "Mujer"}
MAPA_EDUCACION = {
    1: "Posgrado",
    2: "Universidad",
    3: "Secundaria",
    4: "Otros",
}
MAPA_ESTADO_CIVIL = {
    1: "Casado/a",
    2: "Soltero/a",
    3: "Otros",
}

ESPECIFICACION_CAMPOS: dict[str, dict] = {
    "LIMIT_BAL": {
        "nombre": "Cupo Crediticio",
        "entero": False,
        "min_exclusivo": 0.0,
        "rango_txt": "número mayor a 0 NT$ (p. ej., 10.000 a 1.000.000)",
    },
    "SEX": {
        "nombre": "Sexo",
        "entero": True,
        "valores": {1, 2},
        "rango_txt": "entero permitido {1: Hombre, 2: Mujer}",
    },
    "EDUCATION": {
        "nombre": "Nivel Educacional",
        "entero": True,
        "valores": {0, 1, 2, 3, 4, 5, 6},
        "rango_txt": "entero entre 0 y 6 (1=Posgrado, 2=Universidad, 3=Secundaria, 4/0/5/6=Otros)",
    },
    "MARRIAGE": {
        "nombre": "Estado Civil",
        "entero": True,
        "valores": {0, 1, 2, 3},
        "rango_txt": "entero entre 0 y 3 (1=Casado/a, 2=Soltero/a, 3/0=Otros)",
    },
    "AGE": {
        "nombre": "Edad",
        "entero": True,
        "min": 18,
        "max": 100,
        "rango_txt": "entero entre 18 y 100 años",
    },
    **{
        col: {
            "nombre": f"Historial de Pago ({col})",
            "entero": True,
            "min": -2,
            "max": 9,
            "rango_txt": "entero entre -2 y 9 (-2=Sin consumo, -1=Al día, 0=Revolvente, 1..9=Meses atraso)",
        }
        for col in COLUMNAS_PAY
    },
    **{
        col: {
            "nombre": f"Facturación ({col})",
            "entero": False,
            "rango_txt": "número finito en NT$ (puede ser negativo si existe saldo a favor)",
        }
        for col in COLUMNAS_BILL
    },
    **{
        col: {
            "nombre": f"Monto de Pago ({col})",
            "entero": False,
            "min": 0.0,
            "rango_txt": "número mayor o igual a 0 NT$",
        }
        for col in COLUMNAS_PAY_AMT
    },
}


@st.cache_resource
def cargar_modelo():
    """Carga el Pipeline entrenado desde models/pipeline_riesgo_grupo21.joblib."""
    return joblib.load(RUTA_MODELO)


@st.cache_data
def cargar_metadatos() -> dict:
    """Carga metadatos y métricas oficiales del modelo."""
    with open(RUTA_METADATOS, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def cargar_predicciones_test() -> pd.DataFrame:
    """Carga las predicciones del conjunto Test (4.800 clientes) con etiquetas legibles."""
    df = pd.read_csv(RUTA_PREDICCIONES)
    df["SEXO_TXT"] = df["SEX"].map(MAPA_SEXO).fillna("Otro")
    df["EDUCACION_TXT"] = df["EDUCATION"].map(MAPA_EDUCACION).fillna("Otros")
    df["ESTADO_CIVIL_TXT"] = df["MARRIAGE"].map(MAPA_ESTADO_CIVIL).fillna("Otros")
    df["ESTADO_REAL"] = df["DEFAULT"].map({0: "Sin Mora (0)", 1: "En Mora (1)"})
    return df


def recomendar_accion(probabilidad: float, umbral: float) -> tuple[str, str, str]:
    """Delega en src.features.clasificar_riesgo_cliente para mantener lógica única."""
    return clasificar_riesgo_cliente(probabilidad, umbral, incluir_rangos=True)


def _validar_valor_campo(
    col: str, valor_crudo, prefijo_fila: str = ""
) -> tuple[bool, float | int | None, str | None]:
    """Valida tipo numérico, finitud y dominio de un campo perteneciente a COLUMNAS_BASE."""
    spec = ESPECIFICACION_CAMPOS[col]
    nombre = spec["nombre"]
    rango_txt = spec["rango_txt"]

    if valor_crudo is None or (isinstance(valor_crudo, str) and valor_crudo.strip() == ""):
        return (
            False,
            None,
            f"{prefijo_fila}{nombre} ({col}): valor vacío o nulo. Ingrese un {rango_txt}.",
        )

    if isinstance(valor_crudo, (bool, np.bool_)):
        return (
            False,
            None,
            f"{prefijo_fila}{nombre} ({col}): el valor booleano '{valor_crudo}' no es válido. Ingrese un {rango_txt}.",
        )

    try:
        if pd.isna(valor_crudo):
            return (
                False,
                None,
                f"{prefijo_fila}{nombre} ({col}): contiene valor nulo/NaN. Ingrese un {rango_txt}.",
            )
    except (TypeError, ValueError):
        pass

    try:
        texto_o_num = valor_crudo.strip() if isinstance(valor_crudo, str) else valor_crudo
        num = float(texto_o_num)
    except (TypeError, ValueError):
        return (
            False,
            None,
            f"{prefijo_fila}{nombre} ({col}): '{valor_crudo}' no es un valor numérico válido. Reemplácelo por un {rango_txt}.",
        )

    if not np.isfinite(num):
        return (
            False,
            None,
            f"{prefijo_fila}{nombre} ({col}): valor no finito ('{valor_crudo}'). Ingrese un {rango_txt}.",
        )

    if spec.get("entero"):
        if not num.is_integer():
            return (
                False,
                None,
                f"{prefijo_fila}{nombre} ({col}): el valor {num} debe ser un entero ({rango_txt}).",
            )
        val_limpio: int | float = int(num)
    else:
        val_limpio = float(num)

    if "valores" in spec and val_limpio not in spec["valores"]:
        return (
            False,
            None,
            f"{prefijo_fila}{nombre} ({col}): valor {val_limpio} fuera de dominio. Corrija a un {rango_txt}.",
        )
    if "min_exclusivo" in spec and val_limpio <= spec["min_exclusivo"]:
        return (
            False,
            None,
            f"{prefijo_fila}{nombre} ({col}): valor {val_limpio:g} fuera de rango. Debe ser un {rango_txt}.",
        )
    if "min" in spec and val_limpio < spec["min"]:
        return (
            False,
            None,
            f"{prefijo_fila}{nombre} ({col}): valor {val_limpio:g} fuera de rango. Debe ser un {rango_txt}.",
        )
    if "max" in spec and val_limpio > spec["max"]:
        return (
            False,
            None,
            f"{prefijo_fila}{nombre} ({col}): valor {val_limpio:g} fuera de rango. Debe ser un {rango_txt}.",
        )

    return True, val_limpio, None


def validar_registro_individual(
    registro: Mapping | pd.Series | pd.DataFrame,
) -> tuple[bool, list[str], pd.DataFrame | None]:
    """
    Valida un registro individual frente al esquema y dominio de COLUMNAS_BASE.

    Retorna:
        (es_valido, lista_errores, dataframe_limpio_1_fila | None)
    """
    if isinstance(registro, pd.DataFrame):
        if len(registro) != 1:
            return (
                False,
                ["El registro individual debe contener exactamente 1 fila para evaluarse."],
                None,
            )
        datos = registro.iloc[0].to_dict()
    elif isinstance(registro, pd.Series):
        datos = registro.to_dict()
    elif isinstance(registro, Mapping):
        datos = dict(registro)
    else:
        return (
            False,
            ["Formato de entrada inválido. Se esperaba un diccionario con las 23 columnas requeridas."],
            None,
        )

    errores: list[str] = []
    faltantes = [c for c in COLUMNAS_BASE if c not in datos]
    if faltantes:
        errores.append(
            f"Faltan columnas obligatorias en el registro: {', '.join(faltantes)}. "
            "Complete las 23 variables base del cliente."
        )

    fila_limpia: dict[str, int | float] = {}
    for col in COLUMNAS_BASE:
        if col not in datos:
            continue
        ok, val_limpio, msg_err = _validar_valor_campo(col, datos[col])
        if ok and val_limpio is not None:
            fila_limpia[col] = val_limpio
        elif msg_err:
            errores.append(msg_err)

    if errores:
        return False, errores, None

    return True, [], pd.DataFrame([fila_limpia], columns=COLUMNAS_BASE)


def generar_plantilla_csv() -> pd.DataFrame:
    """Genera una plantilla válida con 2 filas ejemplo y las 23 columnas de COLUMNAS_BASE."""
    ejemplos = [
        {
            "LIMIT_BAL": 180000,
            "SEX": 2,
            "EDUCATION": 2,
            "MARRIAGE": 2,
            "AGE": 34,
            "PAY_0": -1,
            "PAY_2": -1,
            "PAY_3": -1,
            "PAY_4": 0,
            "PAY_5": 0,
            "PAY_6": 0,
            "BILL_AMT1": 25000,
            "BILL_AMT2": 22500,
            "BILL_AMT3": 21000,
            "BILL_AMT4": 19500,
            "BILL_AMT5": 18000,
            "BILL_AMT6": 16500,
            "PAY_AMT1": 25000,
            "PAY_AMT2": 22500,
            "PAY_AMT3": 21000,
            "PAY_AMT4": 19500,
            "PAY_AMT5": 18000,
            "PAY_AMT6": 16500,
        },
        {
            "LIMIT_BAL": 50000,
            "SEX": 1,
            "EDUCATION": 3,
            "MARRIAGE": 1,
            "AGE": 26,
            "PAY_0": 2,
            "PAY_2": 2,
            "PAY_3": 3,
            "PAY_4": 2,
            "PAY_5": 1,
            "PAY_6": 0,
            "BILL_AMT1": 48000,
            "BILL_AMT2": 47000,
            "BILL_AMT3": 46000,
            "BILL_AMT4": 44500,
            "BILL_AMT5": 43000,
            "BILL_AMT6": 41000,
            "PAY_AMT1": 0,
            "PAY_AMT2": 500,
            "PAY_AMT3": 0,
            "PAY_AMT4": 1000,
            "PAY_AMT5": 1000,
            "PAY_AMT6": 1500,
        },
    ]
    return pd.DataFrame(ejemplos, columns=COLUMNAS_BASE)


def leer_csv_subido(archivo_subido) -> tuple[pd.DataFrame | None, str | None]:
    """Lee de forma segura un archivo CSV subido en Streamlit detectando archivos vacíos o corruptos."""
    if archivo_subido is None:
        return None, "No se seleccionó ningún archivo CSV."

    try:
        contenido = (
            archivo_subido.getvalue()
            if hasattr(archivo_subido, "getvalue")
            else archivo_subido.read()
        )
    except Exception as exc:
        return None, f"No fue posible leer el archivo subido ({exc}). Verifique que sea un CSV válido."

    if isinstance(contenido, str):
        texto = contenido
    else:
        if not contenido or len(contenido.strip()) == 0:
            return (
                None,
                "El archivo CSV está vacío (0 bytes). Descargue la plantilla de ejemplo, "
                "agregue registros válidos y vuelva a subirlo.",
            )
        texto = None
        for codificacion in ("utf-8-sig", "latin-1"):
            try:
                texto = contenido.decode(codificacion)
                break
            except UnicodeDecodeError:
                continue
        if texto is None:
            return (
                None,
                "El archivo no tiene una codificación de texto CSV válida (UTF-8 o Latin-1). "
                "Exporte nuevamente el archivo en formato CSV UTF-8 delimitado por comas.",
            )

    if not texto.strip():
        return (
            None,
            "El archivo CSV no contiene texto ni encabezados. Descargue la plantilla válida como base.",
        )

    try:
        df = pd.read_csv(io.StringIO(texto))
    except pd.errors.EmptyDataError:
        return (
            None,
            "El archivo CSV está vacío o carece de encabezados. Descargue la plantilla válida como base.",
        )
    except pd.errors.ParserError as exc:
        return (
            None,
            f"El archivo CSV está mal formateado y no pudo procesarse ({exc}). "
            "Verifique que utilice comas (,) como separador de columnas y que todas las filas tengan la misma estructura.",
        )
    except Exception as exc:
        return (
            None,
            f"Error al interpretar el archivo CSV ({exc}). Use la plantilla descargable para asegurar el formato correcto.",
        )

    df.columns = [str(col).strip() for col in df.columns]
    return df, None


def validar_y_predecir_csv(
    df_csv: pd.DataFrame | None, modelo, umbral: float
) -> tuple[bool, list[str], pd.DataFrame | None]:
    """
    Valida estructura, tipos numéricos, nulos y dominio de un DataFrame cargado desde CSV,
    y calcula la predicción de mora para los registros válidos.

    Retorna:
        (sin_errores, lista_mensajes_error, df_predicciones | None)
    """
    if df_csv is None or not isinstance(df_csv, pd.DataFrame):
        return (
            False,
            [
                "No se recibió una tabla CSV válida o el archivo está vacío. "
                "Descargue la plantilla de ejemplo e intente nuevamente."
            ],
            None,
        )

    if len(df_csv.columns) == 0 or df_csv.empty:
        return (
            False,
            [
                "El archivo CSV está vacío o no contiene filas de clientes para evaluar. "
                "Incluya al menos 1 fila de datos con las 23 columnas de la plantilla."
            ],
            None,
        )

    if len(df_csv.columns) == 1 and (";" in str(df_csv.columns[0]) or "\t" in str(df_csv.columns[0])):
        return (
            False,
            [
                "El archivo parece estar delimitado por punto y coma (';') o tabulaciones en vez de comas (','). "
                "Exporte el CSV delimitado por comas (UTF-8) respetando las 23 columnas de la plantilla."
            ],
            None,
        )

    faltantes = [c for c in COLUMNAS_BASE if c not in df_csv.columns]
    if faltantes:
        return (
            False,
            [
                f"Faltan {len(faltantes)} columna(s) obligatoria(s) en el archivo CSV: {', '.join(faltantes)}. "
                "Corrija los encabezados para incluir exactamente las 23 columnas requeridas "
                "(puede usar el botón de plantilla descargable como referencia)."
            ],
            None,
        )

    errores_detallados: list[str] = []
    total_errores = 0
    filas_con_error = 0
    filas_validas: list[dict[str, int | float]] = []
    indices_fila_csv: list[int] = []

    df_sub = df_csv[COLUMNAS_BASE].reset_index(drop=True)
    for idx_fila, registro in enumerate(df_sub.to_dict(orient="records"), start=1):
        fila_limpia: dict[str, int | float] = {}
        fila_tiene_error = False
        for col in COLUMNAS_BASE:
            ok, val_limpio, msg_err = _validar_valor_campo(
                col, registro[col], prefijo_fila=f"Fila {idx_fila}: "
            )
            if ok and val_limpio is not None:
                fila_limpia[col] = val_limpio
            else:
                fila_tiene_error = True
                total_errores += 1
                if msg_err and len(errores_detallados) < MAX_ERRORES_DETALLE_CSV:
                    errores_detallados.append(msg_err)
        if fila_tiene_error:
            filas_con_error += 1
        else:
            filas_validas.append(fila_limpia)
            indices_fila_csv.append(idx_fila)

    if total_errores > len(errores_detallados):
        errores_detallados.append(
            f"... y {total_errores - len(errores_detallados)} error(es) adicional(es) "
            f"distribuidos en {filas_con_error} fila(s) con datos inválidos."
        )

    if not filas_validas:
        return False, errores_detallados, None

    df_validos = pd.DataFrame(filas_validas, columns=COLUMNAS_BASE)
    probabilidades = modelo.predict_proba(df_validos)[:, 1]
    umbral_f = float(umbral)
    predicciones = (probabilidades >= umbral_f).astype(int)
    segmentos = [recomendar_accion(float(p), umbral_f)[0] for p in probabilidades]
    acciones = [recomendar_accion(float(p), umbral_f)[1] for p in probabilidades]

    df_resultado = pd.DataFrame(
        {
            "FILA_CSV": indices_fila_csv,
            "DEFAULT_PRED": predicciones,
            "PROBABILIDAD_MORA": np.round(probabilidades, 4),
            "SEGMENTO_RIESGO": segmentos,
            "ACCION_RECOMENDADA": acciones,
        }
    )
    df_resultado = pd.concat([df_resultado, df_validos.reset_index(drop=True)], axis=1)

    return len(errores_detallados) == 0, errores_detallados, df_resultado


def _restablecer_filtros(
    opciones_edu: list[str],
    opciones_est: list[str],
    cupo_min: int,
    cupo_max: int,
) -> None:
    """Restablece los filtros de la barra lateral a sus rangos completos."""
    st.session_state["filtro_edu"] = opciones_edu
    st.session_state["filtro_est"] = opciones_est
    st.session_state["filtro_cupo"] = (cupo_min, cupo_max)
    st.session_state["filtro_mora"] = (0, 6)


def _mostrar_aviso_filtros_vacios() -> None:
    """Explica claramente cómo restablecer filtros cuando df_f está vacío sin detener la app."""
    st.warning(
        "**No existen clientes en la cartera Test que coincidan con los filtros seleccionados.**\n\n"
        "Para restablecer los filtros desde la barra lateral izquierda:\n"
        "1. Haga clic en el botón **«🔄 Restablecer filtros de cartera»**, o manualmente:\n"
        "2. Seleccione al menos una opción en **Nivel Educacional** y **Estado Civil**, y amplíe los "
        "deslizadores de **Rango de Cupo Crediticio (NT$)** y **Meses en Mora**.\n\n"
        "*Nota: El **Simulador de Cliente** (pestaña 3) y la **Evidencia Técnica del Modelo** (pestaña 4) "
        "continúan funcionando con normalidad.*"
    )


def main() -> None:
    st.set_page_config(
        page_title="Riesgo Crediticio | Grupo 21 - Solemne III",
        page_icon="💳",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if not (RUTA_MODELO.exists() and RUTA_METADATOS.exists() and RUTA_PREDICCIONES.exists()):
        st.error(
            "Faltan artefactos del modelo o datos de evaluación. "
            "Ejecute primero los cuadernos 01_EDA_y_Preparacion.ipynb y 02_Modelado_y_Evaluacion.ipynb."
        )
        st.stop()

    modelo = cargar_modelo()
    metadatos = cargar_metadatos()
    df_base = cargar_predicciones_test()

    umbral_sugerido = float(metadatos["umbral_optimo_negocio"])
    costo_fn = float(metadatos.get("costo_fn_relativo", 5.0))
    costo_fp = float(metadatos.get("costo_fp_relativo", 1.0))

    # --- Encabezado Ejecutivo ---
    st.title("💳 Sistema de Alerta Temprana de Mora Crediticia — Grupo 21")
    st.caption(
        "Evaluación Solemne III (Metodología CRISP-DM) | "
        "Dataset UCI ID 350 (*Default of Credit Card Clients*) | "
        f"Semilla aleatoria: `{metadatos['semilla_aleatoria']}` | "
        f"Modelo ganador: **{metadatos['modelo_ganador']}**"
    )

    opciones_edu = sorted(df_base["EDUCACION_TXT"].unique().tolist())
    opciones_est = sorted(df_base["ESTADO_CIVIL_TXT"].unique().tolist())
    cupo_min, cupo_max = int(df_base["LIMIT_BAL"].min()), int(df_base["LIMIT_BAL"].max())

    st.session_state.setdefault("filtro_edu", opciones_edu)
    st.session_state.setdefault("filtro_est", opciones_est)
    st.session_state.setdefault("filtro_cupo", (cupo_min, cupo_max))
    st.session_state.setdefault("filtro_mora", (0, 6))

    # --- Barra Lateral: Calibración y Filtros ---
    with st.sidebar:
        st.header("🎛️ Panel de Control de Riesgo")
        umbral_activo = st.slider(
            "Umbral de Decisión para Alerta (τ)",
            min_value=0.15,
            max_value=0.65,
            value=umbral_sugerido,
            step=0.01,
            help=(
                f"Umbral óptimo de negocio calculado en OOF (Train): {umbral_sugerido:.2f} "
                f"(minimiza Costo = {costo_fn:.0f}·FN + {costo_fp:.0f}·FP)."
            ),
        )
        st.info(
            f"**Umbral óptimo sugerido:** `{umbral_sugerido:.2f}`\n\n"
            f"Criterio de costo: **FN = {costo_fn:.0f}x**, **FP = {costo_fp:.0f}x**."
        )

        st.divider()
        st.subheader("🔍 Filtros de Cartera (Test: 4.800)")

        sel_edu = st.multiselect("Nivel Educacional", opciones_edu, key="filtro_edu")
        sel_est = st.multiselect("Estado Civil", opciones_est, key="filtro_est")
        rango_cupo = st.slider(
            "Rango de Cupo Crediticio (NT$)",
            min_value=cupo_min,
            max_value=cupo_max,
            step=10000,
            key="filtro_cupo",
        )
        rango_mora = st.slider(
            "Meses en Mora (últimos 6 meses)",
            min_value=0,
            max_value=6,
            key="filtro_mora",
        )
        st.button(
            "🔄 Restablecer filtros de cartera",
            on_click=_restablecer_filtros,
            args=(opciones_edu, opciones_est, cupo_min, cupo_max),
            width="stretch",
        )

    # Aplicar filtros a la cartera de evaluación sin bloquear pestañas independientes
    mascara = (
        df_base["EDUCACION_TXT"].isin(sel_edu)
        & df_base["ESTADO_CIVIL_TXT"].isin(sel_est)
        & df_base["LIMIT_BAL"].between(rango_cupo[0], rango_cupo[1])
        & df_base["MESES_EN_MORA"].between(rango_mora[0], rango_mora[1])
    )
    df_f = df_base[mascara].copy()
    hay_datos_filtrados = not df_f.empty

    with st.sidebar:
        if hay_datos_filtrados:
            st.caption(f"Registros filtrados activos: **{len(df_f):,}** de {len(df_base):,}")
        else:
            st.warning("0 clientes coinciden con los filtros activos.")

    if hay_datos_filtrados:
        df_f["ALERTA_ACTIVA"] = (df_f["PROBABILIDAD_MORA"] >= umbral_activo).astype(int)
        df_f["SEGMENTO_DINAMICO"] = df_f["PROBABILIDAD_MORA"].apply(
            lambda p: recomendar_accion(p, umbral_activo)[0]
        )
        df_f["ACCION_RECOMENDADA"] = df_f["PROBABILIDAD_MORA"].apply(
            lambda p: recomendar_accion(p, umbral_activo)[1]
        )

        y_true = df_f["DEFAULT"].values
        y_pred = df_f["ALERTA_ACTIVA"].values
        y_pred_050 = (df_f["PROBABILIDAD_MORA"].values >= 0.50).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        _, fp_050, fn_050, _ = confusion_matrix(y_true, y_pred_050, labels=[0, 1]).ravel()

        costo_activo = costo_fn * fn + costo_fp * fp
        costo_base_050 = costo_fn * fn_050 + costo_fp * fp_050
        ahorro_rel = ((costo_base_050 - costo_activo) / costo_base_050 * 100) if costo_base_050 > 0 else 0.0

        recall_val = recall_score(y_true, y_pred, zero_division=0)
        prec_val = precision_score(y_true, y_pred, zero_division=0)
        f1_val = f1_score(y_true, y_pred, zero_division=0)
        acc_val = accuracy_score(y_true, y_pred)

    # --- Pestañas Principales ---
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Resumen Ejecutivo",
        "🔎 Factores y Diagnóstico",
        "🧮 Simulador de Cliente",
        "📋 Gestión Preventiva y Modelo",
    ])

    # =========================================================================
    # TAB 1: RESUMEN EJECUTIVO Y CONTEXTO DEL NEGOCIO
    # =========================================================================
    with tab1:
        with st.expander(
            "📌 Contexto Bancario, Fuente, Hallazgo Principal y Limitaciones del Modelo",
            expanded=True,
        ):
            col_ctx1, col_ctx2 = st.columns(2)
            with col_ctx1:
                st.markdown(
                    "**1. Contexto del problema bancario:** Apoyar al Jefe de Riesgo Crediticio "
                    "con un sistema de alerta temprana de mora (incumplimiento al mes siguiente) para "
                    "priorizar cobranza preventiva y resguardar cupos, considerando una asimetría de "
                    "costos donde omitir un moroso real (FN) cuesta **5x** frente a un contacto preventivo "
                    "innecesario (FP = **1x**).\n\n"
                    "**2. Fuente y diseño muestral:** Dataset público *Default of Credit Card Clients* "
                    "(UCI Machine Learning Repository, **ID 350**; **Yeh & Lien, 2009**), con `30.000` "
                    "clientes originales. Aplicando `random_state=21`, se utilizó una **muestra "
                    "estratificada del 80% (`24.000` registros)** particionada en `19.200` clientes de "
                    "entrenamiento y **`4.800` de evaluación (Test)** (tasa de mora real: `22,12%`)."
                )
            with col_ctx2:
                st.markdown(
                    "**3. Hallazgo principal:** El modelo ganador (`HistGradientBoostingClassifier` + "
                    "variables de `src/features.py`) alcanza **`ROC-AUC = 0,787`** en Test. Al calibrar "
                    "el umbral desde el estándar `0,50` hacia el óptimo de negocio **`τ* = 0,16`**, la "
                    "**captura de morosos (Recall) sube de `35,2%` a `78,9%`**, reduciendo el **costo "
                    "operativo esperado en un `27,5%`** (`3.618` → `2.622` unidades).\n\n"
                    "**4. Interpretación y limitaciones:** El score orienta la priorización preventiva en "
                    "cuatro segmentos accionables, pero no debe automatizar bloqueos sin supervisión. "
                    "**Limitaciones:** (a) datos históricos de **Taiwán (2005)** con dinámicas distintas "
                    "al mercado local; (b) ausencia de ingresos declarados y de información de buró "
                    "externo; y (c) **requiere un piloto local controlado** para recalibración antes de "
                    "automatizar ajustes o recortes de cupo."
                )

        if not hay_datos_filtrados:
            _mostrar_aviso_filtros_vacios()
        else:
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Clientes Filtrados", f"{len(df_f):,}", f"Mora real: {y_true.mean() * 100:.1f}%")
            c2.metric("Clientes Alertados", f"{int(y_pred.sum()):,}", f"{y_pred.mean() * 100:.1f}% de cartera")
            c3.metric("Captura de Mora (Recall)", f"{recall_val * 100:.1f}%", f"{int(tp)} de {int(y_true.sum())} morosos")
            c4.metric("Precisión de Alertas", f"{prec_val * 100:.1f}%", f"F1-Score: {f1_val:.3f}")
            c5.metric(
                "Costo Operativo (5·FN + FP)",
                f"{int(costo_activo):,}",
                f"{ahorro_rel:+.1f}% ahorro vs τ=0.50",
            )

            st.divider()
            col_izq, col_der = st.columns(2)

            with col_izq:
                fig_hist = px.histogram(
                    df_f,
                    x="PROBABILIDAD_MORA",
                    color="ESTADO_REAL",
                    nbins=35,
                    barmode="overlay",
                    opacity=0.65,
                    color_discrete_map={"Sin Mora (0)": "#2E86AB", "En Mora (1)": "#D64550"},
                    title="Distribución de Probabilidad Predicha vs Estado Real",
                    labels={
                        "PROBABILIDAD_MORA": "Probabilidad Estimada de Mora",
                        "ESTADO_REAL": "Estado Real",
                        "count": "Cantidad de Clientes",
                    },
                )
                fig_hist.add_vline(
                    x=umbral_activo,
                    line_dash="dash",
                    line_color="black",
                    annotation_text=f"Umbral τ = {umbral_activo:.2f}",
                    annotation_position="top right",
                )
                fig_hist.update_layout(legend_title_text="Estado Real")
                st.plotly_chart(fig_hist, width="stretch")

            with col_der:
                resumen_seg = (
                    df_f.groupby("SEGMENTO_DINAMICO", as_index=False)
                    .agg(
                        Clientes=("DEFAULT", "count"),
                        Morosos_Reales=("DEFAULT", "sum"),
                        Tasa_Mora_Real=("DEFAULT", "mean"),
                    )
                    .sort_values("SEGMENTO_DINAMICO")
                )
                resumen_seg["Tasa_Mora_Pct"] = (resumen_seg["Tasa_Mora_Real"] * 100).round(2)

                fig_seg = px.bar(
                    resumen_seg,
                    x="SEGMENTO_DINAMICO",
                    y="Clientes",
                    color="Tasa_Mora_Pct",
                    text="Tasa_Mora_Pct",
                    color_continuous_scale="RdYlBu_r",
                    title="Volumen de Cartera y Tasa Real de Mora por Segmento",
                    labels={
                        "SEGMENTO_DINAMICO": "Segmento de Riesgo",
                        "Clientes": "Número de Clientes",
                        "Tasa_Mora_Pct": "Mora Real (%)",
                    },
                )
                fig_seg.update_traces(texttemplate="%{text:.1f}% mora", textposition="outside")
                st.plotly_chart(fig_seg, width="stretch")

            # Curva de compromiso métrico según umbral (OOF)
            df_umbrales = pd.DataFrame(metadatos["umbrales_oof"])
            fig_u = go.Figure()
            fig_u.add_trace(
                go.Scatter(
                    x=df_umbrales["Umbral"],
                    y=df_umbrales["Recall"],
                    name="Recall (Sensibilidad)",
                    line=dict(color="#D64550", width=3),
                )
            )
            fig_u.add_trace(
                go.Scatter(
                    x=df_umbrales["Umbral"],
                    y=df_umbrales["Precision"],
                    name="Precisión",
                    line=dict(color="#2E86AB", width=3),
                )
            )
            fig_u.add_trace(
                go.Scatter(
                    x=df_umbrales["Umbral"],
                    y=df_umbrales["F1"],
                    name="F1-Score",
                    line=dict(color="#2A9D8F", width=3),
                )
            )
            fig_u.add_vline(
                x=umbral_activo,
                line_dash="dash",
                line_color="black",
                annotation_text=f"Umbral activo ({umbral_activo:.2f})",
            )
            fig_u.update_layout(
                title="Sensibilidad de Métricas según Umbral de Decisión (Validación Cruzada OOF)",
                xaxis_title="Umbral de Probabilidad (τ)",
                yaxis_title="Valor de la Métrica",
                hovermode="x unified",
            )
            st.plotly_chart(fig_u, width="stretch")

    # =========================================================================
    # TAB 2: FACTORES DE RIESGO Y DIAGNÓSTICO
    # =========================================================================
    with tab2:
        st.subheader("Impacto de las Variables de Negocio Creadas (`src/features.py`)")
        if not hay_datos_filtrados:
            _mostrar_aviso_filtros_vacios()
        else:
            col_a, col_b = st.columns(2)

            with col_a:
                df_mora_meses = (
                    df_f.groupby("MESES_EN_MORA", as_index=False)
                    .agg(
                        Clientes=("DEFAULT", "count"),
                        Tasa_Mora_Real=("DEFAULT", "mean"),
                        Prob_Media=("PROBABILIDAD_MORA", "mean"),
                    )
                )
                df_mora_meses["Tasa_Mora_Pct"] = df_mora_meses["Tasa_Mora_Real"] * 100
                df_mora_meses["Prob_Media_Pct"] = df_mora_meses["Prob_Media"] * 100

                fig_meses = go.Figure()
                fig_meses.add_trace(
                    go.Bar(
                        x=df_mora_meses["MESES_EN_MORA"],
                        y=df_mora_meses["Tasa_Mora_Pct"],
                        name="Tasa Real de Mora (%)",
                        marker_color="#D64550",
                        opacity=0.85,
                    )
                )
                fig_meses.add_trace(
                    go.Scatter(
                        x=df_mora_meses["MESES_EN_MORA"],
                        y=df_mora_meses["Prob_Media_Pct"],
                        name="Probabilidad Media Predicha (%)",
                        mode="lines+markers",
                        line=dict(color="#1D3557", width=3),
                    )
                )
                fig_meses.update_layout(
                    title="Mora Real vs Probabilidad Predicha según MESES_EN_MORA",
                    xaxis_title="Meses con atraso en últimos 6 períodos",
                    yaxis_title="Porcentaje (%)",
                    xaxis=dict(dtick=1),
                )
                st.plotly_chart(fig_meses, width="stretch")

            with col_b:
                cm_mat = confusion_matrix(y_true, y_pred, labels=[0, 1])
                fig_cm = px.imshow(
                    cm_mat,
                    text_auto=True,
                    color_continuous_scale="Blues",
                    x=["Pred: Sin Mora (0)", "Pred: Alerta Mora (1)"],
                    y=["Real: Sin Mora (0)", "Real: En Mora (1)"],
                    title=(
                        f"Matriz de Confusión Interactiva (Umbral = {umbral_activo:.2f} "
                        f"| Exactitud = {acc_val * 100:.1f}%)"
                    ),
                )
                fig_cm.update_layout(coloraxis_showscale=False)
                st.plotly_chart(fig_cm, width="stretch")

            col_c, col_d = st.columns(2)
            with col_c:
                muestra_disp = df_f.sample(
                    min(1200, len(df_f)), random_state=int(metadatos["semilla_aleatoria"])
                )
                fig_disp = px.scatter(
                    muestra_disp,
                    x="UTILIZACION_PROM_CUPO",
                    y="RATIO_PAGO_FACTURA",
                    color="SEGMENTO_DINAMICO",
                    opacity=0.65,
                    title="Utilización de Cupo vs Ratio de Pago (muestra visual)",
                    labels={
                        "UTILIZACION_PROM_CUPO": "Utilización Promedio del Cupo",
                        "RATIO_PAGO_FACTURA": "Ratio de Pago / Facturación",
                        "SEGMENTO_DINAMICO": "Segmento",
                    },
                    color_discrete_sequence=["#2E86AB", "#F4A261", "#E76F51", "#D64550"],
                )
                fig_disp.update_xaxes(
                    range=[
                        0,
                        min(2.0, float(muestra_disp["UTILIZACION_PROM_CUPO"].quantile(0.99)) + 0.1),
                    ]
                )
                st.plotly_chart(fig_disp, width="stretch")

            with col_d:
                df_imp = pd.DataFrame(metadatos["top_variables_importancia"]).sort_values(
                    "Importancia_Media_AUC", ascending=True
                )
                df_imp["Tipo"] = np.where(
                    df_imp["Variable_Transformada"].isin(NUEVAS_VARIABLES),
                    "Variable Creada (Grupo 21)",
                    "Variable Original",
                )
                fig_imp = px.bar(
                    df_imp,
                    x="Importancia_Media_AUC",
                    y="Variable_Transformada",
                    color="Tipo",
                    orientation="h",
                    color_discrete_map={
                        "Variable Creada (Grupo 21)": "#D64550",
                        "Variable Original": "#2E86AB",
                    },
                    title="Top 12 Variables Más Influyentes (Importancia por Permutación)",
                    labels={
                        "Importancia_Media_AUC": "Caída Media en ROC-AUC",
                        "Variable_Transformada": "Variable",
                    },
                )
                st.plotly_chart(fig_imp, width="stretch")

    # =========================================================================
    # TAB 3: SIMULADOR DE NUEVOS REGISTROS (INDIVIDUAL + CARGA CSV)
    # =========================================================================
    with tab3:
        st.subheader("🧮 Evaluador de Riesgo para Nuevos Registros en Tiempo Real")
        st.markdown(
            "Evalúe nuevos clientes mediante un **Formulario Individual** o cargando un **Archivo CSV** "
            "por lotes, utilizando directamente el `Pipeline` serializado (`src/features.py` + modelo)."
        )

        modo_simulador = st.radio(
            "Seleccione el método de ingreso de registros:",
            ["Formulario Individual", "Carga de Archivo CSV"],
            horizontal=True,
        )

        if modo_simulador == "Formulario Individual":
            perfil_preset = st.radio(
                "Cargar perfil de ejemplo rápido:",
                ["Personalizado / Cumplidor", "Riesgo Moderado", "Riesgo Crítico"],
                horizontal=True,
            )

            if perfil_preset == "Personalizado / Cumplidor":
                def_vals = dict(cupo=180000, edad=34, pay0=-1, pay2=-1, pay3=-1, bill1=25000, pay_amt1=25000)
            elif perfil_preset == "Riesgo Moderado":
                def_vals = dict(cupo=80000, edad=29, pay0=0, pay2=0, pay3=1, bill1=64000, pay_amt1=2500)
            else:
                def_vals = dict(cupo=50000, edad=26, pay0=2, pay2=2, pay3=3, bill1=48000, pay_amt1=0)

            st.caption(
                "Rangos válidos esperados: `LIMIT_BAL > 0`, `AGE` entre `18` y `100`, `PAY_AMT >= 0`. "
                "Los controles permiten ingresar valores fuera de rango (ej. Cupo = 0, Edad = 15 o Pago < 0) "
                "para comprobar la validación de errores del sistema."
            )

            clave_preset = perfil_preset.replace(" ", "_").replace("/", "_")
            with st.form("form_simulador"):
                s1, s2, s3 = st.columns(3)
                with s1:
                    limit_bal = st.number_input(
                        "Cupo Crediticio (LIMIT_BAL, NT$)",
                        min_value=0,
                        max_value=5000000,
                        value=def_vals["cupo"],
                        step=10000,
                        key=f"ind_cupo_{clave_preset}",
                    )
                    age = st.number_input(
                        "Edad (AGE)",
                        min_value=0,
                        max_value=150,
                        value=def_vals["edad"],
                        step=1,
                        key=f"ind_edad_{clave_preset}",
                    )
                    sex_txt = st.selectbox(
                        "Sexo (SEX)",
                        ["Mujer", "Hombre"],
                        key=f"ind_sexo_{clave_preset}",
                    )
                    edu_txt = st.selectbox(
                        "Nivel Educacional (EDUCATION)",
                        ["Universidad", "Posgrado", "Secundaria", "Otros"],
                        key=f"ind_edu_{clave_preset}",
                    )
                    mar_txt = st.selectbox(
                        "Estado Civil (MARRIAGE)",
                        ["Soltero/a", "Casado/a", "Otros"],
                        key=f"ind_mar_{clave_preset}",
                    )

                with s2:
                    st.markdown("**Historial de Pago (PAY_0 = mes más reciente)**")
                    opciones_pay = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
                    pay0 = st.selectbox(
                        "PAY_0 (Mes 1)",
                        opciones_pay,
                        index=opciones_pay.index(def_vals["pay0"]),
                        key=f"ind_pay0_{clave_preset}",
                    )
                    pay2 = st.selectbox(
                        "PAY_2 (Mes 2)",
                        opciones_pay,
                        index=opciones_pay.index(def_vals["pay2"]),
                        key=f"ind_pay2_{clave_preset}",
                    )
                    pay3 = st.selectbox(
                        "PAY_3 (Mes 3)",
                        opciones_pay,
                        index=opciones_pay.index(def_vals["pay3"]),
                        key=f"ind_pay3_{clave_preset}",
                    )
                    pay4 = st.selectbox(
                        "PAY_4 (Mes 4)",
                        opciones_pay,
                        index=opciones_pay.index(0),
                        key=f"ind_pay4_{clave_preset}",
                    )
                    pay5 = st.selectbox(
                        "PAY_5 (Mes 5)",
                        opciones_pay,
                        index=opciones_pay.index(0),
                        key=f"ind_pay5_{clave_preset}",
                    )
                    pay6 = st.selectbox(
                        "PAY_6 (Mes 6)",
                        opciones_pay,
                        index=opciones_pay.index(0),
                        key=f"ind_pay6_{clave_preset}",
                    )

                with s3:
                    st.markdown("**Facturación y Pagos Promedio (NT$)**")
                    bill1 = st.number_input(
                        "Facturación Mes 1 (BILL_AMT1)",
                        min_value=-500000,
                        max_value=5000000,
                        value=def_vals["bill1"],
                        step=5000,
                        key=f"ind_bill1_{clave_preset}",
                    )
                    bill_hist = st.number_input(
                        "Facturación Promedio Meses 2–6",
                        min_value=-500000,
                        max_value=5000000,
                        value=int(def_vals["bill1"] * 0.9),
                        step=5000,
                        key=f"ind_billh_{clave_preset}",
                    )
                    pay_amt1 = st.number_input(
                        "Pago Realizado Mes 1 (PAY_AMT1)",
                        min_value=-100000,
                        max_value=5000000,
                        value=def_vals["pay_amt1"],
                        step=1000,
                        key=f"ind_pamt1_{clave_preset}",
                    )
                    pay_amt_hist = st.number_input(
                        "Pago Promedio Meses 2–6",
                        min_value=-100000,
                        max_value=5000000,
                        value=int(def_vals["pay_amt1"]),
                        step=1000,
                        key=f"ind_pamth_{clave_preset}",
                    )

                evaluar = st.form_submit_button("Evaluar Riesgo del Cliente", type="primary")

            if evaluar:
                inv_sexo = {v: k for k, v in MAPA_SEXO.items()}
                inv_edu = {v: k for k, v in MAPA_EDUCACION.items()}
                inv_mar = {v: k for k, v in MAPA_ESTADO_CIVIL.items()}

                datos_entrada = {
                    "LIMIT_BAL": limit_bal,
                    "SEX": inv_sexo[sex_txt],
                    "EDUCATION": inv_edu[edu_txt],
                    "MARRIAGE": inv_mar[mar_txt],
                    "AGE": age,
                    "PAY_0": pay0,
                    "PAY_2": pay2,
                    "PAY_3": pay3,
                    "PAY_4": pay4,
                    "PAY_5": pay5,
                    "PAY_6": pay6,
                    "BILL_AMT1": bill1,
                    "BILL_AMT2": bill_hist,
                    "BILL_AMT3": bill_hist,
                    "BILL_AMT4": bill_hist,
                    "BILL_AMT5": bill_hist,
                    "BILL_AMT6": bill_hist,
                    "PAY_AMT1": pay_amt1,
                    "PAY_AMT2": pay_amt_hist,
                    "PAY_AMT3": pay_amt_hist,
                    "PAY_AMT4": pay_amt_hist,
                    "PAY_AMT5": pay_amt_hist,
                    "PAY_AMT6": pay_amt_hist,
                }

                es_valido, errores_ind, registro = validar_registro_individual(datos_entrada)
                if not es_valido or registro is None:
                    detalle_err = "\n".join(f"- {err}" for err in errores_ind)
                    st.error(
                        "**No fue posible evaluar el registro porque contiene valores inválidos:**\n\n"
                        f"{detalle_err}\n\n"
                        "Corrija los campos indicados y presione nuevamente **Evaluar Riesgo del Cliente**."
                    )
                else:
                    prob_ind = float(modelo.predict_proba(registro)[:, 1][0])
                    df_ind_feat = modelo.named_steps["ingenieria"].transform(registro)
                    seg_ind, acc_ind, col_ind = recomendar_accion(prob_ind, umbral_activo)
                    corte_bajo, corte_medio, corte_alto = obtener_cortes_segmento(umbral_activo)

                    g_col, d_col = st.columns([1.2, 1])
                    with g_col:
                        fig_gauge = go.Figure(
                            go.Indicator(
                                mode="gauge+number+delta",
                                value=prob_ind * 100,
                                number={"suffix": "%"},
                                delta={"reference": umbral_activo * 100, "suffix": "% vs umbral"},
                                title={"text": f"Probabilidad de Mora | Segmento: {seg_ind}"},
                                gauge={
                                    "axis": {"range": [0, 100]},
                                    "bar": {"color": col_ind},
                                    "steps": [
                                        {"range": [0, corte_bajo * 100], "color": "#E8F4F8"},
                                        {"range": [corte_bajo * 100, corte_medio * 100], "color": "#FFF3E0"},
                                        {"range": [corte_medio * 100, corte_alto * 100], "color": "#FDE2D8"},
                                        {"range": [corte_alto * 100, 100], "color": "#FADBD8"},
                                    ],
                                    "threshold": {
                                        "line": {"color": "black", "width": 4},
                                        "thickness": 0.75,
                                        "value": umbral_activo * 100,
                                    },
                                },
                            )
                        )
                        st.plotly_chart(fig_gauge, width="stretch")

                    with d_col:
                        st.markdown("### Variables Derivadas Calculadas")
                        st.metric(
                            "Utilización Promedio de Cupo",
                            f"{df_ind_feat['UTILIZACION_PROM_CUPO'].iloc[0] * 100:.1f}%",
                        )
                        st.metric(
                            "Ratio de Pago sobre Facturación",
                            f"{df_ind_feat['RATIO_PAGO_FACTURA'].iloc[0]:.2f}x",
                        )
                        st.metric(
                            "Meses en Mora (últimos 6)",
                            f"{int(df_ind_feat['MESES_EN_MORA'].iloc[0])} meses",
                        )

                        if prob_ind >= umbral_activo:
                            st.error(f"**ALERTA ACTIVA (≥ {umbral_activo * 100:.0f}%):** {acc_ind}")
                        else:
                            st.success(f"**SIN ALERTA CRÍTICA (< {umbral_activo * 100:.0f}%):** {acc_ind}")

        else:
            st.markdown(
                "Suba un archivo `.csv` delimitado por comas con las **23 columnas base** del esquema UCI. "
                "Puede descargar la plantilla válida con 2 registros de ejemplo para probar o completar nuevos clientes."
            )

            col_dl, col_dict = st.columns([1, 2])
            with col_dl:
                plantilla_bytes = generar_plantilla_csv().to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Descargar Plantilla CSV Válida (2 filas ejemplo)",
                    data=plantilla_bytes,
                    file_name="plantilla_clientes_grupo21.csv",
                    mime="text/csv",
                )
            with col_dict:
                with st.expander("📖 Ver las 23 columnas requeridas (`COLUMNAS_BASE`) y rangos válidos"):
                    df_esquema = pd.DataFrame(
                        [
                            {
                                "Columna": c,
                                "Descripción": ESPECIFICACION_CAMPOS[c]["nombre"],
                                "Regla / Rango Válido": ESPECIFICACION_CAMPOS[c]["rango_txt"],
                            }
                            for c in COLUMNAS_BASE
                        ]
                    )
                    st.dataframe(df_esquema, width="stretch", height=240)

            archivo_csv = st.file_uploader(
                "Cargar archivo CSV de nuevos clientes para predicción por lotes:",
                type=["csv"],
                key="uploader_clientes_csv",
            )

            if archivo_csv is not None:
                df_subido, error_lectura = leer_csv_subido(archivo_csv)
                if error_lectura:
                    st.error(f"**Error al leer el archivo CSV:** {error_lectura}")
                else:
                    sin_errores, errores_csv, df_pred = validar_y_predecir_csv(
                        df_subido, modelo, umbral_activo
                    )

                    if errores_csv:
                        lista_err = "\n".join(f"- {err}" for err in errores_csv)
                        if df_pred is None:
                            st.error(
                                "**El archivo CSV no pudo procesarse debido a los siguientes errores:**\n\n"
                                f"{lista_err}\n\n"
                                "Corrija el archivo CSV siguiendo las indicaciones anteriores y vuelva a cargarlo."
                            )
                        else:
                            st.warning(
                                "**Se encontraron registros con errores que fueron omitidos; "
                                "los registros válidos sí fueron evaluados abajo:**\n\n"
                                f"{lista_err}"
                            )

                    if df_pred is not None and not df_pred.empty:
                        if sin_errores:
                            st.success(
                                f"Archivo validado correctamente: **{len(df_pred)}** registro(s) evaluado(s) "
                                f"con umbral activo `τ = {umbral_activo:.2f}`."
                            )

                        k1, k2, k3 = st.columns(3)
                        k1.metric("Registros Válidos Evaluados", f"{len(df_pred):,}")
                        k2.metric(
                            "Alertas de Mora (DEFAULT_PRED = 1)",
                            f"{int(df_pred['DEFAULT_PRED'].sum()):,}",
                            f"{df_pred['DEFAULT_PRED'].mean() * 100:.1f}% del lote",
                        )
                        k3.metric(
                            "Probabilidad Media de Mora",
                            f"{df_pred['PROBABILIDAD_MORA'].mean() * 100:.1f}%",
                        )

                        cols_orden = [
                            "FILA_CSV",
                            "DEFAULT_PRED",
                            "PROBABILIDAD_MORA",
                            "SEGMENTO_RIESGO",
                            "ACCION_RECOMENDADA",
                            *COLUMNAS_BASE,
                        ]
                        st.dataframe(
                            df_pred[cols_orden].style.format(
                                {
                                    "PROBABILIDAD_MORA": "{:.1%}",
                                    "LIMIT_BAL": "NT$ {:,.0f}",
                                }
                            ),
                            width="stretch",
                            height=340,
                        )

                        csv_pred_bytes = df_pred[cols_orden].to_csv(index=False).encode("utf-8")
                        st.download_button(
                            label="⬇️ Descargar Predicciones del Lote (CSV)",
                            data=csv_pred_bytes,
                            file_name="predicciones_lote_grupo21.csv",
                            mime="text/csv",
                        )

    # =========================================================================
    # TAB 4: GESTIÓN PREVENTIVA Y BENCHMARK DEL MODELO
    # =========================================================================
    with tab4:
        st.subheader("📋 Cartera Priorizada para Cobranza Preventiva")
        if not hay_datos_filtrados:
            _mostrar_aviso_filtros_vacios()
        else:
            solo_alertas = st.checkbox(
                "Mostrar solo clientes con alerta activa (Probabilidad ≥ Umbral)",
                value=True,
            )
            df_tabla = df_f[df_f["ALERTA_ACTIVA"] == 1].copy() if solo_alertas else df_f.copy()
            df_tabla = df_tabla.sort_values("PROBABILIDAD_MORA", ascending=False)

            cols_vista = [
                "PROBABILIDAD_MORA",
                "SEGMENTO_DINAMICO",
                "ACCION_RECOMENDADA",
                "LIMIT_BAL",
                "PAY_0",
                "MESES_EN_MORA",
                "UTILIZACION_PROM_CUPO",
                "RATIO_PAGO_FACTURA",
                "EDUCACION_TXT",
                "ESTADO_REAL",
            ]
            st.dataframe(
                df_tabla[cols_vista].head(200).style.format(
                    {
                        "PROBABILIDAD_MORA": "{:.1%}",
                        "LIMIT_BAL": "NT$ {:,.0f}",
                        "UTILIZACION_PROM_CUPO": "{:.1%}",
                        "RATIO_PAGO_FACTURA": "{:.2f}x",
                    }
                ),
                width="stretch",
                height=360,
            )

            csv_bytes = df_tabla[cols_vista].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Descargar Cartera Priorizada (CSV)",
                data=csv_bytes,
                file_name="cartera_priorizada_riesgo_grupo21.csv",
                mime="text/csv",
            )

        st.divider()
        st.subheader("🏆 Evidencia Técnica del Modelado (CRISP-DM Fases 4 y 5)")
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.markdown("**Comparación en Validación Cruzada (5-Fold Estratificada, `random_state=21`)**")
            df_cv_meta = pd.DataFrame(metadatos["comparacion_modelos_cv"])
            st.dataframe(df_cv_meta.round(4), width="stretch")

        with col_m2:
            st.markdown("**Desempeño Oficial en Conjunto Test (n=4.800)**")
            df_test_meta = pd.DataFrame(metadatos["metricas_test"])
            st.dataframe(df_test_meta.round(4), width="stretch")

        comparacion_test_modelos = metadatos.get("comparacion_test_modelos")
        if comparacion_test_modelos:
            st.markdown("**Comparativa Multi-Modelo en Conjunto Test (n=4.800, `random_state=21`)**")
            df_comp_test = pd.DataFrame(comparacion_test_modelos)
            st.dataframe(df_comp_test.round(4), width="stretch")


if __name__ == "__main__":
    main()
