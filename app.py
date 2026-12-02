"""
Dashboard Interactivo de Riesgo Crediticio — Grupo 21 (Solemne III)
Metodología CRISP-DM | Dataset: Default of Credit Card Clients (UCI ID 350)

Orientado al Jefe de Riesgo Crediticio para priorizar cobranza preventiva,
calibrar el umbral de decisión y simular el riesgo individual de clientes.
"""

from __future__ import annotations

import json
import sys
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
    NUEVAS_VARIABLES,
    clasificar_riesgo_cliente,
    obtener_cortes_segmento,
)

RUTA_MODELO = RAIZ_PROYECTO / "models" / "pipeline_riesgo_grupo21.joblib"
RUTA_METADATOS = RAIZ_PROYECTO / "models" / "metadatos_modelo.json"
RUTA_PREDICCIONES = RAIZ_PROYECTO / "data" / "predicciones_test_dashboard.csv"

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

st.set_page_config(
    page_title="Riesgo Crediticio | Grupo 21 - Solemne III",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)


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


def main() -> None:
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

        opciones_edu = sorted(df_base["EDUCACION_TXT"].unique().tolist())
        sel_edu = st.multiselect("Nivel Educacional", opciones_edu, default=opciones_edu)

        opciones_est = sorted(df_base["ESTADO_CIVIL_TXT"].unique().tolist())
        sel_est = st.multiselect("Estado Civil", opciones_est, default=opciones_est)

        cupo_min, cupo_max = int(df_base["LIMIT_BAL"].min()), int(df_base["LIMIT_BAL"].max())
        rango_cupo = st.slider(
            "Rango de Cupo Crediticio (NT$)",
            min_value=cupo_min,
            max_value=cupo_max,
            value=(cupo_min, cupo_max),
            step=10000,
        )

        rango_mora = st.slider(
            "Meses en Mora (últimos 6 meses)",
            min_value=0,
            max_value=6,
            value=(0, 6),
        )

    # Aplicar filtros a la cartera de evaluación
    mascara = (
        df_base["EDUCACION_TXT"].isin(sel_edu)
        & df_base["ESTADO_CIVIL_TXT"].isin(sel_est)
        & df_base["LIMIT_BAL"].between(rango_cupo[0], rango_cupo[1])
        & df_base["MESES_EN_MORA"].between(rango_mora[0], rango_mora[1])
    )
    df_f = df_base[mascara].copy()

    if df_f.empty:
        st.warning("No existen clientes que coincidan con los filtros seleccionados. Ajuste los criterios en la barra lateral.")
        st.stop()

    df_f["ALERTA_ACTIVA"] = (df_f["PROBABILIDAD_MORA"] >= umbral_activo).astype(int)
    segmentos_dinamicos = df_f["PROBABILIDAD_MORA"].apply(lambda p: recomendar_accion(p, umbral_activo)[0])
    df_f["SEGMENTO_DINAMICO"] = segmentos_dinamicos
    df_f["ACCION_RECOMENDADA"] = df_f["PROBABILIDAD_MORA"].apply(lambda p: recomendar_accion(p, umbral_activo)[1])

    # --- Pestañas Principales ---
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Resumen Ejecutivo",
        "🔎 Factores y Diagnóstico",
        "🧮 Simulador de Cliente",
        "📋 Gestión Preventiva y Modelo",
    ])

    # =========================================================================
    # TAB 1: RESUMEN EJECUTIVO Y SIMULADOR DE UMBRAL
    # =========================================================================
    with tab1:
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
        fig_u.add_trace(go.Scatter(x=df_umbrales["Umbral"], y=df_umbrales["Recall"], name="Recall (Sensibilidad)", line=dict(color="#D64550", width=3)))
        fig_u.add_trace(go.Scatter(x=df_umbrales["Umbral"], y=df_umbrales["Precision"], name="Precisión", line=dict(color="#2E86AB", width=3)))
        fig_u.add_trace(go.Scatter(x=df_umbrales["Umbral"], y=df_umbrales["F1"], name="F1-Score", line=dict(color="#2A9D8F", width=3)))
        fig_u.add_vline(x=umbral_activo, line_dash="dash", line_color="black", annotation_text=f"Umbral activo ({umbral_activo:.2f})")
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
            fig_meses.add_trace(go.Bar(
                x=df_mora_meses["MESES_EN_MORA"],
                y=df_mora_meses["Tasa_Mora_Pct"],
                name="Tasa Real de Mora (%)",
                marker_color="#D64550",
                opacity=0.85,
            ))
            fig_meses.add_trace(go.Scatter(
                x=df_mora_meses["MESES_EN_MORA"],
                y=df_mora_meses["Prob_Media_Pct"],
                name="Probabilidad Media Predicha (%)",
                mode="lines+markers",
                line=dict(color="#1D3557", width=3),
            ))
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
                title=f"Matriz de Confusión Interactiva (Umbral = {umbral_activo:.2f} | Exactitud = {acc_val*100:.1f}%)",
            )
            fig_cm.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_cm, width="stretch")

        col_c, col_d = st.columns(2)
        with col_c:
            muestra_disp = df_f.sample(min(1200, len(df_f)), random_state=int(metadatos["semilla_aleatoria"]))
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
            fig_disp.update_xaxes(range=[0, min(2.0, float(muestra_disp["UTILIZACION_PROM_CUPO"].quantile(0.99)) + 0.1)])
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
    # TAB 3: SIMULADOR INDIVIDUAL DE CLIENTE (SCORING EN VIVO)
    # =========================================================================
    with tab3:
        st.subheader("🧮 Evaluador de Riesgo Individual en Tiempo Real")
        st.markdown(
            "Ingrese el perfil financiero y el comportamiento de los últimos 6 meses para calcular "
            "la probabilidad de mora utilizando directamente el `Pipeline` serializado (`src/features.py` + modelo)."
        )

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

        with st.form("form_simulador"):
            s1, s2, s3 = st.columns(3)
            with s1:
                limit_bal = st.number_input("Cupo Crediticio (LIMIT_BAL, NT$)", min_value=10000, max_value=1000000, value=def_vals["cupo"], step=10000)
                age = st.number_input("Edad (AGE)", min_value=18, max_value=90, value=def_vals["edad"])
                sex_txt = st.selectbox("Sexo (SEX)", ["Mujer", "Hombre"])
                edu_txt = st.selectbox("Nivel Educacional (EDUCATION)", ["Universidad", "Posgrado", "Secundaria", "Otros"])
                mar_txt = st.selectbox("Estado Civil (MARRIAGE)", ["Soltero/a", "Casado/a", "Otros"])

            with s2:
                st.markdown("**Historial de Pago (PAY_0 = mes más reciente)**")
                opciones_pay = [-2, -1, 0, 1, 2, 3, 4, 5, 6]
                pay0 = st.selectbox("PAY_0 (Mes 1)", opciones_pay, index=opciones_pay.index(def_vals["pay0"]))
                pay2 = st.selectbox("PAY_2 (Mes 2)", opciones_pay, index=opciones_pay.index(def_vals["pay2"]))
                pay3 = st.selectbox("PAY_3 (Mes 3)", opciones_pay, index=opciones_pay.index(def_vals["pay3"]))
                pay4 = st.selectbox("PAY_4 (Mes 4)", opciones_pay, index=opciones_pay.index(0))
                pay5 = st.selectbox("PAY_5 (Mes 5)", opciones_pay, index=opciones_pay.index(0))
                pay6 = st.selectbox("PAY_6 (Mes 6)", opciones_pay, index=opciones_pay.index(0))

            with s3:
                st.markdown("**Facturación y Pagos Promedio (NT$)**")
                bill1 = st.number_input("Facturación Mes 1 (BILL_AMT1)", min_value=-50000, max_value=1000000, value=def_vals["bill1"], step=5000)
                bill_hist = st.number_input("Facturación Promedio Meses 2–6", min_value=-50000, max_value=1000000, value=int(def_vals["bill1"] * 0.9), step=5000)
                pay_amt1 = st.number_input("Pago Realizado Mes 1 (PAY_AMT1)", min_value=0, max_value=1000000, value=def_vals["pay_amt1"], step=1000)
                pay_amt_hist = st.number_input("Pago Promedio Meses 2–6", min_value=0, max_value=1000000, value=int(def_vals["pay_amt1"]), step=1000)

            evaluar = st.form_submit_button("Evaluar Riesgo del Cliente", type="primary")

        if evaluar:
            inv_sexo = {v: k for k, v in MAPA_SEXO.items()}
            inv_edu = {v: k for k, v in MAPA_EDUCACION.items()}
            inv_mar = {v: k for k, v in MAPA_ESTADO_CIVIL.items()}

            registro = pd.DataFrame([{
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
            }])[COLUMNAS_BASE]

            prob_ind = float(modelo.predict_proba(registro)[:, 1][0])
            df_ind_feat = modelo.named_steps["ingenieria"].transform(registro)
            seg_ind, acc_ind, col_ind = recomendar_accion(prob_ind, umbral_activo)
            corte_bajo, corte_medio, corte_alto = obtener_cortes_segmento(umbral_activo)

            g_col, d_col = st.columns([1.2, 1])
            with g_col:
                fig_gauge = go.Figure(go.Indicator(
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
                ))
                st.plotly_chart(fig_gauge, width="stretch")

            with d_col:
                st.markdown("### Variables Derivadas Calculadas")
                st.metric("Utilización Promedio de Cupo", f"{df_ind_feat['UTILIZACION_PROM_CUPO'].iloc[0]*100:.1f}%")
                st.metric("Ratio de Pago sobre Facturación", f"{df_ind_feat['RATIO_PAGO_FACTURA'].iloc[0]:.2f}x")
                st.metric("Meses en Mora (últimos 6)", f"{int(df_ind_feat['MESES_EN_MORA'].iloc[0])} meses")

                if prob_ind >= umbral_activo:
                    st.error(f"**ALERTA ACTIVA (≥ {umbral_activo*100:.0f}%):** {acc_ind}")
                else:
                    st.success(f"**SIN ALERTA CRÍTICA (< {umbral_activo*100:.0f}%):** {acc_ind}")

    # =========================================================================
    # TAB 4: GESTIÓN PREVENTIVA Y BENCHMARK DEL MODELO
    # =========================================================================
    with tab4:
        st.subheader("📋 Cartera Priorizada para Cobranza Preventiva")
        solo_alertas = st.checkbox("Mostrar solo clientes con alerta activa (Probabilidad ≥ Umbral)", value=True)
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
            df_tabla[cols_vista].head(200).style.format({
                "PROBABILIDAD_MORA": "{:.1%}",
                "LIMIT_BAL": "NT$ {:,.0f}",
                "UTILIZACION_PROM_CUPO": "{:.1%}",
                "RATIO_PAGO_FACTURA": "{:.2f}x",
            }),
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


if __name__ == "__main__":
    main()
