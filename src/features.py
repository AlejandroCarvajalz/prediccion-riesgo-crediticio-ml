"""
Transformador personalizado de scikit-learn para limpieza de datos
e ingeniería de características sobre el dataset Default of Credit Card Clients.

Proyecto Grupo 21 - Solemne III: Dashboard Interactivo (CRISP-DM).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

COLUMNAS_PAY = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
COLUMNAS_BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
COLUMNAS_PAY_AMT = [f"PAY_AMT{i}" for i in range(1, 7)]

COLUMNAS_BASE = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    *COLUMNAS_PAY,
    *COLUMNAS_BILL,
    *COLUMNAS_PAY_AMT,
]

NUEVAS_VARIABLES = [
    "UTILIZACION_PROM_CUPO",
    "RATIO_PAGO_FACTURA",
    "MESES_EN_MORA",
]


class TransformadorRiesgoCrediticio(BaseEstimator, TransformerMixin):
    """
    Transformador compatible con scikit-learn que aplica:
    1. Limpieza de categorías anómalas/no documentadas en EDUCATION y MARRIAGE,
       y resguardo de cotas en montos de pago y cupo.
    2. Creación de 3 variables derivadas de negocio para riesgo crediticio:
       - UTILIZACION_PROM_CUPO: razón entre deuda facturada promedio y cupo límite.
       - RATIO_PAGO_FACTURA: proporción pagada respecto a la deuda facturada total.
       - MESES_EN_MORA: cantidad de meses con atraso (PAY_k > 0) en la ventana de 6 meses.
    """

    def __init__(self, cota_ratio_pago: float = 5.0) -> None:
        self.cota_ratio_pago = cota_ratio_pago

    def fit(self, X: pd.DataFrame, y=None):
        """Aprende los nombres de columnas de entrada esperadas."""
        df = self._asegurar_dataframe(X)
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)
        self.n_features_in_ = df.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Aplica limpieza de dominio y genera las 3 variables nuevas."""
        df = self._asegurar_dataframe(X).copy()

        # Eliminar ID si llega incluido por error
        if "ID" in df.columns:
            df = df.drop(columns=["ID"])

        # 1. Limpieza de categorías no documentadas según diccionario UCI
        # EDUCATION: {0, 5, 6} -> 4 ("Otros")
        if "EDUCATION" in df.columns:
            df["EDUCATION"] = df["EDUCATION"].where(df["EDUCATION"].isin([1, 2, 3, 4]), 4)

        # MARRIAGE: {0} -> 3 ("Otros")
        if "MARRIAGE" in df.columns:
            df["MARRIAGE"] = df["MARRIAGE"].where(df["MARRIAGE"].isin([1, 2, 3]), 3)

        # Resguardo de cotas mínimas en cupo y montos pagados
        if "LIMIT_BAL" in df.columns:
            df["LIMIT_BAL"] = df["LIMIT_BAL"].clip(lower=1)

        for col in COLUMNAS_PAY_AMT:
            if col in df.columns:
                df[col] = df[col].clip(lower=0)

        # 2. Creación de 3 variables derivadas de riesgo crediticio
        facturacion_positiva = df[COLUMNAS_BILL].clip(lower=0)
        deuda_promedio = facturacion_positiva.mean(axis=1)
        df["UTILIZACION_PROM_CUPO"] = deuda_promedio / df["LIMIT_BAL"].clip(lower=1)

        pagos_totales = df[COLUMNAS_PAY_AMT].sum(axis=1)
        facturacion_total = facturacion_positiva.sum(axis=1)
        df["RATIO_PAGO_FACTURA"] = (pagos_totales / (facturacion_total + 1.0)).clip(
            lower=0.0, upper=self.cota_ratio_pago
        )

        df["MESES_EN_MORA"] = (df[COLUMNAS_PAY] > 0).sum(axis=1).astype(int)

        return df

    def get_feature_names_out(self, input_features=None):
        """Retorna los nombres completos de columnas tras la transformación."""
        if input_features is None:
            base = list(getattr(self, "feature_names_in_", COLUMNAS_BASE))
        else:
            base = list(input_features)
        base = [c for c in base if c != "ID"]
        return np.asarray([*base, *NUEVAS_VARIABLES], dtype=object)

    @staticmethod
    def _asegurar_dataframe(X) -> pd.DataFrame:
        """Convierte arreglos numpy en DataFrame usando COLUMNAS_BASE si es necesario."""
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(X, columns=COLUMNAS_BASE)


def obtener_cortes_segmento(umbral: float) -> tuple[float, float, float]:
    """
    Calcula cortes estrictamente crecientes (corte_bajo, umbral, corte_alto)
    para segmentar probabilidades en 4 niveles de riesgo sin solapamiento.
    """
    corte_bajo = round(float(umbral) * 0.60, 2)
    corte_bajo = min(corte_bajo, round(float(umbral) - 0.01, 2))
    corte_alto = round(max(0.60, float(umbral) + 0.10), 2)
    return corte_bajo, float(umbral), corte_alto


def clasificar_riesgo_cliente(
    probabilidad: float, umbral: float, incluir_rangos: bool = False
) -> tuple[str, str, str]:
    """
    Clasifica un cliente en 4 segmentos coherentes con el umbral de alerta activa.
    Retorna (nombre_segmento, accion_recomendada, color_hex).
    """
    corte_bajo, corte_medio, corte_alto = obtener_cortes_segmento(umbral)
    pct_bajo = int(round(corte_bajo * 100))
    pct_medio = int(round(corte_medio * 100))
    pct_alto = int(round(corte_alto * 100))

    if probabilidad < corte_bajo:
        nombre = f"1. Bajo (<{pct_bajo}%)" if incluir_rangos else "1. Bajo"
        return (
            nombre,
            "Seguimiento estándar de ciclo; elegible para programas de fidelización.",
            "#2E86AB",
        )
    if probabilidad < corte_medio:
        nombre = (
            f"2. Moderado ({pct_bajo}%-{pct_medio}%)"
            if incluir_rangos
            else "2. Moderado"
        )
        return (
            nombre,
            "Recordatorio amigable automatizado (SMS/correo) 5 días antes del vencimiento.",
            "#F4A261",
        )
    if probabilidad < corte_alto:
        nombre = (
            f"3. Alto ({pct_medio}%-{pct_alto}%)" if incluir_rangos else "3. Alto"
        )
        return (
            nombre,
            "Activar cobranza preventiva temprana y congelar aumentos de cupo.",
            "#E76F51",
        )
    nombre = f"4. Crítico (>={pct_alto}%)" if incluir_rangos else "4. Crítico"
    return (
        nombre,
        "Contacto telefónico prioritario en 24h, plan de pago y reducción preventiva de cupo.",
        "#D64550",
    )

