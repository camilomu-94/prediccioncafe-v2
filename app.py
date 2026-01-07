# -*- coding: utf-8 -*-
"""
Created on Sun Jan  4 13:24:47 2026

@author: cmunozo
"""

import io
import joblib
import pandas as pd
import streamlit as st

from sklearn.tree import export_text
from clr_model import CLR

st.set_page_config(page_title="Predicción desde Excel", layout="centered")

st.title("Predicciones con modelo scikit-learn (.joblib)")
st.write("Sube un archivo Excel (.xlsx). La app generará predicciones por registro y te devolverá un Excel descargable.")

MODEL_PATH = "best_model.joblib"

@st.cache_resource
def load_model(path: str):
    return joblib.load(path)

model = load_model(MODEL_PATH)

uploaded = st.file_uploader("Cargar Excel", type=["xlsx"])


st.subheader("Información del modelo CLR")

if st.button("Exportar información del modelo"):
    # ===== Información general =====
    df_general = pd.DataFrame({
        "atributo": ["best_k", "best_r", "best_r2"],
        "valor": [model.best_k, model.best_r, model.best_r2]
    })

    # ===== Árbol de decisión =====
    tree_rules = export_text(model.best_dt_model)
    df_tree = pd.DataFrame({"reglas": tree_rules.split("\n")})

    # ===== Coeficientes por cluster =====
    rows = []
    for i, regr in enumerate(model.best_reg_models):
        if regr is None:
            continue
        for j, coef in enumerate(regr.coef_):
            rows.append({
                "cluster": i,
                "feature_index": j,
                "coeficiente": coef,
                "activo": coef != 0,
                "intercepto": regr.intercept_
            })

    df_coefs = pd.DataFrame(rows)

    # ===== Exportar a Excel en memoria =====
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df_general.to_excel(writer, sheet_name="info_general", index=False)
        df_tree.to_excel(writer, sheet_name="arbol_decision", index=False)
        df_coefs.to_excel(writer, sheet_name="coeficientes_por_cluster", index=False)

    st.success("Información del modelo generada")

    st.download_button(
        label="Descargar info del modelo (Excel)",
        data=buffer.getvalue(),
        file_name="info_modelo_CLR.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )



def ensure_features(df: pd.DataFrame, model_obj):
    """
    Intenta alinear columnas del Excel con las features esperadas.
    - Si el pipeline/modelo trae feature_names_in_, usa eso.
    - Si no, deja el DF tal cual (asumiendo que ya viene correcto).
    """
    if hasattr(model_obj, "feature_names_in_"):
        expected = list(model_obj.feature_names_in_)
        missing = [c for c in expected if c not in df.columns]
        extra = [c for c in df.columns if c not in expected]
        return expected, missing, extra, df[expected]
    return None, [], [], df

if uploaded is not None:
    try:
        df = pd.read_excel(uploaded)
    except Exception as e:
        st.error(f"No pude leer el Excel. Detalle: {e}")
        st.stop()

    st.subheader("Vista previa del archivo")
    ########## st.dataframe(df.head(20), use_container_width=True)
    
    st.dataframe(df.head(20), width="stretch")

    expected, missing, extra, X = ensure_features(df, model)

    if expected is not None:
        st.caption(f"El modelo declara {len(expected)} variables esperadas.")
        if missing:
            st.error(f"Faltan columnas requeridas por el modelo: {missing}")
            st.stop()
        if extra:
            st.warning(f"Columnas extra en el Excel (se ignorarán): {extra}")

    # Botón para evitar correr en cada cambio de UI
    if st.button("Generar predicciones"):
        try:
            ########################## Predicción principal
            ### y_pred = model.predict(X)
            X_np = X.to_numpy()
            y_pred = model.predict(X_np)

            out = df.copy()
            out["prediccion"] = y_pred

            # Si existe predict_proba, agrega probabilidad (clasificación)
            if hasattr(model, "predict_proba"):
                try:
                    #### proba = model.predict_proba(X)
                    proba = model.predict_proba(X_np)
                    # Si es binario, agregar prob de clase 1
                    if proba.shape[1] == 2:
                        out["prob_clase_1"] = proba[:, 1]
                    else:
                        # Multiclase: agrega la prob máxima
                        out["prob_max"] = proba.max(axis=1)
                except Exception:
                    pass

            st.success("Listo. Predicciones generadas.")
            st.subheader("Resultado (vista previa)")
            ####### st.dataframe(out.head(20), use_container_width=True)
            st.dataframe(out.head(20), width="stretch")
	    
            # Exportar a Excel en memoria
            buffer = io.BytesIO()
            with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
                out.to_excel(writer, index=False, sheet_name="predicciones")

            st.download_button(
                label="Descargar Excel con predicciones",
                data=buffer.getvalue(),
                file_name="predicciones.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

        except Exception as e:
            st.error(f"Error ejecutando el modelo. Detalle: {e}")
            st.stop()
