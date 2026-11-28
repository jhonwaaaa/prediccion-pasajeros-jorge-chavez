"""Aplicación Streamlit, basada en el ejemplo del profesor y en el notebook del Grupo 2.

No usa SMOTE ni clasificación. Mantiene el corte TRAIN 2009-2024 / TEST 2025.
El Excel se carga en la interfaz y el modelo F puede venir de Colab (joblib)
o entrenarse nuevamente con el botón de la segunda sección.
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from bpa_core import (
    MESES, MAPA_MESES, NOMBRE_F, NOMBRE_G, NOMBRE_I, NOMBRE_NAIVE,
    extraer_serie_excel, crear_datos_modelo, construir_modelos,
    validacion_temporal, entrenar_f, evaluar_test_2025, predecir
)

st.set_page_config(page_title="Pasajeros nacionales | Jorge Chávez", page_icon="✈️", layout="wide")
RUTA_MODELO = Path(__file__).resolve().parent / "modelo_f_jorge_chavez.joblib"

st.markdown("""
<style>
.block-container {padding-top: 1.7rem; max-width: 1250px}
[data-testid="stMetric"] {background-color: rgba(125,125,125,.08); padding: 14px; border-radius: 10px}
</style>
""", unsafe_allow_html=True)

st.title("✈️ Predicción de pasajeros nacionales")
st.caption("Aeropuerto Internacional Jorge Chávez · Business Predictive Analytics · Grupo 2")

PAGINAS = ["📊 Exploración de Datos", "⚙️ Entrenamiento del Modelo",
           "🔮 Hacer Predicciones", "📈 Análisis de Resultados"]
pagina = st.sidebar.radio("Navegación", PAGINAS)
st.sidebar.markdown("---")
st.sidebar.caption("Serie histórica del MTC: 2009–2025. Modelo seleccionado: regresión F.")

for nombre, valor in {
    "serie": None,
    "nombre_excel": None,
    "excel_bytes": None,
    "modelo_entrenado": None,
    "origen_modelo": None,
    "tabla_cv": None,
    "detalle_folds": None,
}.items():
    if nombre not in st.session_state:
        st.session_state[nombre] = valor


def mostrar_numero(x):
    return f"{round(float(x)):,}".replace(",", " ")


def modelo_actual():
    """Prioriza el modelo entrenado en sesión; si no, usa el exportado de Colab."""
    if st.session_state.modelo_entrenado is not None:
        return st.session_state.modelo_entrenado, st.session_state.origen_modelo
    if RUTA_MODELO.exists():
        try:
            modelo = joblib.load(RUTA_MODELO)
            # Acepta la exportación de un Pipeline directamente, como en Colab.
            if not hasattr(modelo, "predict"):
                raise ValueError("El archivo joblib no contiene un Pipeline con predict().")
            return modelo, "Exportado desde Colab"
        except Exception as err:
            st.error(f"No se pudo abrir modelo_f_jorge_chavez.joblib: {err}")
            st.info("Verifica que la versión de scikit-learn coincida con la de Colab o entrena F en la sección 2.")
    return None, None


def requiere_excel():
    if st.session_state.serie is None:
        st.warning("Primero carga el Excel del MTC en **Exploración de Datos**.")
        st.stop()
    return st.session_state.serie


def estructura(serie):
    return crear_datos_modelo(serie)


# ============================================================
# 1. EXPLORACIÓN DE DATOS
# ============================================================
if pagina == PAGINAS[0]:
    st.header("1. Exploración de Datos")
    st.write("Sube el Excel original del MTC con las hojas de 2009 a 2025. El archivo se usa en las cuatro secciones durante esta sesión.")
    archivo = st.file_uploader("Seleccionar archivo Excel", type=["xlsx"], help="Excel MTC: tráfico aéreo nacional mensual según aeropuerto de origen")
    if archivo is not None:
        datos_binarios = archivo.getvalue()
        if datos_binarios != st.session_state.excel_bytes:
            try:
                serie_nueva = extraer_serie_excel(datos_binarios)
                # Cambiar el Excel debe invalidar el entrenamiento anterior en sesión.
                st.session_state.serie = serie_nueva
                st.session_state.excel_bytes = datos_binarios
                st.session_state.nombre_excel = archivo.name
                st.session_state.modelo_entrenado = None
                st.session_state.origen_modelo = None
                st.session_state.tabla_cv = None
                st.session_state.detalle_folds = None
                st.success("Excel leído correctamente. Se extrajeron los meses del Jorge Chávez.")
            except Exception as err:
                st.error(f"No se pudo procesar el Excel: {err}")
    if st.session_state.serie is None:
        st.info("Sube el archivo para comenzar. Debe tener las 17 hojas: 2009, 2010, ... y 2025.")
        st.stop()

    serie = st.session_state.serie
    df_train, df_test, df_eda, df_modelo, X_train, y_train = estructura(serie)
    st.caption(f"Archivo cargado: {st.session_state.nombre_excel}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total de meses", len(serie))
    c2.metric("TRAIN 2009–2024", len(df_train))
    c3.metric("TEST 2025", len(df_test))
    c4.metric("Nulos en serie", int(serie.isna().sum().sum()))

    tab1, tab2, tab3 = st.tabs(["📋 Datos", "📉 Gráficos EDA", "🔍 Calidad y variables"])
    with tab1:
        st.subheader("Serie mensual extraída del Excel")
        st.dataframe(serie[["anio", "mes", "pasajeros", "dummy_pandemia"]], use_container_width=True, hide_index=True)
        st.subheader("Estadísticas descriptivas de TRAIN")
        st.dataframe(df_train[["pasajeros"]].describe().round(2), use_container_width=True)
        st.caption("El EDA del notebook utiliza exclusivamente los 192 meses de TRAIN.")
    with tab2:
        st.subheader("Evolución mensual de pasajeros — TRAIN")
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(df_eda["fecha"], df_eda["pasajeros"])
        ax.set_xlabel("Fecha")
        ax.set_ylabel("Pasajeros")
        ax.grid(alpha=0.25)
        st.pyplot(fig); plt.close(fig)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Promedio mensual por año")
            promedio_anual = df_eda.groupby("anio")["pasajeros"].mean()
            fig, ax = plt.subplots(figsize=(7, 4))
            promedio_anual.plot.bar(ax=ax)
            ax.set_xlabel("Año"); ax.set_ylabel("Pasajeros")
            ax.tick_params(axis="x", rotation=65)
            st.pyplot(fig); plt.close(fig)
        with col2:
            st.subheader("Promedio de pasajeros por mes")
            promedio_mensual = df_eda.groupby("mes_num")["pasajeros"].mean()
            fig, ax = plt.subplots(figsize=(7, 4))
            promedio_mensual.plot.bar(ax=ax)
            ax.set_xticklabels(MESES, rotation=70)
            ax.set_xlabel("Mes"); ax.set_ylabel("Pasajeros")
            st.pyplot(fig); plt.close(fig)

        st.subheader("Mapa de calor — año y mes")
        mapa = df_eda.pivot(index="anio", columns="mes_num", values="pasajeros")
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.heatmap(mapa, cmap="Blues", ax=ax)
        ax.set_xticklabels(MESES, rotation=45, ha="right")
        ax.set_xlabel("Mes"); ax.set_ylabel("Año")
        st.pyplot(fig); plt.close(fig)
        st.caption("Los valores muy claros de 2020 indican cantidades bajas; no son datos faltantes.")

    with tab3:
        st.subheader("Valores nulos y duplicados")
        st.write("Nulos por columna en la serie histórica:")
        st.dataframe(serie.isna().sum().rename("Nulos"), use_container_width=True)
        st.metric("Registros duplicados (año, mes)", int(serie.duplicated(["anio", "mes"]).sum()))
        st.subheader("Variables temporales preparadas")
        st.dataframe(df_eda[["fecha", "pasajeros", "lag_1", "lag_12", "media_movil_3", "dummy_pandemia"]].head(15), use_container_width=True, hide_index=True)
        st.info("Al aplicar dropna() a las variables históricas, quedan 180 registros válidos para modelamiento (enero 2010–diciembre 2024).")

# ============================================================
# 2. ENTRENAMIENTO DEL MODELO
# ============================================================
elif pagina == PAGINAS[1]:
    st.header("2. Entrenamiento del Modelo")
    serie = requiere_excel()
    df_train, df_test, df_eda, df_modelo, X_train, y_train = estructura(serie)
    st.write("El modelo principal es la **regresión F**, que utiliza `lag_1` y `mes_num`.")
    st.write("En el Pipeline se aplica `StandardScaler` a `lag_1`, `OneHotEncoder` al mes y `LinearRegression` para pronosticar los pasajeros.")
    ca, cb, cc = st.columns(3)
    ca.metric("TRAIN histórico", "2009–2024")
    cb.metric("Meses válidos", len(X_train))
    cc.metric("TEST reservado", "12 meses (2025)")

    st.subheader("Validación temporal de tres folds")
    folds = pd.DataFrame([
        {"Fold": 1, "Entrenamiento": "Ene. 2010–Dic. 2021", "Meses entrenamiento": 144, "Validación": "Ene.–Dic. 2022", "Meses validación": 12},
        {"Fold": 2, "Entrenamiento": "Ene. 2010–Dic. 2022", "Meses entrenamiento": 156, "Validación": "Ene.–Dic. 2023", "Meses validación": 12},
        {"Fold": 3, "Entrenamiento": "Ene. 2010–Dic. 2023", "Meses entrenamiento": 168, "Validación": "Ene.–Dic. 2024", "Meses validación": 12},
    ])
    st.dataframe(folds, use_container_width=True, hide_index=True)
    st.caption("Los folds respetan el orden cronológico; no se utilizan meses de 2025 para entrenar.")

    modelo_previo, origen = modelo_actual()
    if modelo_previo is not None:
        st.info(f"Modelo F disponible: {origen}. También puedes volver a entrenarlo con TRAIN.")

    if st.button("🚀 Entrenar modelo F y evaluar los cuatro modelos", type="primary", use_container_width=True):
        try:
            with st.spinner("Entrenando con TRAIN y calculando los tres folds..."):
                tabla_cv, detalle = validacion_temporal(X_train, y_train)
                modelo_f = entrenar_f(X_train, y_train)
            st.session_state.modelo_entrenado = modelo_f
            st.session_state.origen_modelo = "Entrenado desde Streamlit con TRAIN (180 meses)"
            st.session_state.tabla_cv = tabla_cv
            st.session_state.detalle_folds = detalle
            st.success("Entrenamiento y validación completados. El modelo F está listo para predecir.")
        except Exception as err:
            st.error(f"Error al entrenar: {err}")

    if st.session_state.tabla_cv is not None:
        st.subheader("Resultados promedio de los tres folds")
        st.dataframe(st.session_state.tabla_cv.round(2), use_container_width=True)
        with st.expander("Ver resultados de cada fold"):
            st.dataframe(st.session_state.detalle_folds.round(2), use_container_width=True, hide_index=True)
        st.caption("En este conjunto de datos, la regresión F obtiene el menor RMSE medio de los cuatro modelos.")

# ============================================================
# 3. HACER PREDICCIONES
# ============================================================
elif pagina == PAGINAS[2]:
    st.header("3. Hacer Predicciones")
    serie = requiere_excel()
    modelo, origen = modelo_actual()
    if modelo is None:
        st.warning("Falta el modelo F. Copia `modelo_f_jorge_chavez.joblib` desde Colab al repositorio o entrena en la sección 2.")
        st.stop()
    st.caption(f"Modelo utilizado: {origen}")
    st.write("Selecciona el año y el mes. La aplicación obtiene automáticamente el valor de `lag_1` y muestra su procedencia.")
    c1, c2 = st.columns(2)
    with c1:
        anio = st.selectbox("Año del pronóstico", options=list(range(2010, 2027)), index=16)
    with c2:
        opciones = MESES[:3] if anio == 2026 else MESES
        mes = st.selectbox("Mes del pronóstico", options=opciones)
    mes_num = MAPA_MESES[mes]

    if anio <= 2024:
        st.warning("Este mes está dentro de TRAIN. Su pronóstico es una consulta histórica, no un TEST independiente.")
    if anio == 2025:
        st.info("Mes de TEST 2025: se utiliza la cantidad REAL de pasajeros del mes anterior, como en el notebook.")
    if anio == 2026 and mes_num > 1:
        st.info("Este es un pronóstico recursivo. Los meses anteriores de 2026 se calculan automáticamente antes de obtener el resultado seleccionado.")

    if st.button("🔮 Calcular pronóstico", type="primary", use_container_width=True):
        try:
            resultado = predecir(serie, modelo, anio, mes_num)
            st.subheader(f"Pronóstico de {mes} de {anio}")
            c1, c2 = st.columns(2)
            c1.metric(f"Pasajeros de {resultado['mes_anterior']} de {resultado['anio_anterior']} (`lag_1`)", mostrar_numero(resultado["lag_1"]))
            c2.metric("Pasajeros pronosticados", mostrar_numero(resultado["prediccion"]))
            st.write(f"**Origen del dato anterior:** {resultado['lag_origen']}")
            st.write(f"**Horizonte:** {resultado['horizonte']}")
            if anio == 2026 and mes_num > 1:
                st.warning("Febrero y marzo utilizan predicciones anteriores; no tienen la misma validación que un pronóstico t+1 con dato real.")
            if resultado["cadena"]:
                st.subheader("Cálculo realizado de forma automática")
                st.dataframe(pd.DataFrame(resultado["cadena"]), use_container_width=True, hide_index=True)
            st.caption("Es una estimación del modelo F, no una cifra observada del MTC.")
        except Exception as err:
            st.error(f"No se pudo calcular el pronóstico: {err}")

# ============================================================
# 4. ANÁLISIS DE RESULTADOS
# ============================================================
elif pagina == PAGINAS[3]:
    st.header("4. Análisis de Resultados")
    serie = requiere_excel()
    modelo, origen = modelo_actual()
    if modelo is None:
        st.warning("Primero exporta el modelo F desde Colab o entrena el modelo en la sección 2.")
        st.stop()
    st.caption(f"Modelo utilizado: {origen}")
    df_train, df_test, df_eda, df_modelo, X_train, y_train = estructura(serie)

    if st.session_state.tabla_cv is None:
        st.info("Para comparar F, G, I y Naive, ejecuta **Entrenar modelo F y evaluar los cuatro modelos** en la sección 2.")
    else:
        st.subheader("Comparación de modelos — Validación temporal 2022–2024")
        tabla = st.session_state.tabla_cv
        st.dataframe(tabla.round(2), use_container_width=True)
        fig, ax = plt.subplots(figsize=(9, 4))
        rmse = tabla["RMSE medio"].sort_values()
        rmse.plot.barh(ax=ax)
        ax.invert_yaxis()
        ax.set_title("Error de los modelos en la validación temporal")
        ax.set_xlabel("RMSE medio (pasajeros)"); ax.set_ylabel("Modelo")
        fig.tight_layout()
        st.pyplot(fig); plt.close(fig)
        st.caption("El modelo F presenta el menor RMSE medio en los tres folds; la mejora frente a Naive es aproximadamente 41,03 %.")
        with st.expander("Resultados por fold"):
            st.dataframe(st.session_state.detalle_folds.round(2), use_container_width=True, hide_index=True)

    st.subheader("Evaluación final con TEST 2025")
    try:
        comparacion_2025, metricas = evaluar_test_2025(serie, modelo)
        c1, c2, c3 = st.columns(3)
        c1.metric("RMSE TEST", mostrar_numero(metricas["RMSE"]))
        c2.metric("MAE TEST", mostrar_numero(metricas["MAE"]))
        c3.metric("R² TEST", f"{metricas['R2']:.4f}")
        st.dataframe(comparacion_2025, use_container_width=True, hide_index=True)
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(comparacion_2025["Mes"], comparacion_2025["Real 2025"], marker="o", label="Pasajeros reales")
        ax.plot(comparacion_2025["Mes"], comparacion_2025["Predicción F"], marker="o", label="Pasajeros predichos")
        ax.set_title("Comparación real vs. predicho — TEST 2025")
        ax.set_xlabel("Mes"); ax.set_ylabel("Pasajeros")
        ax.tick_params(axis="x", rotation=45)
        ax.legend(); ax.grid(alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig); plt.close(fig)
        st.caption("En TEST se calcula cada mes con el dato REAL del mes anterior, no con una predicción recursiva.")
    except Exception as err:
        st.error(f"No se pudieron calcular los resultados de TEST: {err}")

    st.subheader("Proyección de enero a marzo de 2026")
    if modelo is not None:
        tabla_2026 = []
        for n in range(1, 4):
            r = predecir(serie, modelo, 2026, n)
            tabla_2026.append({"Mes": r["mes"], "Pasajeros predichos": round(r["prediccion"]),
                               "Tipo": "t+1, dato anterior real" if n == 1 else f"t+{n}, recursiva"})
        st.dataframe(pd.DataFrame(tabla_2026), use_container_width=True, hide_index=True)
        st.caption("Las proyecciones recursivas de febrero y marzo no son parte de las métricas de TEST 2025.")
