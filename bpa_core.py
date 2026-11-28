"""Procesamiento y predicción siguiendo TrabajoParcialGrupo2 (7)(1).ipynb.

El Excel del MTC tiene una hoja por año y los meses enero-diciembre en D:O.
Este módulo no usa test de 2025 para entrenar el modelo F.
"""

import io
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MESES = [
    "Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio",
    "Julio", "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"
]
MAPA_MESES = {m: i + 1 for i, m in enumerate(MESES)}
AEROPUERTOS_NB = (
    'Lima - Lima - "Internacional Jorge Chávez"',
    'Lima - (Internacional Jorge Chávez)',
)
NOMBRE_F = "Regresion F - Lag 1 y Mes"
NOMBRE_G = "Regresion G - Lags y Mes"
NOMBRE_I = "Regresion I - Lags, Mes y Dummy"
NOMBRE_NAIVE = "Naive - Ultimo mes real"
COLUMNAS_F = ["lag_1", "mes_num"]


def extraer_serie_excel(archivo):
    """Replica el filtro Jorge Chávez y la transformación ancho->largo (2009–2025)."""
    if isinstance(archivo, bytes):
        archivo = io.BytesIO(archivo)
    registros = []
    with pd.ExcelFile(archivo) as libro:
        faltantes = [str(anio) for anio in range(2009, 2026) if str(anio) not in libro.sheet_names]
        if faltantes:
            raise ValueError("El Excel debe incluir las hojas 2009–2025. Faltan: " + ", ".join(faltantes))
        for anio in range(2009, 2026):
            # En el notebook se utiliza read_excel con la primera fila como encabezado.
            tabla = pd.read_excel(libro, sheet_name=str(anio))
            if "Unnamed: 1" not in tabla.columns:
                raise ValueError(f"No se encontró la columna del aeropuerto en la hoja {anio}.")
            filas = tabla.loc[tabla["Unnamed: 1"].isin(AEROPUERTOS_NB)]
            if len(filas) != 1:
                raise ValueError(f"Debe existir una fila del Jorge Chávez en {anio}. Se encontraron {len(filas)}.")
            for mes_num in range(1, 13):
                valor = filas.iloc[0, mes_num + 2]  # D:O, mismas columnas del notebook
                numero = pd.to_numeric(valor, errors="coerce")
                if pd.isna(numero) or not np.isfinite(numero) or numero < 0:
                    raise ValueError(f"Dato de pasajeros no válido en {MESES[mes_num - 1]} de {anio}.")
                registros.append({
                    "anio": anio,
                    "mes": MESES[mes_num - 1],
                    "pasajeros": int(numero),
                })
    serie = pd.DataFrame(registros)
    if len(serie) != 204 or serie.duplicated(["anio", "mes"]).any():
        raise ValueError("El Excel no produjo 204 meses únicos de 2009 a 2025.")
    condicion = (serie["anio"] == 2020) & serie["mes"].isin(
        ["Marzo", "Abril", "Mayo", "Junio", "Julio", "Agosto", "Septiembre"]
    )
    serie["dummy_pandemia"] = np.where(condicion, 1, 0)
    return serie


def crear_datos_modelo(serie):
    """192 meses TRAIN; 12 meses TEST; 180 filas de modelado por lag_12."""
    serie = serie.sort_values(["anio", "mes"], key=lambda c: c.map(MAPA_MESES) if c.name == "mes" else c).reset_index(drop=True)
    df_train = serie.iloc[:192].copy()
    df_test = serie.iloc[192:].copy()
    if not (len(df_train) == 192 and len(df_test) == 12 and
            df_train.iloc[-1]["anio"] == 2024 and df_test.iloc[0]["anio"] == 2025):
        raise ValueError("No coincide el corte temporal TRAIN 2009–2024 / TEST 2025.")
    df_eda = df_train.copy()
    df_eda["mes_num"] = df_eda["mes"].map(MAPA_MESES)
    df_eda["fecha"] = pd.to_datetime(dict(year=df_eda["anio"], month=df_eda["mes_num"], day=1))
    df_eda["lag_1"] = df_eda["pasajeros"].shift(1)
    df_eda["lag_12"] = df_eda["pasajeros"].shift(12)
    df_eda["media_movil_3"] = df_eda["pasajeros"].shift(1).rolling(window=3).mean()
    df_modelo = df_eda[["fecha", "pasajeros", "lag_1", "lag_12", "dummy_pandemia", "media_movil_3"]].copy()
    df_modelo["mes_num"] = df_modelo["fecha"].dt.month
    df_modelo = df_modelo.dropna().copy()
    if len(df_modelo) != 180 or df_modelo["fecha"].min() != pd.Timestamp('2010-01-01'):
        raise ValueError("No quedaron los 180 meses de entrenamiento válidos previstos.")
    X_train = df_modelo[["lag_1", "lag_12", "dummy_pandemia", "media_movil_3", "mes_num"]]
    y_train = df_modelo["pasajeros"]
    return df_train, df_test, df_eda, df_modelo, X_train, y_train


def construir_modelos():
    """Pipelines idénticos a las regresiones F, G, I del notebook."""
    candidatos = {}
    for nombre, numericas, columnas in [
        (NOMBRE_F, ["lag_1"], ["lag_1", "mes_num"]),
        (NOMBRE_G, ["lag_1", "lag_12"], ["lag_1", "lag_12", "mes_num"]),
        (NOMBRE_I, ["lag_1", "lag_12", "dummy_pandemia"], ["lag_1", "lag_12", "mes_num", "dummy_pandemia"]),
    ]:
        preprocessor = ColumnTransformer([
            ("num", StandardScaler(), numericas),
            ("cat_nom", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["mes_num"]),
        ])
        candidatos[nombre] = (Pipeline([
            ("preprocessor", preprocessor),
            ("model", LinearRegression()),
        ]), columnas)
    return candidatos


def validacion_temporal(X_train, y_train):
    """Tres cortes (144, 156, 168) y doce meses por fold, como el notebook."""
    n_validacion = 12
    cortes = [len(X_train)-3*n_validacion, len(X_train)-2*n_validacion, len(X_train)-n_validacion]
    resultados = []
    por_fold = []
    for nombre, (estimador, columnas) in construir_modelos().items():
        rmse_cv, mae_cv, r2_cv = [], [], []
        for indice, corte in enumerate(cortes, start=1):
            X_ent = X_train[columnas].iloc[:corte]
            y_ent = y_train.iloc[:corte]
            X_val = X_train[columnas].iloc[corte:corte+n_validacion]
            y_val = y_train.iloc[corte:corte+n_validacion]
            estimador.fit(X_ent, y_ent)
            pred = estimador.predict(X_val)
            rmse = mean_squared_error(y_val, pred)**0.5
            mae = mean_absolute_error(y_val, pred)
            r2 = r2_score(y_val, pred)
            rmse_cv.append(rmse); mae_cv.append(mae); r2_cv.append(r2)
            por_fold.append({"Modelo": nombre, "Fold": indice, "Año validación": 2021+indice,
                             "Entrenamiento": corte, "Validación": 12,
                             "RMSE": rmse, "MAE": mae, "R2": r2})
        resultados.append({"Modelo": nombre, "RMSE medio": np.mean(rmse_cv),
                           "DE RMSE": np.std(rmse_cv), "MAE medio": np.mean(mae_cv),
                           "R2 medio": np.mean(r2_cv)})
    # Naive: pronóstico = pasajeros reales del mes anterior
    rmse_naive, mae_naive, r2_naive = [], [], []
    for indice, corte in enumerate(cortes, start=1):
        y_val = y_train.iloc[corte:corte+n_validacion]
        pred = X_train["lag_1"].iloc[corte:corte+n_validacion]
        rmse = mean_squared_error(y_val, pred)**0.5
        mae = mean_absolute_error(y_val, pred)
        r2 = r2_score(y_val, pred)
        rmse_naive.append(rmse); mae_naive.append(mae); r2_naive.append(r2)
        por_fold.append({"Modelo": NOMBRE_NAIVE, "Fold": indice, "Año validación": 2021+indice,
                         "Entrenamiento": corte, "Validación": 12,
                         "RMSE": rmse, "MAE": mae, "R2": r2})
    resultados.append({"Modelo": NOMBRE_NAIVE, "RMSE medio": np.mean(rmse_naive),
                       "DE RMSE": np.std(rmse_naive), "MAE medio": np.mean(mae_naive),
                       "R2 medio": np.mean(r2_naive)})
    tabla = pd.DataFrame(resultados).set_index("Modelo").sort_values("RMSE medio")
    rmse_referencia = tabla.loc[NOMBRE_NAIVE, "RMSE medio"]
    tabla["Reducción RMSE frente a Naive (%)"] = (rmse_referencia - tabla["RMSE medio"]) / rmse_referencia * 100
    return tabla, pd.DataFrame(por_fold)


def entrenar_f(X_train, y_train):
    pipeline, columnas = construir_modelos()[NOMBRE_F]
    return pipeline.fit(X_train[columnas], y_train)


def evaluar_test_2025(serie, modelo):
    """Evaluación t+1: previos REALES (diciembre 2024 y enero-noviembre 2025)."""
    valores = []
    for n in range(12):
        actual = serie.iloc[192+n]
        anterior = serie.iloc[192+n-1]
        entrada = pd.DataFrame({"lag_1": [float(anterior["pasajeros"])], "mes_num": [n+1]})
        pronostico = float(modelo.predict(entrada[COLUMNAS_F])[0])
        valores.append({"Mes": actual["mes"], "Real 2025": int(actual["pasajeros"]),
                        "Lag 1 real": int(anterior["pasajeros"]), "Predicción F": round(pronostico),
                        "Error absoluto": round(abs(float(actual["pasajeros"])-pronostico)),
                        "_pred_cruda": pronostico})
    df = pd.DataFrame(valores)
    y_real = df["Real 2025"]
    y_pred = df["_pred_cruda"]
    metricas = {"RMSE": mean_squared_error(y_real, y_pred)**0.5,
                "MAE": mean_absolute_error(y_real, y_pred),
                "R2": r2_score(y_real, y_pred)}
    return df.drop(columns=["_pred_cruda"]), metricas


def predecir(serie, modelo, anio, mes_num):
    """Meses 2010-2025 t+1 con dato real; ene-mar 2026 recursivos."""
    if anio < 2010 or anio > 2026 or mes_num not in range(1, 13):
        raise ValueError("Fecha fuera del periodo permitido.")
    if anio == 2026 and mes_num > 3:
        raise ValueError("Solo están implementados enero, febrero y marzo de 2026.")
    if anio <= 2025:
        fecha_prev = pd.Timestamp(year=anio, month=mes_num, day=1) - pd.DateOffset(months=1)
        fila = serie.loc[(serie["anio"] == fecha_prev.year) & (serie["mes"] == MESES[fecha_prev.month-1])]
        if len(fila) != 1:
            raise ValueError("No existe un dato real del mes anterior en el Excel.")
        anterior = float(fila.iloc[0]["pasajeros"])
        pred = float(modelo.predict(pd.DataFrame({"lag_1": [anterior], "mes_num": [mes_num]})[COLUMNAS_F])[0])
        return {"anio": anio, "mes_num": mes_num, "mes": MESES[mes_num-1],
                "mes_anterior": MESES[fecha_prev.month-1], "anio_anterior": fecha_prev.year,
                "lag_1": anterior, "lag_origen": "Real del Excel", "prediccion": pred,
                "horizonte": "t+1", "cadena": []}
    # Para 2026, reproducir exactamente el bucle recursivo de la celda 105:
    ultimo = float(serie.iloc[-1]["pasajeros"])
    cadena = []
    for mes in range(1, mes_num+1):
        anterior = ultimo
        pred = float(modelo.predict(pd.DataFrame({"lag_1": [anterior], "mes_num": [mes]})[COLUMNAS_F])[0])
        cadena.append({"Mes": MESES[mes-1], "Lag 1 utilizado": round(anterior),
                      "Origen de Lag 1": "Real dic. 2025" if mes == 1 else "Predicción anterior",
                      "Pronóstico": round(pred)})
        ultimo = pred
    return {"anio": anio, "mes_num": mes_num, "mes": MESES[mes_num-1],
            "mes_anterior": "Diciembre" if mes_num == 1 else MESES[mes_num-2],
            "anio_anterior": 2025 if mes_num == 1 else 2026,
            "lag_1": anterior, "lag_origen": "Real del Excel" if mes_num == 1 else "Predicción anterior",
            "prediccion": pred, "horizonte": f"t+{mes_num}", "cadena": cadena}
