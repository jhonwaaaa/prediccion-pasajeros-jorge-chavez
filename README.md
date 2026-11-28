# Streamlit — Pronóstico de pasajeros nacionales, Jorge Chávez

Esta aplicación adapta **la navegación de cuatro secciones del ejemplo del profesor** a los cálculos del notebook `TrabajoParcialGrupo2 (7)(1).ipynb` del Grupo 2. **No usa SMOTE ni regresión logística**, porque se trata de una regresión de pasajeros, no de clasificación.

## Archivos del proyecto

- `app.py`: interfaz Streamlit con cuatro secciones.
- `bpa_core.py`: lectura del Excel, TRAIN/TEST, tres folds, regresiones F/G/I, referencia Naive y predicciones.
- `requirements.txt`: librerías para Streamlit Cloud.
- `CODIGO_PARA_COLAB.py`: código para copiar y pegar en una celda nueva de Colab.
- `modelo_f_jorge_chavez.joblib`: **lo crearás tú en Colab; no está incluido en el ZIP**, porque debe proceder del modelo final entrenado en tu notebook.

## 1. Exportar el modelo desde Colab

Abre tu notebook y **ejecuta primero la celda de entrenamiento del modelo final** (`modelo_final = base_f.fit(X_f, y_train)`). Después agrega una nueva celda al final con el contenido de `CODIGO_PARA_COLAB.py` y ejecútala. Descarga `modelo_f_jorge_chavez.joblib`.

Si el código no encuentra `modelo_final`, ejecuta en orden las celdas anteriores de tu notebook (incluyendo las variables `columnas_finales` y `X_f`).

## 2. Preparar GitHub

Descomprime este ZIP. Copia el archivo descargado `modelo_f_jorge_chavez.joblib` **en la misma carpeta que `app.py`**. Sube los archivos de esa carpeta a un repositorio de GitHub (no subas el ZIP cerrado como único archivo).

Estructura esperada:

```text
app.py
bpa_core.py
requirements.txt
modelo_f_jorge_chavez.joblib
README.md
CODIGO_PARA_COLAB.py
```

**No hace falta subir el Excel a GitHub.** Se carga desde la aplicación cuando la abres.

## 3. Publicar en Streamlit Community Cloud

Conecta el repositorio de GitHub y elige `app.py` como archivo principal. Cuando la aplicación abra, entra en **Exploración de Datos** y sube el Excel del MTC con hojas anuales **2009 a 2025**. El archivo se comparte entre las cuatro secciones durante esa sesión.

El nombre del Excel puede variar, pero debe conservar la estructura del archivo original: una hoja por año, la fila de Jorge Chávez y los doce valores de enero a diciembre. El código revisa que se obtengan **204 registros** (17 años × 12 meses).

## 4. Qué mostrar en la exposición

1. **Exploración de Datos**: sube el Excel y comprueba TRAIN 192 / TEST 12; muestra los gráficos de TRAIN.
2. **Entrenamiento del Modelo**: muestra los folds de 2022, 2023 y 2024. Presiona **Entrenar modelo F y evaluar los cuatro modelos** para reconstruir las métricas. Esto usa únicamente TRAIN.
3. **Hacer Predicciones**: selecciona enero, febrero o marzo de 2026. La pantalla muestra `lag_1` (mes anterior), su procedencia y la predicción. Enero usa diciembre 2025 real; febrero y marzo se calculan recursivamente.
4. **Análisis de Resultados**: muestra comparación F/G/I/Naive, RMSE/MAE/R² del TEST 2025 y gráfico real vs. predicho.

## Valores esperados con el Excel original

- TRAIN = 192 registros (enero 2009 a diciembre 2024).
- TEST = 12 registros (enero a diciembre 2025).
- Entrenamiento válido tras `dropna()` = 180 registros (enero 2010 a diciembre 2024).
- RMSE promedio F (validación) ≈ **25 130,66**.
- RMSE del TEST 2025 ≈ **34 820,00**; MAE ≈ **27 887,46**; R² ≈ **0,2376**.
- Proyección enero 2026 ≈ **629 852**; febrero ≈ **611 141**; marzo ≈ **592 021** pasajeros.

Estos valores deben coincidir si se utilizan **el mismo Excel y modelo entrenado** del notebook. Si se utiliza otro Excel, los resultados pueden ser distintos.

## Advertencias metodológicas

- TEST 2025 se evalúa mes a mes utilizando el valor **real** del mes anterior; no se utiliza 2025 para entrenar.
- Enero 2026 es t+1 con dato anterior real. Febrero t+2 y marzo t+3 usan predicciones anteriores. No se atribuyen a febrero y marzo las métricas de TEST de t+1.
- La regresión seleccionada es F (`lag_1` y `mes_num`). `lag_12`, `media_movil_3` y `dummy_pandemia` se preparan para la comparación de modelos, pero no entran en F.
- El archivo `.joblib` es un objeto Python serializado: solo debes cargar el que generaste tú en Colab, nunca un archivo desconocido.
- Si el `.joblib` no se abre por diferencias de versiones de scikit-learn, verifica la versión que imprime Colab y ajusta `requirements.txt` en GitHub; también puedes entrenar F directamente desde la segunda sección.
