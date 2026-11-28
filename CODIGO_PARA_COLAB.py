# PEGAR EN UNA CELDA NUEVA AL FINAL DEL NOTEBOOK DEL GRUPO, DESPUÉS DE
# EJECUTAR LA CELDA "Entrenamiento del modelo final" (modelo_final).
# No hace falta volver a entrenar el modelo si esa celda ya se ejecutó.

import joblib
import sklearn
from google.colab import files

# Comprobación de que tenemos el modelo F entrenado del notebook.
print("Variables del modelo F:", columnas_finales)
print("Registros de TRAIN:", len(X_f))
print("Versión de scikit-learn:", sklearn.__version__)

# Se exporta exactamente el Pipeline ya entrenado en Colab.
joblib.dump(modelo_final, "modelo_f_jorge_chavez.joblib")

# Descargar el archivo para colocarlo junto a app.py en GitHub.
files.download("modelo_f_jorge_chavez.joblib")
