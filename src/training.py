from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

from src.preprocessing import limpiar_texto

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "dataset.csv"
MODEL_DIR = ROOT / "models"

def entrenar():
    datos = pd.read_csv(DATA_PATH)

    requeridas = {"texto", "sentimiento"}
    if not requeridas.issubset(datos.columns):
        raise ValueError("El CSV debe tener las columnas: texto,sentimiento")

    datos = datos.dropna(subset=["texto", "sentimiento"])
    if datos["sentimiento"].nunique() < 2:
        raise ValueError("Se necesitan al menos dos categorías.")

    X_train, X_test, y_train, y_test = train_test_split(
        datos["texto"],
        datos["sentimiento"],
        test_size=0.25,
        random_state=42,
        stratify=datos["sentimiento"]
    )

    vectorizador = TfidfVectorizer(
        preprocessor=limpiar_texto,
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True
    )

    X_train_vec = vectorizador.fit_transform(X_train)
    X_test_vec = vectorizador.transform(X_test)

    modelo = LogisticRegression(max_iter=1000, random_state=42)
    modelo.fit(X_train_vec, y_train)

    predicciones = modelo.predict(X_test_vec)
    print(f"Exactitud (accuracy): {accuracy_score(y_test, predicciones):.3f}")
    print("\nInforme de clasificación:")
    print(classification_report(y_test, predicciones, zero_division=0))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(modelo, MODEL_DIR / "modelo.joblib")
    joblib.dump(vectorizador, MODEL_DIR / "vectorizador.joblib")
    print(f"\nModelo guardado en: {MODEL_DIR}")

if __name__ == "__main__":
    entrenar()
