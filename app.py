from pathlib import Path
import streamlit as st
import pandas as pd
import joblib

from src.preprocessing import limpiar_texto
from src.explain import palabras_relevantes

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "modelo.joblib"
VECTORIZER_PATH = ROOT / "models" / "vectorizador.joblib"

st.set_page_config(page_title="MiniSentiment AI", page_icon="🧠", layout="centered")
st.title("🧠 MiniSentiment AI")
st.caption("Laboratorio educativo de análisis de sentimientos en español")

if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
    st.warning("Todavía no existe un modelo entrenado. Ejecuta primero: `python -m src.training`")
    st.stop()

@st.cache_resource
def cargar_componentes():
    return (
        joblib.load(MODEL_PATH),
        joblib.load(VECTORIZER_PATH)
    )

modelo, vectorizador = cargar_componentes()

st.markdown("### 1. Prueba el clasificador")
texto = st.text_area(
    "Escribe una frase u opinión:",
    value="Me encanta la calidad del servicio, fue excelente.",
    height=100
)

if st.button("Analizar sentimiento", type="primary"):
    if not texto.strip():
        st.info("Escribe un texto para analizar.")
    else:
        vector = vectorizador.transform([texto])
        prediccion = modelo.predict(vector)[0]
        probabilidades = modelo.predict_proba(vector)[0]

        st.subheader(f"Resultado: {prediccion.upper()}")
        resultados = pd.DataFrame({
            "Categoría": modelo.classes_,
            "Probabilidad": probabilidades
        }).sort_values("Probabilidad", ascending=False)

        st.bar_chart(resultados, x="Categoría", y="Probabilidad")
        st.dataframe(
            resultados.assign(
                Probabilidad=resultados["Probabilidad"].map(lambda x: f"{x:.1%}")
            ),
            hide_index=True,
            use_container_width=True
        )

        st.markdown("### 2. ¿Qué palabras influyeron?")
        _, relevantes = palabras_relevantes(modelo, vectorizador, texto)
        if relevantes:
            st.write("Características presentes con mayor contribución estimada:")
            st.dataframe(
                pd.DataFrame(relevantes, columns=["Palabra o expresión", "Contribución"]),
                hide_index=True,
                use_container_width=True
            )
        else:
            st.info("El texto no contiene términos reconocidos por el vocabulario aprendido.")

        st.caption("Las probabilidades son estimaciones del modelo, no certezas. Las explicaciones muestran contribuciones aproximadas de características.")

with st.expander("Aprende cómo funciona"):
    st.markdown("""
    1. **Preprocesamiento:** normaliza el texto y conserva negaciones.
    2. **TF-IDF:** representa palabras y pares de palabras mediante valores numéricos.
    3. **Regresión logística:** aprende pesos que ayudan a separar las categorías.
    4. **Predicción:** estima la probabilidad de cada categoría para un texto nuevo.

    Este conjunto de datos es pequeño y didáctico. No representa todos los usos del español.
    """)

st.divider()
st.caption("MiniSentiment AI · Prototipo educativo local · No utiliza GPU ni servicios externos.")
