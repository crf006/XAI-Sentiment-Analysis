# MiniSentiment AI

Laboratorio educativo de análisis de sentimientos en español con Python, TF-IDF y Regresión Logística. Diseñado para ejecutarse localmente en computadores sin GPU.

## Requisitos
- Python 3.9 o superior
- 4 GB de RAM recomendados
- No requiere GPU ni conexión a internet después de instalar dependencias

## Instalación en Windows

Abre PowerShell o CMD dentro de esta carpeta:

```bash
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Entrenar el modelo

```bash
python -m src.training
```

Esto crea `models/modelo.joblib` y `models/vectorizador.joblib`, e imprime las métricas de evaluación.

## Abrir la aplicación

```bash
streamlit run app.py
```

Streamlit abrirá la aplicación en el navegador local.

## Estructura

```text
MiniSentimentAI/
├── data/                  # Datos etiquetados
├── models/                # Modelos entrenados (se crean al entrenar)
├── src/
│   ├── preprocessing.py   # Limpieza del texto
│   ├── training.py        # Entrenamiento y evaluación
│   └── explain.py         # Explicación de palabras influyentes
├── app.py                 # Interfaz web local
├── requirements.txt
└── README.md
```

## Dataset de demostración
`data/dataset.csv` contiene ejemplos didácticos pequeños y equilibrados. No es un corpus de investigación ni permite afirmar que el modelo tenga rendimiento general. Para un proyecto académico, amplía el conjunto de datos, revisa manualmente las etiquetas y conserva un conjunto de prueba independiente.

## Consideraciones
- La clasificación es de polaridad: positiva, negativa o neutral; no identifica emociones complejas.
- Las probabilidades son puntuaciones estimadas por el clasificador, no certezas.
- El sarcasmo, las expresiones regionales, los dobles sentidos y las frases ambiguas pueden producir errores.
- El preprocesamiento conserva negaciones como “no”, “nunca” y “jamás”.
