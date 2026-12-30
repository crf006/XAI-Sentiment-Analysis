import re

def limpiar_texto(texto: str) -> str:
    """Normaliza espacios y mayúsculas sin eliminar negaciones."""
    texto = str(texto).lower().strip()
    texto = re.sub(r"[^a-záéíóúüñ\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto)
    return texto
