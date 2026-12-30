def palabras_relevantes(modelo, vectorizador, texto, limite=8):
    """
    Explicación sencilla para Regresión Logística:
    muestra las características presentes con mayor contribución
    a la clase que el modelo predijo.
    """
    matriz = vectorizador.transform([texto])
    clase = modelo.predict(matriz)[0]
    nombres = vectorizador.get_feature_names_out()
    coeficientes = modelo.coef_

    if len(modelo.classes_) == 2:
        indice_clase = list(modelo.classes_).index(clase)
        pesos = coeficientes[0] if indice_clase == 1 else -coeficientes[0]
    else:
        indice_clase = list(modelo.classes_).index(clase)
        pesos = coeficientes[indice_clase]

    presentes = matriz.toarray()[0] > 0
    contribuciones = matriz.toarray()[0] * pesos
    indices = [i for i, activo in enumerate(presentes) if activo]
    indices.sort(key=lambda i: contribuciones[i], reverse=True)

    return clase, [
        (nombres[i], float(contribuciones[i]))
        for i in indices[:limite]
    ]
