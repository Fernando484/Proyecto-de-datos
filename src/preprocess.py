# =============================================================================
# preprocess.py: limpieza del texto para TF-IDF.
#
# He decidido hacer esto a parte, con estas reglas:
#   - Minúsculas: "Energy" y "energy" son la misma palabra.
#   - Quitar stopwords (the, of, and...): no distinguen clases.
#   - Quitar plurales (developing -> develop): el EDA muestra muchas variantes
#     de una misma palabra.
#   - Solo palabras alfabéticas de 3+ letras: fuera números, signos...
#
# Los embeddings contextuales NO, eso va con el texto original.
# =============================================================================
import spacy

# Desactivo "parser" y "ner" (análisis de frases
# y de nombres propios) porque no los usamos y así va mucho más rápido.
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])


def limpiar_textos(textos, batch_size=500):
    """Recibe una lista de textos y devuelve otra lista con cada texto limpio."""
    limpios = []
    # nlp.pipe procesa los textos por lotes: mucho más rápido que uno a uno
    for doc in nlp.pipe(textos, batch_size=batch_size):
        tokens = [
            t.lemma_.lower()          # forma base de la palabra, en minúsculas
            for t in doc
            if t.is_alpha             # solo letras (fuera números y signos)
            and not t.is_stop         # fuera palabras vacías
            and len(t) >= 3           # fuera palabras de 1 o 2 letras
        ]
        limpios.append(" ".join(tokens))
    return limpios