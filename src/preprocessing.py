import pandas as pd
import json
from pathlib import Path
import re
import sys
from src.base_es import(
    MAPEO_JERGA, STOPWORDS_ES, PREFIJO_SALUDO_PATTERN
)

def identity(x):
  """
  Función identidad top-level para TfidfVectorizer pre-tokenizado (serializable con joblib).
  """
  return x

# Patrones (identicos a regexp en Go)
_REGLAS_JERGA = [
    (re.compile(rf"\b{re.escape(abrev)}\b", re.IGNORECASE), palabra)
    for abrev, palabra in MAPEO_JERGA.items()
]
_TOKEN_PATTERN = re.compile(r"[a-zA-ZáéíóúüñÁÉÍÓÚÜÑ0-9]+|[^\w\s]")
_PUNCT_PATTERN = re.compile(r"^[^\w\s]+$")
_NUM_PATTERN = re.compile(r"^\d+([.,]\d+)?$")

# Patron de saludo inicial

_PREFIJO_SALUDO_RE = re.compile(PREFIJO_SALUDO_PATTERN, re.IGNORECASE)


def detectar_saludo_inicial(texto: str) -> bool:
  """Indica si el mensaje comienza con una fórmula de saludo."""
  return bool(_PREFIJO_SALUDO_RE.match(texto))


def quitar_saludo_si_hay_contenido(texto: str) -> str:
  """Elimina el saludo inicial solo si después de él queda una consulta real (al menos 2 palabras)."""
  sin_saludo = _PREFIJO_SALUDO_RE.sub("", texto).strip()
  # Filtramos tokens alfanuméricos para no contar signos sueltos como palabras
  palabras_restantes = [t for t in tokenizar_texto(sin_saludo) if t.isalpha()]
  if len(palabras_restantes) >= 2:
    return sin_saludo
  return texto


def cargar_corpus(
        rubro:str="comercio"
)->pd.DataFrame:
    base_dir = Path(__file__).resolve().parent.parent
    ruta_corpus = base_dir / "verticales" / rubro / "corpus_train.json"
    with ruta_corpus.open("r", encoding="utf-8") as f:
        corpus_raw = json.load(f)

    return pd.DataFrame(corpus_raw['intenciones']).explode(
        'ejemplos', ignore_index=True
    )


def _preservar_capitalizacion(
        match: re.Match, reemplazo:str
)->str:
    """
    Adapta la capitalización del reemplazo según cómo estaba escrita la abreviatura.
    """
    original = match.group(0)
    if original.isupper() and len(original) > 1:
        return reemplazo.upper()
    if original[0].isupper():
        return reemplazo.capitalize()
    return reemplazo


def normalizar_jerga(
        texto:str
)->str:
    """
    Expande abreviaturas comunes de WhatsApp antes de pasar el texto a spaCy,
    conservando signos y mayusculas originales.
    """
    resultado = texto

    for patron, reemplazo in _REGLAS_JERGA:
        resultado = patron.sub(
            lambda m, r=reemplazo: _preservar_capitalizacion(m,r),
            resultado,
        )

    return resultado


def tokenizar_texto(
        texto:str
)->list[str]:
    """Divide un texto en palabras/números y signos de puntuación individuales."""
    return _TOKEN_PATTERN.findall(texto)


def tokenizar(
        serie:pd.Series
)->list[list[str]]:
    """
    Tokeniza una Serie de textos ya normalizados
    """
    return [tokenizar_texto(t) for t in serie.fillna("").astype(str)]


def limpiar_tokens(
        tokens:list[str],
        quitar_stops:bool=True,
        quitar_punct:bool=True,
        quitar_nums:bool=False,
        lowercase:bool=True,
        min_len:int=1
)->list[str]:
    """
    Filtra y normaliza una lista de tokens crudos (strings).
    """
    resultado = []

    for tok in tokens:
        if quitar_punct and _PUNCT_PATTERN.match(tok):
            continue
        if quitar_nums and _NUM_PATTERN.match(tok):
            continue

        tok_norm = tok.lower() if lowercase else tok

        if quitar_stops and tok_norm.lower() in STOPWORDS_ES:
            continue

        if len(tok_norm) >= min_len:
            resultado.append(tok_norm)

    return resultado

# Configuraciones segun variable:
CONFIG_LIMPIEZA = {
    "tokens_clean": {
        "quitar_stops": False,
        "quitar_punct": True,
    },
    "tokens_sin_stops": {
        "quitar_stops": True,
        "quitar_punct": True,
    }
}

# Feature Engineering

def _extraer_metricas_tokens(
        tokens: list[str],
        empieza_con_saludo: bool = False
) -> dict:
    """
    Extrae señales estructurales, ortográficas y de puntuación de tokens crudos.
    """
    palabras = [t for t in tokens if t.isalpha()]

    n_tokens = len(tokens)
    n_palabras = len(palabras)

    # Palabras completamente en mayúsculas de más de 1 letra ("Gritos") 
    palabras_mayus = [t for t in palabras if t.isupper() and len(t) > 1]

    n_interrogacion = sum(1 for t in tokens if "?" in t)
    n_exclamacion = sum(1 for t in tokens if "!" in t)
    n_numeros = sum(1 for t in tokens if _NUM_PATTERN.match(t))

    # Ratios normalizados por cantidad de palabras (evitan sesgo por mensajes largos)
    ratio_stops = (
        round(sum(1 for t in palabras if t.lower() in STOPWORDS_ES) / n_palabras, 3)
        if n_palabras > 0
        else 0.0
    )
    
    long_media_palabra = (
        round(sum(len(t) for t in palabras) / n_palabras,2)
        if n_palabras > 0
        else 0.0
    )

    return {
        "n_tokens": n_tokens,
        "n_palabras": n_palabras,
        "hay_mayusculas": len(palabras_mayus) > 0,
        "n_mayusculas": len(palabras_mayus),
        "es_pregunta": n_interrogacion > 0,
        "n_interrogacion": n_interrogacion,
        "es_exclamacion": n_exclamacion > 0,
        "hay_numeros": n_numeros > 0,
        "empieza_con_saludo": empieza_con_saludo, 
        "ratio_stops": ratio_stops,
        "long_media_palabra": long_media_palabra,
    }


def obtener_features_tokens(
    df: pd.DataFrame, 
    col_tokens: str = "tokens",
    col_saludo: str | None = "empieza_con_saludo",
) -> pd.DataFrame:
    """
    Calcula features estructurales sobre una columna de objetos Doc y los une al DataFrame.
    """
    if col_saludo and col_saludo in df.columns:
        features_series = [
            _extraer_metricas_tokens(toks, empieza_con_saludo=bool(saludo))
            for toks, saludo in zip(df[col_tokens], df[col_saludo])
        ]
    else:
        features_series = [
            _extraer_metricas_tokens(toks, empieza_con_saludo=detectar_saludo_inicial(" ".join(toks)))
            for toks in df[col_tokens]
        ]

    features_df = pd.DataFrame(features_series, index=df.index)
    # Evitamos duplicar la columna si ya existía temporalmente en df
    df_limpio = df.drop(columns=[col_saludo], errors="ignore")
    return pd.concat([df_limpio, features_df], axis=1)


def main(
        rubro_negocio:str="comercio",
        corpus_df:pd.DataFrame | None=None
)->pd.DataFrame:
    if corpus_df is None:
        corpus_df = cargar_corpus(
            rubro=rubro_negocio
        )

    # Normalizar jerga y detectar si empieza con saludo ANTES de recortarlo
    textos_jerga = (
        corpus_df["ejemplos"].fillna("").astype(str).apply(normalizar_jerga)
    )
    corpus_df["empieza_con_saludo"] = textos_jerga.apply(detectar_saludo_inicial)

    # Quitar saludo inicial solo si queda una consulta de al menos 2 palabras
    corpus_df["ejemplos_norm"] = textos_jerga.apply(
        quitar_saludo_si_hay_contenido
    )

    # Tokenizar
    corpus_df['tokens'] = tokenizar(corpus_df['ejemplos_norm'])

    # Limpieza: genera columnas tokens_clean y tokens_sin_stops
    for nombre_col, params in CONFIG_LIMPIEZA.items():
        corpus_df[nombre_col] = corpus_df['tokens'].apply(
            lambda toks: limpiar_tokens(toks, **params)
        )

    # Obtener features estructurales
    corpus_df = obtener_features_tokens(
        corpus_df, 
        col_tokens="tokens",
        col_saludo="empieza_con_saludo"
    )

    return corpus_df


def entry_point():
    rubro = sys.argv[1] if len(sys.argv) > 1 else "comercio"
    main(rubro)

if __name__ == "__main__":
    entry_point()
