import json
import os
from dotenv import load_dotenv
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.preprocessing import main as preprocesar
from src.base_es import (
    MAPEO_JERGA, STOPWORDS_ES, PREFIJO_SALUDO_PATTERN
)

COLS_NUMERICAS = [
    "n_tokens",
    "n_palabras",
    "hay_mayusculas",
    "n_mayusculas",
    "es_pregunta",
    "n_interrogacion",
    "es_exclamacion",
    "empieza_con_saludo",
    "hay_numeros",
    "ratio_stops",
    "long_media_palabra"
]


def _identity(x):
    return x


def construir_pipeline_modelo(
        seed: int = 42
) -> Pipeline:
    """Combina TF-IDF sobre tokens_lemma con el escalado de features estructurales."""
    preprocesador = ColumnTransformer(
        transformers=[
            (
                "tfidf_word",
                TfidfVectorizer(
                    tokenizer=_identity,
                    preprocessor=_identity,
                    token_pattern=None,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=2,
                ),
                "tokens_sin_stops",
            ),
            (
              "tfidf_char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    lowercase=True,
                    sublinear_tf=True,
                    min_df=1,
                ),
                "ejemplos_norm",
            ),
            (
                "num_features",
                StandardScaler(),
                COLS_NUMERICAS,
            ),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("features", preprocesador),
            (
                "clf",
                LogisticRegression(
                    C=4.0,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
  )


def entrenar(
        rubro_negocio: str, 
        seed: int = 42
)->tuple[Pipeline, float, float]:
    # 1. Cargar y preprocesar el corpus una única vez
    df_corpus = preprocesar(rubro_negocio=rubro_negocio)

    cols_descartar = [
        "riesgo_default",
        "plantilla_respuesta",
        "ejemplos",  # Se usa "ejemplos_norm" para char_wb
        "tokens",  # Se usa "tokens_sin_stops" para tfidf_word
        "tokens_clean",
    ]
    df_base = df_corpus.drop(
        columns=[c for c in cols_descartar if c in df_corpus.columns]
    )
    y_arr = df_base["etiqueta"].to_numpy()

    # 2. Validación Cruzada Estratificada sobre el corpus preprocesado
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    f1_scores = []
    y_true_all, y_pred_all = [], []

    for idx_tr, idx_va in skf.split(df_base, y_arr):
        df_tr = df_base.iloc[idx_tr]
        df_va = df_base.iloc[idx_va]

        pipe_fold = construir_pipeline_modelo(seed=seed)
        pipe_fold.fit(df_tr, df_tr["etiqueta"])
        preds_va = pipe_fold.predict(df_va)

        f1_fold = f1_score(df_va["etiqueta"], preds_va, average="macro")
        f1_scores.append(f1_fold)
        y_true_all.extend(df_va["etiqueta"])
        y_pred_all.extend(preds_va)

    f1_medio = float(np.mean(f1_scores))
    print(f"\n=== Evaluación 5-Fold CV para rubro '{rubro_negocio}' ===")
    print(f"F1-Score Macro promedio: {f1_medio:.4f}")
    print(classification_report(y_true_all, y_pred_all, digits=3))

    # 3. Entrenamiento Final sobre el 100% del corpus
    modelo_final = construir_pipeline_modelo(seed=seed)
    modelo_final.fit(df_base, df_base["etiqueta"])

    return modelo_final, f1_medio, len(df_base)


def exportar(
        modelo_final:Pipeline,
        rubro_negocio:str,
        f1_medio:float,
        n_muestras:float
)->Path:
    # 4. Extracción de transformadores ajustados para serialización en Go
    ct: ColumnTransformer = modelo_final.named_steps["features"]
    vec_word: TfidfVectorizer = ct.named_transformers_["tfidf_word"]
    vec_char: TfidfVectorizer = ct.named_transformers_["tfidf_char"]
    scaler: StandardScaler = ct.named_transformers_["num_features"]
    clf: LogisticRegression = modelo_final.named_steps["clf"]

    vocab_word = {tok: int(idx) for tok, idx in vec_word.vocabulary_.items()}
    idf_word = [round(float(v), 6) for v in vec_word.idf_]

    vocab_char = {tok: int(idx) for tok, idx in vec_char.vocabulary_.items()}
    idf_char = [round(float(v), 6) for v in vec_char.idf_]

    # Parámetros del StandardScaler: z = (x - mean) / scale
    scaler_mean = [round(float(m), 6) for m in scaler.mean_]
    scaler_scale = [round(float(s), 6) for s in scaler.scale_]

    # Matriz de pesos: shape (num_clases, len(vocab_word) + len(vocab_char) + len(COLS_NUMERICAS))
    coef_list = [[round(float(w), 6) for w in fila] for fila in clf.coef_]
    intercept_list = [round(float(b), 6) for b in clf.intercept_]

    # Validación de integridad dimensional antes de guardar
    dim_esperada = len(vocab_word) + len(vocab_char) + len(COLS_NUMERICAS)
    assert clf.coef_.shape[1] == dim_esperada, (
        f"Discrepancia de dimensiones: coef={clf.coef_.shape[1]} vs"
        f" esperada={dim_esperada}"
    )

    # 5. Construcción del artefacto JSON determinístico para logos-core
    artefacto = {
        "schema_version": "1.1",
        "rubro_negocio": rubro_negocio,
        "entrenado_en": datetime.now(timezone.utc).isoformat(),
        "metricas_cv": {
            "f1_macro": round(f1_medio, 4),
            "muestras_totales": n_muestras,
        },
        "preprocesamiento": {
            "token_pattern": r"[a-zA-ZáéíóúüñÁÉÍÓÚÜÑ0-9]+|[^\w\s]",
            "mapeo_jerga": MAPEO_JERGA,
            "stopwords": sorted(list(STOPWORDS_ES)),
            "prefijo_saludo_pattern": PREFIJO_SALUDO_PATTERN
        },
        "hiperparametros_inferencia": {
            "sublinear_tf": True,
            "l2_normalize": True,
            "umbral_confianza_auto": 0.72,
            "umbral_margen_minimo": 0.15,
            "palabras_escalamiento_obligatorio": [
                "cuenta corriente",
                "fiado",
                "descuento",
                "rebaja",
                "reclamo",
                "devolucion",
                "garantia",
                "fallado",
                "roto",
                "queja",
                "credito",
            ],
        },
        "clases": list(clf.classes_),
        "vectorizador": {
            "word": {
                "ngram_range": [1, 2],
                "vocabulario": vocab_word,
                "idf": idf_word,
            },
            "char_wb": {
                "ngram_range": [3, 5],
                "vocabulario": vocab_char,
                "idf": idf_char,
            },
        },
        "escalador_numerico": {
            "columnas": COLS_NUMERICAS,
            "mean": scaler_mean,
            "scale": scaler_scale,
        },
        "clasificador_lineal": {
            "tipo": "multinomial_logistic_regression",
            "dimension_entrada": dim_esperada,
            "coeficientes": coef_list,
            "interceptos": intercept_list,
        },
    }

    load_dotenv()
    datalake_dir = Path(os.getenv("DATALAKE_ML_DIR"))
    ruta_salida = datalake_dir / "artifacts" / f"modelo_{rubro_negocio}.json"
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    with ruta_salida.open("w", encoding="utf-8") as f:
        json.dump(artefacto, f, ensure_ascii=False, separators=(",", ":"))

    tam_kb = ruta_salida.stat().st_size / 1024
    print(f"[OK] Modelo exportado a: {ruta_salida} ({tam_kb:.1f} KB)")
    return ruta_salida

if __name__ == "__main__":
    rubro = sys.argv[1] if len(sys.argv) > 1 else "comercio"
    modelo, f1_medio, n_muestras = entrenar(rubro)
    exportar(
        modelo,
        rubro_negocio=rubro,
        f1_medio=f1_medio,
        n_muestras=n_muestras
        )