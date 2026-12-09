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
from datetime import datetime, timezone

import joblib
import sklearn

from src.preprocessing import main as preprocesar, identity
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


def construir_pipeline_modelo(
        seed: int = 42
) -> Pipeline:
    """Combina TF-IDF sobre tokens_lemma con el escalado de features estructurales."""
    preprocesador = ColumnTransformer(
        transformers=[
            (
                "tfidf_word",
                TfidfVectorizer(
                    tokenizer=identity,
                    preprocessor=identity,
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
    modelo_final: Pipeline,
    rubro_negocio: str,
    f1_medio: float,
    n_muestras: int,
) -> tuple[Path, Path]:
    """Serializa el Pipeline entrenado con joblib y guarda un JSON liviano

    de metadatos y reglas de inferencia para producción en Python.
    """
    load_dotenv()
    datalake_dir = Path(os.getenv("DATALAKE_DIR", "./datalake"))
    artifacts_dir = datalake_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    ruta_modelo = artifacts_dir / f"modelo_{rubro_negocio}.joblib"
    ruta_meta = artifacts_dir / f"modelo_{rubro_negocio}_meta.json"

    # Serializar el Pipeline completo (TF-IDF + StandardScaler + LogisticRegression)
    joblib.dump(modelo_final, ruta_modelo, compress=3)

    # Guardar metadatos de auditoría y reglas operativas en JSON
    clf = modelo_final.named_steps["clf"]
    metadata = {
        "schema_version": "2.0",
        "rubro_negocio": rubro_negocio,
        "entrenado_en": datetime.now(timezone.utc).isoformat(),
        "entorno": {
            "scikit_learn_version": sklearn.__version__,
            "artefacto_modelo": ruta_modelo.name,
        },
        "metricas_cv": {
            "f1_macro": round(float(f1_medio), 4),
            "muestras_totales": int(n_muestras),
        },
        "clases": list(clf.classes_),
        "reglas_inferencia": {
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
    }

    with ruta_meta.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    tam_kb = ruta_modelo.stat().st_size / 1024
    print(f"[OK] Pipeline serializado en: {ruta_modelo} ({tam_kb:.1f} KB)")
    print(f"[OK] Metadatos guardados en: {ruta_meta}")

    return ruta_modelo, ruta_meta


def main(
        rubro_negocio:str
):
    modelo, f1_medio, n_muestras = entrenar(rubro_negocio=rubro_negocio)
    exportar(
            modelo,
            rubro_negocio=rubro,
            f1_medio=f1_medio,
            n_muestras=n_muestras
            )
    

if __name__ == "__main__":
    rubro = sys.argv[1] if len(sys.argv) > 1 else "comercio"
    main(rubro_negocio=rubro)
    
    