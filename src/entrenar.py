import json
import os
from dotenv import load_dotenv
import math
import random
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize


def normalizar_texto(texto: str) -> str:
    """
    Normalización determinista idéntica a la que ejecutará Go en tiempo de inferencia:
    minúsculas, sin diacríticos, solo alfanuméricos y espacios simples.
    """
    texto = texto.lower().strip()
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(ch for ch in texto if unicodedata.category(ch) != "Mn")
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def generar_variantes_whatsapp(texto: str, rng: random.Random) -> list[str]:
    """
    Genera variantes realistas de mensajes de WhatsApp (abreviaturas, saludos y typos leves)
    manteniendo intacta la intención original.
    """
    variantes = {texto}

    reemplazos = [
        (r"\bque\b", "q"),
        (r"\bporque\b", "xq"),
        (r"\bpor favor\b", "xfa"),
        (r"\btenes\b", "tienen"),
        (r"\bcuanto\b", "q sale"),
        (r"\bprecio\b", "valor"),
        (r"\bhola\b", "buenas"),
    ]
    t_abrev = texto
    for patron, sust in reemplazos:
        if rng.random() < 0.5:
            t_abrev = re.sub(patron, sust, t_abrev)
    variantes.add(normalizar_texto(t_abrev))

    prefijos = ["hola ", "buen dia ", "consulta ", "che "]
    if not any(texto.startswith(p.strip()) for p in prefijos):
        variantes.add(normalizar_texto(rng.choice(prefijos) + texto))

    # Simular un typo leve en alguna palabra de al menos 6 letras
    palabras = texto.split()
    candidatas = [i for i, p in enumerate(palabras) if len(p) >= 6 and p.isalpha()]
    if candidatas:
        idx = rng.choice(candidatas)
        palabra = list(palabras[idx])
        pos = rng.randint(1, len(palabra) - 2)
        palabra[pos], palabra[pos + 1] = palabra[pos + 1], palabra[pos]
        palabras_typo = palabras.copy()
        palabras_typo[idx] = "".join(palabra)
        variantes.add(" ".join(palabras_typo))

    return [v for v in variantes if v]


def construir_features(
    textos_train: list[str],
    textos_eval: list[str] | None = None,
):
    """
    Construye vectores TF-IDF combinando n-gramas de palabras (1,2) y caracteres char_wb (3,5),
    aplicando normalización L2 global al vector concatenado para compatibilidad directa con Go.
    """
    vec_word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        sublinear_tf=True,
        norm=None,
        min_df=1,
        max_features=2500,
    )
    vec_char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True,
        norm=None,
        min_df=2,
        max_features=3500,
    )

    Xw_tr = vec_word.fit_transform(textos_train)
    Xc_tr = vec_char.fit_transform(textos_train)

    from scipy.sparse import hstack

    X_tr = normalize(hstack([Xw_tr, Xc_tr]), norm="l2", axis=1)

    if textos_eval is None:
        return X_tr, vec_word, vec_char

    Xw_ev = vec_word.transform(textos_eval)
    Xc_ev = vec_char.transform(textos_eval)
    X_ev = normalize(hstack([Xw_ev, Xc_ev]), norm="l2", axis=1)
    return X_tr, X_ev, vec_word, vec_char


def entrenar_y_exportar(rubro_negocio: str, seed: int = 42) -> Path:
    base_dir = Path(__file__).resolve().parent.parent
    ruta_corpus = base_dir / "verticales" / rubro_negocio / "corpus_entrenamiento.json"
    if not ruta_corpus.exists():
        raise FileNotFoundError(f"No existe el corpus: {ruta_corpus}")

    with ruta_corpus.open("r", encoding="utf-8") as f:
        corpus = json.load(f)

    if corpus.get("rubro_negocio") != rubro_negocio:
        raise ValueError(f"Rubro inconsistente en corpus: {corpus.get('rubro_negocio')}")

    X_raw: list[str] = []
    y_raw: list[str] = []
    meta_intenciones: dict[str, dict] = {}

    for bloque in corpus["intenciones"]:
        etiqueta = bloque["etiqueta"]
        meta_intenciones[etiqueta] = {
            "riesgo_default": bloque["riesgo_default"],
            "plantilla_respuesta": bloque["plantilla_respuesta"],
        }
        for ej in bloque["ejemplos"]:
            norm = normalizar_texto(ej)
            if norm:
                X_raw.append(norm)
                y_raw.append(etiqueta)

    X_arr = np.array(X_raw)
    y_arr = np.array(y_raw)
    clases = sorted(meta_intenciones.keys())

    # 1. Validación Cruzada Estratificada (sin fuga: aumentación solo dentro de cada fold de train)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    f1_scores = []
    y_true_all, y_pred_all = [], []

    for fold, (idx_tr, idx_va) in enumerate(skf.split(X_arr, y_arr)):
        rng_fold = random.Random(seed + fold)
        X_tr_aug, y_tr_aug = [], []
        for txt, lbl in zip(X_arr[idx_tr], y_arr[idx_tr]):
            for var in generar_variantes_whatsapp(txt, rng_fold):
                X_tr_aug.append(var)
                y_tr_aug.append(lbl)

        X_tr_mat, X_va_mat, _, _ = construir_features(X_tr_aug, X_arr[idx_va].tolist())

        clf = LogisticRegression(
            C=3.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(X_tr_mat, y_tr_aug)
        preds = clf.predict(X_va_mat)

        f1_fold = f1_score(y_arr[idx_va], preds, average="macro")
        f1_scores.append(f1_fold)
        y_true_all.extend(y_arr[idx_va])
        y_pred_all.extend(preds)

    f1_medio = float(np.mean(f1_scores))
    print(f"\n=== Evaluación 5-Fold CV para rubro '{rubro_negocio}' ===")
    print(f"F1-Score Macro promedio: {f1_medio:.4f}")
    print(classification_report(y_true_all, y_pred_all, digits=3))

    # 2. Entrenamiento Final sobre el 100% del corpus aumentado
    rng_final = random.Random(seed + 999)
    X_full_aug, y_full_aug = [], []
    for txt, lbl in zip(X_arr, y_arr):
        for var in generar_variantes_whatsapp(txt, rng_final):
            X_full_aug.append(var)
            y_full_aug.append(lbl)

    X_full_mat, vec_word, vec_char = construir_features(X_full_aug)
    modelo_final = LogisticRegression(
        C=3.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=seed,
    )
    modelo_final.fit(X_full_mat, y_full_aug)

    # 3. Empaquetado matemático determinista para Go
    vocab_word = {tok: int(idx) for tok, idx in vec_word.vocabulary_.items()}
    idf_word = [round(float(v), 6) for v in vec_word.idf_]

    vocab_char = {tok: int(idx) for tok, idx in vec_char.vocabulary_.items()}
    idf_char = [round(float(v), 6) for v in vec_char.idf_]

    # Matriz de pesos: shape (num_clases, num_features_word + num_features_char)
    coef_list = [
        [round(float(w), 6) for w in fila]
        for fila in modelo_final.coef_
    ]
    intercept_list = [round(float(b), 6) for b in modelo_final.intercept_]

    artefacto = {
        "schema_version": "1.0",
        "rubro_negocio": rubro_negocio,
        "entrenado_en": datetime.now(timezone.utc).isoformat(),
        "metricas_cv": {
            "f1_macro": round(f1_medio, 4),
            "muestras_semilla": len(X_arr),
            "muestras_aumentadas": len(X_full_aug),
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
        "clases": list(modelo_final.classes_),
        "intenciones_meta": meta_intenciones,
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
        "clasificador_lineal": {
            "tipo": "multinomial_logistic_regression",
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
    entrenar_y_exportar(rubro)