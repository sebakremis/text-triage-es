import json
import os
from dotenv import load_dotenv
from pathlib import Path
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.preprocessing import main as preprocesar

def preparar_mensaje(
        texto:str,
        rubro_negocio:str
):
    '''
    Aplica el mismo preprocesameinento de entrenamiento a un mensaje nuevo
    
    '''

    df= pd.DataFrame({
        "ejemplos": [texto]
    })

    return preprocesar(
        rubro_negocio=rubro_negocio,
        corpus_df=df
    )
    


def predecir(
        texto:str,
        modelo:Pipeline,
        meta:dict,
        rubro_negocio:str = "comercio"
)->dict:


    df_input = preparar_mensaje(texto, rubro_negocio=rubro_negocio)
    probs = modelo.predict_proba(df_input)[0]
    clases = meta["clases"]

    ranking = sorted(zip(clases,probs), key= lambda x:x[1], reverse=True)
    top1_clase, top1_prob = ranking[0]
    top2_clase, top2_prob = ranking[1]

    return {
        "mensaje_original": texto,
        "texto_normalizado": df_input["ejemplos_norm"].iloc[0],
        "intencion": top1_clase,
        "confianza": round(float(top1_prob),4),
        "margen": round(float(top1_prob-top2_prob),4),
        "probabilidades": {c: round(float(p),4) for c,p in ranking}
    }


def main():
    rubro_negocio = "comercio"
    texto = "Hola, atienden hoy?"

    # Cargar modelo pre entrenado y metadatos
    load_dotenv()
    datalake_dir = Path(os.getenv("DATALAKE_DIR", "./datalake"))
    artifacts_dir = datalake_dir / "artifacts"
    ruta_modelo = artifacts_dir / f"modelo_{rubro_negocio}.joblib"
    ruta_meta = artifacts_dir / f"modelo_{rubro_negocio}_meta.json"

    modelo = joblib.load(ruta_modelo)

    with ruta_meta.open("r",encoding="utf-8") as f:
        meta = json.load(f)

    resultado = predecir(
        texto=texto,
        modelo=modelo,
        meta=meta,
        rubro_negocio=rubro_negocio
    )
    print(resultado)

if __name__ == "__main__":
    main()

