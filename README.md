# text-triage-es

Pipeline modular de **Text Mining y Clasificación de Intenciones** en español rioplatense para el triaje y enrutamiento de mensajes cortos no estructurados.

El proyecto aborda el problema operativo de clasificar consultas entrantes (por ejemplo, mensajes de atención al cliente) combinando **procesamiento de lenguaje natural determinístico** (sin dependencias de modelos neuronales pesados), **ingeniería de rasgos estructurales/ortográficos**, **TF-IDF híbrido (palabras y subcadenas de caracteres)** y **reglas de decisión basadas en confianza y riesgo**.

---

## Arquitectura del Pipeline

```text
Mensaje crudo (texto libre)
   │
   ├─► 1. Normalización de jerga ("xq" -> "porque", "hs" -> "horas", etc.)
   ├─► 2. Detección y recorte condicional de saludo inicial
   │      └─ Conserva saludos puros ("Hola buen día!") y limpia saludos en consultas ("Hola, qué horario tienen?")
   ├─► 3. Tokenización determinística por expresiones regulares (Python estándar `re`)
   │
   ▼
Extracción de Características (ColumnTransformer)
   ├── [A] TF-IDF Palabras (unigramas y bigramas sobre tokens filtrados sin stopwords)
   ├── [B] TF-IDF Caracteres (`char_wb`, n-gramas de 3 a 5 caracteres para tolerar errores de tipeo y morfología)
   └── [C] 11 Rasgos Estructurales y Ortográficos (StandardScaler):
         • Longitud en tokens y palabras
         • Uso de mayúsculas sostenidas (señal de énfasis/urgencia)
         • Signos de interrogación y exclamación
         • Presencia de valores numéricos (códigos de seguimiento, importes, horarios)
         • Presencia de saludo inicial, ratio de stopwords y longitud media de palabra
   │
   ▼
Clasificador Lineal (Regresión Logística Multinomial balanceada)
   │
   ▼
Motor de Decisión / Triaje (`predict.py`)
   ├── Evalúa probabilidad máxima (`top_1`), margen sobre `top_2` y palabras clave de escalamiento
   └── Determina respuesta automática vs. derivación a operador humano
```

---

## Arquetipos Soportados
El sistema está diseñado para adaptarse por configuración a distintas verticales de negocio mediante archivos JSON independientes en verticales/:

1. **`comercio`**: Venta minorista de mercaderias con entrega a domicilio.
2. **`servicios`**: Reservas/turnos para servicios.


## Estructura del Repositorio y Almacenamiento

```text
~/projects/text-triage-es/
├── verticales/              # Corpora de ejemplo segun la actividad para el entrenamiento
│   ├── comercio/
│   ├── servicios/
├── src/                     # Scripts modulares de procesamiento, entrenamiento y predicciones
├── notebooks/               # Exploración, matrices de confusión y calibración de umbrales
├── .env.example             # Variables de entorno
├── requirements.txt
└── README.md

[DATALAKE_DIR]
└── artifacts/           # Almacenamiento de modelos serializados (.joblib) y metadatos (_meta.json)
```

---

## Decisiones Técnicas Destacadas
* **Sin fuga de datos**: Todo el ajuste de vocabulario TF-IDF y escalado numérico (StandardScaler) se ejecuta estrictamente dentro de cada partición de StratifiedKFold durante la validación cruzada.
* **Cero dependencias externas de NLP**: Se reemplazaron modelos pesados de etiquetado gramatical por tokenización determinística con re y n-gramas de caracteres.
* **Tratamiento condicional de saludos**: El preprocesador detecta el saludo como señal binaria (empieza_con_saludo) pero lo recorta del texto si existen al menos dos palabras posteriores con contenido, evitando que el peso léxico del saludo inicial opaque la intención real.
* **Desacoplamiento entre modelo y reglas**: El pipeline entrenado se persiste con `joblib`, mientras que los umbrales de confianza y listas de escalamiento obligatorio residen en un archivo *_meta.json editable.

---

## Instalación y Uso

1. Configurar el entorno:

```bash
git clone [https://github.com/sebakremis/text-triage-es.git](https://github.com/sebakremis/text-triage-es.git)
cd text-triage-es

python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Opcionalmente, configura la ruta de salida de artefactos editando DATALAKE_DIR en `.env.example` y copiando a .env:
```bash
cp .env.example .env
```

2. Entrenar y evaluar un modelo:

Ejecuta el entrenamiento con validación cruzada estratificada (5 folds) y genera los artefactos .joblib y _meta.json:

```bash
python -m src.train comercio
# o para la vertical de servicios:
python -m src.train servicios
```

3. Ejecutar inferencia sobre un mensaje:
```bash
python -m src.predict
```

Ejemplo de salida:
```json
{
  "mensaje_original": "Hola buen día, por dónde anda mi pedido #4582?",
  "texto_normalizado": "por dónde anda mi pedido #4582?",
  "intencion": "gestion_pedidos",
  "confianza": 0.9142,
  "margen": 0.8510,
  "probabilidades": {
    "gestion_pedidos": 0.9142,
    "consulta_general": 0.0632,
    "saludo_inicial": 0.0226
  }
}
```



