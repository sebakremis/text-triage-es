# Logos ML — Laboratorio de Text Mining, Demos y Modelos por Arquetipo

Repositorio de ciencia de datos y entrenamiento offline para **Logos Core**. Genera datasets sintéticos por vertical en PostgreSQL, entrena clasificadores ligeros de intención y riesgo HITL (TF-IDF + modelos lineales calibrados) y exporta artefactos JSON deterministas consumidos directamente por el binario en Go (`logos-core`).

## Arquetipos Soportados

1. **`comercio`**: Ferreterías, sanitarias, corralones, bazares, dietéticas, pet shops y tiendas de mostrador.
2. **`servicios`**: Talleres mecánicos, peluquerías/estética, veterinarias generales y estudios profesionales.
3. **`salud`**: Consultorios médicos, odontología, kinesiología y laboratorios (con reglas estrictas de escalamiento clínico).
4. **`hospedaje`**: Hostels, posadas, cabañas y alquileres temporarios.

## Estructura del Repositorio y Almacenamiento

```text
~/projects/logos-ml/
├── verticales/              # Definición de intenciones, plantillas y semillas por arquetipo
│   ├── comercio/
│   ├── servicios/
│   ├── salud/
│   └── hospedaje/
├── src/                     # Scripts modulares de generación de DB, entrenamiento y exportación
├── notebooks/               # Exploración, matrices de confusión y calibración de umbrales
├── tests/                   # Pruebas unitarias de paridad matemática Python vs Go
├── .env.example
├── requirements.txt
└── README.md

/mnt/datalake/datasets/logos-ml/
├── raw/                     # Corpora sintéticos crudos y volcados de feedback HITL
├── processed/               # Datasets limpios y splits de validación (.parquet)
└── artifacts/               # Modelos exportados (modelo_<arquetipo>.json) listos para Go
```
