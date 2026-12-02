from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
import math

def extraer_ngramas(
      tokens_list: list[str], 
      n: int = 1
):
    """Calcula frecuencias de n-gramas a partir de una lista de tokens (strings)."""
    if len(tokens_list) < n:
       return Counter()
    
    ngrams = [" ".join(tokens_list[i : i + n]) for i in range(len(tokens_list) - n + 1)]

    return Counter(ngrams)


def sumar_counters(serie_counters):
  total = Counter()
  for c in serie_counters:
    total.update(c)
  return total


def visualizar_ngramas(
    df, col_etiqueta="etiqueta", col_ngramas="unigramas", top_n=10
):
    # 1. Agregar frecuencias por cada etiqueta
    conteos = {
        etiqueta: sumar_counters(grupo[col_ngramas])
        for etiqueta, grupo in df.groupby(col_etiqueta)
    }
    etiquetas = list(conteos.keys())
    n_etiquetas = len(etiquetas)

    # 2. Configurar cuadrícula de subplots (2 columnas)
    ncols = 2
    nrows = math.ceil(n_etiquetas / ncols)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(16, 5 * nrows))
    axes = axes.flatten() if n_etiquetas > 1 else [axes]
    sns.set_style("darkgrid")

    # 3. Dibujar cada etiqueta en su propio subplot
    for i, etiqueta in enumerate(etiquetas):
        top_ngrams = conteos[etiqueta].most_common(top_n)
        x_names = [ngram for ngram, count in top_ngrams]
        y_values = [count for ngram, count in top_ngrams]

        # Barras horizontales (x=valores, y=etiquetas) para evitar rotación de texto
        sns.barplot(x=y_values, y=x_names, ax=axes[i], palette="viridis", hue=x_names, legend=False)
        axes[i].set_title(f"Etiqueta: {etiqueta}", fontsize=14, fontweight="bold")
        axes[i].set_xlabel("Frecuencia", fontsize=11)
        axes[i].set_ylabel(col_ngramas, fontsize=11)

    # Ocultar subplots sobrantes si el número de etiquetas es impar
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.show()