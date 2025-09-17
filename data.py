from __future__ import annotations
import numpy as np
from sklearn.datasets import make_classification
import matplotlib.pyplot as plt

def make_varying_classification(
    n_samples: int,
    n_classes: int,
    n_features: int,
    clusters_per_class,
    class_sep: float = 1.2,           
    flip_y: float = 0.2,
    random_state: int = 42,
    shuffle: bool = False,
):
    """
    Gera dados sintéticos com nº de clusters variável por classe,
    usando make_classification de forma simplificada.

    - Divide amostras de forma uniforme entre as classes
    - n_informative = n_features
    - n_redundant = 0
    - class_sep e flip_y ajustáveis
    """
    clusters_per_class = list(clusters_per_class)
    if n_classes < 2 or len(clusters_per_class) != n_classes:
        raise ValueError("clusters_per_class deve ter n_classes elementos e n_classes >= 2.")

    # Divide amostras uniformemente
    base = n_samples // n_classes
    counts = [base] * n_classes
    for i in range(n_samples - base * n_classes):
        counts[i] += 1

    X_parts, y_parts = [], []
    for c, m_c in enumerate(counts):
        seed_c = (random_state + 10007 * (c + 1)) % (2**31 - 1)
        X_c, _ = make_classification(
            n_samples=m_c,
            n_features=n_features,
            n_informative=n_features,
            n_redundant=0,
            n_repeated=0,
            n_classes=2,                # make_classification exige >=2
            n_clusters_per_class=clusters_per_class[c],
            weights=[1.0, 0.0],         # força só uma classe
            class_sep=class_sep,
            flip_y=flip_y,
            shuffle=True,
            random_state=seed_c,
        )
        X_parts.append(X_c)
        y_parts.append(np.full(m_c, c, dtype=int))

    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)

    if shuffle:
        rng = np.random.default_rng(random_state)
        idx = rng.permutation(X.shape[0])
        X, y = X[idx], y[idx]

    return X, y

def plot_classification_data(X: np.ndarray, y: np.ndarray, title: str = "Synthetic Data"):
    """
    Plota os dados 2D gerados por make_varying_classification.
    
    Parâmetros:
      X : np.ndarray (n_samples, 2) -> features
      y : np.ndarray (n_samples,)   -> rótulos (0, 1, ..., n_classes-1)
      title : título opcional do gráfico
    """
    if X.shape[1] != 2:
        raise ValueError("O plot só funciona para n_features=2.")
    
    plt.figure(figsize=(6, 6))
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y, cmap="tab10", edgecolor="k", s=40, alpha=0.8)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title(title)
    plt.legend(*scatter.legend_elements(), title="Classes")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.show()

