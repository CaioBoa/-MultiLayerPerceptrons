# scaler.py
from __future__ import annotations
import numpy as np

class MinMaxScaler:
    """
    Escala os dados para o intervalo [-1, 1].
    """
    def __init__(self):
        self.min_: np.ndarray | None = None
        self.max_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "MinMaxScaler":
        self.min_ = X.min(axis=0)
        self.max_ = X.max(axis=0)
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.min_ is None or self.max_ is None:
            raise RuntimeError("Scaler não ajustado. Chame fit() antes de transform().")
        
        # normaliza para [0, 1]
        X_norm = (X - self.min_) / (self.max_ - self.min_ + 1e-12)
        # reescala para [-1, 1]
        return 2.0 * X_norm - 1.0
    
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
