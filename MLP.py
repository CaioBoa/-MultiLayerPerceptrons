# mlp.py
from __future__ import annotations
from typing import List, Optional
import numpy as np

from utils import (
    tanh, dtanh_from_a,
    softmax, one_hot, cross_entropy, accuracy_score,
    xavier_init,
)

class MLP:
    def __init__(
        self,
        input_dim: int,
        hidden_layers: List[int] = [16, 16],
        output_dim: int = 2,        
        lr: float = 0.05,
        max_epochs: int = 500,
        batch_size: Optional[int] = None,
        l2: float = 0.0,
        random_state: Optional[int] = 42,
        track_history: bool = True,
    ):
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers
        self.output_dim = output_dim
        self.lr = lr
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.random_state = random_state
        self.track_history = track_history

        self.params_ = None
        self.loss_history_: List[float] = []
        self.acc_history_: List[float] = []

    # ---------- initialization ----------
    def _init_params(self, rng: np.random.Generator) -> None:
        layer_sizes = [self.input_dim] + self.hidden_layers + [self.output_dim]
        W, b = [], []
        for l in range(1, len(layer_sizes)):
            fan_in = layer_sizes[l-1]
            fan_out = layer_sizes[l]
            W_l = xavier_init(fan_in, fan_out, rng)
            b_l = np.zeros((fan_out, 1))
            W.append(W_l)
            b.append(b_l)
        self.params_ = {"W": W, "b": b}

    # ---------- forward ----------
    def _forward(self, X: np.ndarray):
        """
        X: (m, n_features)
        Retorna:
          caches: lista com A/Z por camada (A0 ... ZL)
          P: (m, K) probabilidades (softmax)
        """
        W, B = self.params_["W"], self.params_["b"]
        A = X.T  
        caches = [{"A": A}]  

        for l in range(len(self.hidden_layers)):
            Z = W[l] @ A + B[l]         
            A = tanh(Z)                 
            caches.append({"Z": Z, "A": A})

        # saída (softmax)
        ZL = W[-1] @ A + B[-1]         
        P = softmax(ZL, axis=0)         
        caches.append({"Z": ZL, "A": P})  
        return caches, P.T              

    # ---------- backward ----------
    def _backward(self, caches, y: np.ndarray, l2: float = 0.0):
        W = self.params_["W"]
        L = len(W)
        m = y.shape[0]

        A0 = caches[0]["A"]    
        A_list = [A0] + [c["A"] for c in caches[1:]]  

        Y = one_hot(y.reshape(-1), self.output_dim).T 

        P = A_list[-1]                                
        dZ = (P - Y) / m

        dW = [None] * L
        dB = [None] * L

        A_prev = A_list[-2]                            
        dW[L-1] = dZ @ A_prev.T + (l2 / m) * W[L-1]
        dB[L-1] = np.sum(dZ, axis=1, keepdims=True)

        for l in reversed(range(L-1)):
            dA = W[l+1].T @ dZ                      
            A_l = A_list[l+1]                          
            dZ = dA * dtanh_from_a(A_l)                 

            A_prev = A_list[l]                          
            dW[l] = dZ @ A_prev.T + (l2 / m) * W[l]
            dB[l] = np.sum(dZ, axis=1, keepdims=True)

        return dW, dB

    # ---------- update ----------
    def _update(self, dW, dB, lr: float) -> None:
        for l in range(len(self.params_["W"])):
            self.params_["W"][l] -= lr * dW[l]
            self.params_["b"][l] -= lr * dB[l]

    # ---------- fit ----------
    def fit(self, X: np.ndarray, y: np.ndarray):
        rng = np.random.default_rng(self.random_state)
        self._init_params(rng)

        m = X.shape[0]
        batch_size = self.batch_size or m

        for epoch in range(1, self.max_epochs + 1):
            idx = rng.permutation(m)
            X_shuf = X[idx]
            y_shuf = y[idx]

            for start in range(0, m, batch_size):
                end = min(start + batch_size, m)
                Xb = X_shuf[start:end]
                yb = y_shuf[start:end]

                caches, _ = self._forward(Xb)
                dW, dB = self._backward(caches, yb, l2=self.l2)
                self._update(dW, dB, self.lr)

            if self.track_history:
                P_full = self.predict_proba(X)        
                Y_full = one_hot(y, self.output_dim)
                loss = cross_entropy(Y_full, P_full)
                y_pred = np.argmax(P_full, axis=1)
                acc = accuracy_score(y, y_pred)
                self.loss_history_.append(loss)
                self.acc_history_.append(acc)

        return {"epochs_run": self.max_epochs}

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Retorna (m, K) com probabilidades por classe.
        Para K=2, a coluna 0 é p(classe 0) e a 1 é p(classe 1).
        """
        _, P = self._forward(X)
        return P

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Retorna os logits (pré-softmax) por classe: (m, K)
        Útil para métricas baseadas em score contínuo.
        """
        W, B = self.params_["W"], self.params_["b"]
        A = X.T
        for l in range(len(self.hidden_layers)):
            A = tanh(W[l] @ A + B[l])
        ZL = W[-1] @ A + B[-1]
        return ZL.T

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Retorna rótulos inteiros 0..K-1 (argmax das probabilidades).
        """
        P = self.predict_proba(X) 
        return np.argmax(P, axis=1)
