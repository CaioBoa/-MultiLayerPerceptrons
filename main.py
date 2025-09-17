# main.py
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt  # << ADICIONADO

from data import make_varying_classification, plot_classification_data
from scaler import MinMaxScaler
from utils import cross_entropy, one_hot, accuracy_score, train_test_split
from MLP import MLP

def main():
    n_classes  = 2       
    n_features = 2      
    n_samples = 1000
    clusters_per_class = [2, 1]
    hidden_layers = [1]

    # 1) Dados
    X, y = make_varying_classification(
        n_samples=n_samples,
        n_classes=n_classes,
        n_features=n_features,
        clusters_per_class=clusters_per_class,
        class_sep=1.2,
        flip_y=0.0,
        random_state=42,
    )
    if n_features == 2:
        plot_classification_data(X, y, title=f"Dados Gerados (K={n_classes})")

    # 2) Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=7)

    # 3) Escala [-1, 1]
    scaler = MinMaxScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # 4) Modelo 
    mlp = MLP(
        input_dim=n_features,
        hidden_layers=hidden_layers,
        output_dim=n_classes,    
        lr=0.05,
        max_epochs=500,
        batch_size=64,
        l2=1e-4,
        random_state=7,
        track_history=True,
    )

    mlp.fit(X_train_s, y_train)

    # 5) Avaliação (use CE + argmax)
    P_tr = mlp.predict_proba(X_train_s)                
    yhat_tr = mlp.predict(X_train_s)                  
    loss_tr = cross_entropy(one_hot(y_train, n_classes), P_tr)
    acc_tr  = accuracy_score(y_train, yhat_tr)

    P_te = mlp.predict_proba(X_test_s)                
    yhat_te = mlp.predict(X_test_s)                    
    loss_te = cross_entropy(one_hot(y_test, n_classes), P_te)
    acc_te  = accuracy_score(y_test, yhat_te)

    print("=== RESULTADOS ===")
    print(f"Train  -> Loss: {loss_tr:.4f} | Acc: {acc_tr:.4f}")
    print(f"Test   -> Loss: {loss_te:.4f} | Acc: {acc_te:.4f}")

    # 6) Gráfico de loss por época
    if mlp.track_history and len(mlp.loss_history_) > 0:
        plt.figure(figsize=(6, 4))
        plt.plot(mlp.loss_history_, linewidth=2)
        plt.xlabel("Época")
        plt.ylabel("Loss (Cross-Entropy)")
        plt.title("Evolução da Loss no Treino")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

        # Gráfico de acurácia
        if len(mlp.acc_history_) == len(mlp.loss_history_):
            plt.figure(figsize=(6, 4))
            plt.plot(mlp.acc_history_, linewidth=2)
            plt.xlabel("Época")
            plt.ylabel("Acurácia (Treino)")
            plt.title("Evolução da Acurácia no Treino")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()

if __name__ == "__main__":
    main()

