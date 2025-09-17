# Verificação do Exercício 1 (MLP 2–2–1, tanh em todas as camadas, MSE) com PyTorch
# Reproduz exatamente os valores do enunciado e um passo de GD (lr=0.3)
# Requer: pip install torch

import torch
torch.set_printoptions(precision=10, sci_mode=False)

# ----- 1) Dados e hiperparâmetros do enunciado -----
x = torch.tensor([0.5, -0.2], dtype=torch.double).view(1, 2)  # (1,2)
y = torch.tensor([1.0], dtype=torch.double).view(1, 1)        # (1,1)
eta = 0.3                                                    # taxa de aprendizado

# Pesos/vieses iniciais
W1_init = torch.tensor([[0.3, -0.1],
                        [0.2,  0.4]], dtype=torch.double)     # (2,2)  out x in
b1_init = torch.tensor([0.1, -0.2], dtype=torch.double)       # (2,)
W2_init = torch.tensor([[0.5, -0.3]], dtype=torch.double)     # (1,2)
b2_init = torch.tensor([0.2], dtype=torch.double)             # (1,)

# ----- 2) Define a rede 2-2-1 com tanh em todas as camadas -----
class TanhMLP221(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(2, 2, bias=True, dtype=torch.double)
        self.l2 = torch.nn.Linear(2, 1, bias=True, dtype=torch.double)
        self.tanh = torch.nn.Tanh()
        # Carrega os pesos/vieses EXATOS do enunciado
        with torch.no_grad():
            self.l1.weight.copy_(W1_init)
            self.l1.bias.copy_(b1_init)
            self.l2.weight.copy_(W2_init)
            self.l2.bias.copy_(b2_init)

    def forward(self, x):
        # Também retornamos z's e a's para imprimir passo a passo
        z1 = x @ self.l1.weight.t() + self.l1.bias          # (1,2)
        a1 = self.tanh(z1)                                   # (1,2)
        z2 = a1 @ self.l2.weight.t() + self.l2.bias         # (1,1)
        yhat = self.tanh(z2)                                 # (1,1)
        return yhat, z1, a1, z2

model = TanhMLP221()

# Otimizador SGD com a MESMA taxa
opt = torch.optim.SGD(model.parameters(), lr=eta)

# ----- 3) Forward inicial + loss (MSE para 1 amostra) -----
yhat, z1, a1, z2 = model(x)
loss = (y - yhat).pow(2).mean()  # para 1 amostra, mean == valor escalar

print("== FORWARD INICIAL ==")
print("z1:", z1)
print("a1 = tanh(z1):", a1)
print("z2:", z2)
print("y_hat = tanh(z2):", yhat)
print("Loss (MSE):", loss, "\n")

# ----- 4) Backward: gradientes exatos via autograd -----
opt.zero_grad()
loss.backward()  # computa dL/d(param)

print("== GRADIENTES (antes da atualização) ==")
print("dL/dW2:", model.l2.weight.grad)
print("dL/db2:", model.l2.bias.grad)
print("dL/dW1:", model.l1.weight.grad)
print("dL/db1:", model.l1.bias.grad, "\n")

# ----- 5) Atualização (um passo de GD) -----
opt.step()

print("== PARÂMETROS ATUALIZADOS ==")
print("W2_new:", model.l2.weight.data)
print("b2_new:", model.l2.bias.data)
print("W1_new:", model.l1.weight.data)
print("b1_new:", model.l1.bias.data, "\n")

# ----- 6) Sanity check: forward e loss após o update -----
with torch.no_grad():
    yhat_new, z1_new, a1_new, z2_new = model(x)
    loss_new = (y - yhat_new).pow(2).mean()

print("== FORWARD APÓS UPDATE ==")
print("z1_new:", z1_new)
print("a1_new:", a1_new)
print("z2_new:", z2_new)
print("y_hat_new:", yhat_new)
print("Loss nova (deve diminuir):", loss_new)
