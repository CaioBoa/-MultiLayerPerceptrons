import numpy as np
np.set_printoptions(precision=10, suppress=False)

x = np.array([0.5, -0.2], dtype=float)        
y = 1.0                                         
W1 = np.array([[ 0.3, -0.1],
               [ 0.2,  0.4]], dtype=float)     
b1 = np.array([0.1, -0.2], dtype=float)          
W2 = np.array([[0.5, -0.3]], dtype=float)      
b2 = 0.2                                        
eta = 0.3                      

def tanh(z):
    return np.tanh(z)

def dtanh(z):
    return 1.0 - np.tanh(z)**2

def mse(y_true, y_pred):
    return (y_true - y_pred)**2

z1 = W1 @ x + b1                
a1 = tanh(z1)                    
z2 = W2 @ a1 + b2               
y_hat = tanh(z2)[0]             

L = mse(y, y_hat)

dL_dyhat = -2.0 * (y - y_hat)
dhat_dz2 = dtanh(z2)[0]
delta2 = dL_dyhat * dhat_dz2 
dL_dW2 = delta2 * a1.reshape(1, -1)
dL_db2 = delta2

dL_da1 = (W2.T * delta2).reshape(-1)
da1_dz1 = dtanh(z1)
delta1 = dL_da1 * da1_dz1

dL_dW1 = np.outer(delta1, x)
dL_db1 = delta1

W2_new = W2 - eta * dL_dW2
b2_new = b2 - eta * dL_db2

W1_new = W1 - eta * dL_dW1
b1_new = b1 - eta * dL_db1

def p(label, value):
    print(f"{label}\n{value}\n")

print("=== EXERCISE 1 — MANUAL CALCULATION (CODED) ===\n")

p("Input x (shape 2,)", x)
p("Target y (scalar)", y)

p("W1 (2x2)", W1)
p("b1 (2,)", b1)
p("W2 (1x2)", W2)
p("b2 (scalar)", b2)
p("Learning rate eta", eta)

p("z1 = W1 @ x + b1", z1)
p("a1 = tanh(z1)", a1)
p("z2 = W2 @ a1 + b2", z2)
p("y_hat = tanh(z2)", y_hat)

p("Loss L = (y - y_hat)^2", L)

p("dL/dy_hat = -2*(y - y_hat)", dL_dyhat)
p("d(y_hat)/dz2 = 1 - tanh(z2)^2", dhat_dz2)
p("delta2 = dL/dz2", delta2)
p("dL/dW2 = delta2 * a1^T", dL_dW2)
p("dL/db2 = delta2", dL_db2)

p("dL/da1 = W2^T * delta2", dL_da1)
p("da1/dz1 = 1 - tanh(z1)^2", da1_dz1)
p("delta1 = dL/dz1 = (W2^T*delta2) ⊙ (1 - tanh(z1)^2)", delta1)
p("dL/dW1 = delta1 ⊗ x^T", dL_dW1)
p("dL/db1 = delta1", dL_db1)

p("W2_new = W2 - eta * dL/dW2", W2_new)
p("b2_new = b2 - eta * dL/db2", b2_new)
p("W1_new = W1 - eta * dL/dW1", W1_new)
p("b1_new = b1 - eta * dL/db1", b1_new)
