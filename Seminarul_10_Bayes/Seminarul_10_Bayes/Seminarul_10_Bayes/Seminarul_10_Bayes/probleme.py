import numpy as np
from sklearn.metrics import cohen_kappa_score

print("=== PROBLEME SUPLIMENTARE - SEMINARUL 10 ===\n")

# Problema 1: Probabilitate totală
# P(c) = (0,32; 0,30; 0,28; 0,10), P(A|c) = (0,25; 0,15; 0,18; 0,24). Calculați P(A) și P(c₄|A).
P_c = np.array([0.32, 0.30, 0.28, 0.10])
P_A_given_c = np.array([0.25, 0.15, 0.18, 0.24])

P_A = np.sum(P_c * P_A_given_c)
P_c4_given_A = (P_A_given_c[3] * P_c[3]) / P_A

print("Problema 1:")
print(f"P(A) = {P_A:.4f}")
print(f"P(c4|A) = {P_c4_given_A:.4f}\n")


# Problema 2: Histogramă
# Într-o clasă cu 40 observații, 8 sunt într-un interval de lățime 2. Calculați densitatea.
# Dacă celula are și lățime 4 pe a doua axă, care este densitatea 2D?
n_k = 40
n_jk = 8
delta_x = 2
densitate_1D = n_jk / (n_k * delta_x)

delta_y = 4
volum_2D = delta_x * delta_y
densitate_2D = n_jk / (n_k * volum_2D)

print("Problema 2:")
print(f"Densitate 1D: {densitate_1D:.4f}")
print(f"Densitate 2D: {densitate_2D:.4f}\n")


# Problema 3: Clasificare cu priori
# Două clase: g₁=0, g₂=4, T=4, x=1,5. Comparați priori egali cu (0,1; 0,9).
g1, g2 = 0.0, 4.0
T = 4.0
x = 1.5

d1_sq = ((x - g1) ** 2) / T
d2_sq = ((x - g2) ** 2) / T

# Priori egali (0.5, 0.5)
scor_pen_egali_1 = d1_sq - 2 * np.log(0.5)
scor_pen_egali_2 = d2_sq - 2 * np.log(0.5)
clasa_egali = "Clasa 1" if scor_pen_egali_1 < scor_pen_egali_2 else "Clasa 2"

# Priori inegali (0.1, 0.9)
scor_pen_inegali_1 = d1_sq - 2 * np.log(0.1)
scor_pen_inegali_2 = d2_sq - 2 * np.log(0.9)
clasa_inegali = "Clasa 1" if scor_pen_inegali_1 < scor_pen_inegali_2 else "Clasa 2"

print("Problema 3:")
print(f"Distanțe pătratice: d1^2 = {d1_sq:.4f}, d2^2 = {d2_sq:.4f}")
print(f"Priori egali (0.5, 0.5): Scor penalizat 1 = {scor_pen_egali_1:.4f}, Scor penalizat 2 = {scor_pen_egali_2:.4f} -> Decizie: {clasa_egali}")
print(f"Priori inegali (0.1, 0.9): Scor penalizat 1 = {scor_pen_inegali_1:.4f}, Scor penalizat 2 = {scor_pen_inegali_2:.4f} -> Decizie: {clasa_inegali}\n")


# Problema 4: Evaluarea predicțiilor
# C = [[8,2],[1,4]]. Calculați acuratețea globală, medie, Pₑ și Kappa.
C = np.array([[8, 2],
              [1, 4]])
N = np.sum(C)
r = np.sum(C, axis=1)  # totaluri pe randuri
c = np.sum(C, axis=0)  # totaluri pe coloane

A_global = np.trace(C) / N
A_clase = np.diag(C) / r
A_medie = np.mean(A_clase)

Pe = np.sum(r * c) / (N ** 2)
kappa = (A_global - Pe) / (1 - Pe)

print("Problema 4:")
print(f"Acuratețe globală A: {A_global:.4f}")
print(f"Acuratețe pe clase: {A_clase}")
print(f"Acuratețe medie: {A_medie:.4f}")
print(f"Acord așteptat Pe: {Pe:.4f}")
print(f"Indicele Cohen-Kappa: {kappa:.4f}")
