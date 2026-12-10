"""Probleme individuale: rezolvări complete și interpretări."""
import numpy as np
from scipy.cluster.hierarchy import linkage, cut_tree

print("=== PROBLEME INDIVIDUALE - SEMINARUL 11 ===\n")

# Problema 1 – Distanța euclidiană
# A=(1,2), B=(4,6). Calculați distanța.
# Scrieți diferența pe fiecare coordonată, ridicați la pătrat și adunați. Extrageți radicalul. Verificați cu np.linalg.norm().
a = np.array([1, 2])
b = np.array([4, 6])
diff = a - b
dist_manual = np.sqrt(np.sum(diff ** 2))
dist_norm = np.linalg.norm(a - b)

print("Problema 1:")
print(f"Diferențe coordonate: {diff}")
print(f"Distanța euclidiană calculată manual: {dist_manual:.4f}")
print(f"Distanța euclidiană np.linalg.norm: {dist_norm:.4f}\n")


# Problema 2 – Criterii de agregare
# A={0,2}, B={5,8}. Calculați Single, Complete și Average.
# Construiți un tabel 2 × 2 al distanțelor absolute. Single = minim, Complete = maxim, Average = media tuturor celor patru celule.
a = np.array([0, 2])
b = np.array([5, 8])
dist_mat = np.abs(a[:, None] - b[None, :])

d_single = np.min(dist_mat)
d_complete = np.max(dist_mat)
d_average = np.mean(dist_mat)

print("Problema 2:")
print("Matricea distanțelor absolute dintre elemente:\n", dist_mat)
print(f"Single Linkage (distanța minimă): {d_single:.4f}")
print(f"Complete Linkage (distanța maximă): {d_complete:.4f}")
print(f"Average Linkage (media distanțelor): {d_average:.4f}\n")


# Problema 3 – Construirea unei ierarhii
# Obiectele 0,1,4,10,12. Construiți ierarhia Single și partiția după două joncțiuni.
# Începeți cu cinci mulțimi singleton. Alegeți perechea cea mai apropiată și actualizați distanțele. Repetați. Verificați cu linkage și cut_tree; după două joncțiuni rămân trei grupuri.
x = np.array([0, 1, 4, 10, 12]).reshape(-1, 1)
L_single = linkage(x, method="single")
# După 2 joncțiuni dintr-un total de 4 joncțiuni, rămân 5 - 2 = 3 clusteri
partitie_3_grupuri = cut_tree(L_single, n_clusters=3).ravel() + 1

print("Problema 3:")
print("Matricea de linkage (Single):\n", L_single)
print(f"Număr total joncțiuni: {len(L_single)}")
print(f"Partiția după două joncțiuni (3 grupuri): {partitie_3_grupuri}")
print("Explicație: Grupurile formate sunt {0, 1}, {4} și {10, 12}.\n")


# Problema 4 – Centrul unui grup
# Calculați centrul grupului {(2,100),(4,300),(6,500)}.
# Media se calculează separat pentru prima și a doua coordonată. Folosiți mean(axis=0) și interpretați rezultatul.
g = np.array([[2, 100],
              [4, 300],
              [6, 500]])
centru = np.mean(g, axis=0)

print("Problema 4:")
print(f"Centrul de greutate al grupului: {centru}")
print(f"Interpretare: Media pe prima axă (comenzi) este {centru[0]:.1f}, iar media pe a doua axă (cheltuieli) este {centru[1]:.1f} lei.")
