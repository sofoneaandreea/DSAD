"""Seminarul 7 – Varimax. Completați TODO-urile; rezolvările nu sunt incluse."""
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import dotenv_values

from functii import verifica_matrice, salveaza_tabel
from grafice import cerc_corelatii

PROIECT = Path(__file__).resolve().parent
config = dotenv_values(PROIECT / ".env")
DATA_IN = PROIECT / config["DATA_IN"]
DATA_OUT = PROIECT / config["DATA_OUT"]
GRAPHICS = PROIECT / config["GRAPHICS"]
DATA_OUT.mkdir(parents=True, exist_ok=True)
GRAPHICS.mkdir(parents=True, exist_ok=True)

# PARTE OFERITĂ: încărcarea matricei inițiale.
date = pd.read_csv(DATA_IN / config["DATA_FILE"], index_col=0)
variabile = date.index.tolist()
factori = ["F1", "F2"]
L_date = verifica_matrice(date[factori].to_numpy(dtype=float))
unghi_grade = float(config["UNGHI_EXEMPLU"])
afiseaza = config.get("AFISEAZA_GRAFIC", "false").lower() == "true"

print("Matricea de intrare:", L_date.shape)
print(date)

# CERINȚA 1 – Definiți matricea L din datele citite.
# Indiciu: matricea are 6 rânduri și 2 coloane; puteți folosi .copy().
L = L_date.copy()
print("\nCERINȚA 1 - Matricea L inițială:\n", L)

# CERINȚA 2 – Calculați pătratele încărcărilor factoriale.
# Formula: l_jk². Indiciu: operatorul ** 2.
L2 = L ** 2
print("\nCERINȚA 2 - Pătratele încărcărilor factoriale (L2, primele 2 rânduri):\n", L2[:2])

# CERINȚA 3 – Media pătratelor pe fiecare factor.
# Formula: media_k = (1/m) * suma_j(l_jk²).
# Indiciu: np.mean(..., axis=0) calculează media pe coloane.
medii = np.mean(L2, axis=0)
print("\nCERINȚA 3 - Media pătratelor pe fiecare factor:\n", medii)

# CERINȚA 4 – Calculați criteriul Varimax inițial.
# Formula: F = suma_k suma_j (l_jk² - media_k)².
# Indiciu: np.sum(...); creați o funcție criteriu_varimax(matrice)
# pe care o veți reutiliza la cerința 8.
def criteriu_varimax(matrice):
    m2 = matrice ** 2
    med = np.mean(m2, axis=0)
    return np.sum((m2 - med) ** 2)

F_initial = criteriu_varimax(L)
print(f"\nCERINȚA 4 - Criteriul Varimax inițial: {F_initial:.6f}")

# CERINȚA 5 – Matricea de rotație pentru unghiul din .env.
# Formula: R = [[cos(theta), -sin(theta)], [sin(theta), cos(theta)]].
# Indiciu: np.radians(), np.cos(), np.sin(), np.array().
theta = np.radians(unghi_grade)
R = np.array([
    [np.cos(theta), -np.sin(theta)],
    [np.sin(theta), np.cos(theta)]
])
print(f"\nCERINȚA 5 - Matricea de rotație pentru {unghi_grade} grade:\n", R)

# CERINȚA 6 – Aplicați rotația.
# Formula: L_rotit = L @ R. Indiciu: @ este înmulțire matricială.
L_rotit = L @ R
print("\nCERINȚA 6 - Matricea rotită:\n", np.round(L_rotit, 3))

# CERINȚA 7 – Verificați ortogonalitatea și conservarea varianței.
# Indicii: R.T @ R, np.eye(2), np.allclose(), np.sum(... ** 2).
ortogonal = np.allclose(R.T @ R, np.eye(2))
var_initiala = np.sum(L ** 2)
var_rotita = np.sum(L_rotit ** 2)
var_conservata = np.allclose(var_initiala, var_rotita)
print(f"\nCERINȚA 7 - R.T @ R este identitate: {ortogonal}")
print(f"Varianța totală inițială: {var_initiala:.6f}, rotită: {var_rotita:.6f}, conservată: {var_conservata}")

# CERINȚA 8 – Găsiți unghiul optim Varimax.
# Indiciu: np.linspace(-90, 90, 1801), for, np.argmax().
# Pentru fiecare unghi, construiți R, rotiți L și calculați criteriul.
unghiuri = np.linspace(-90, 90, 1801)
criterii = []
for u in unghiuri:
    th = np.radians(u)
    Ru = np.array([
        [np.cos(th), -np.sin(th)],
        [np.sin(th), np.cos(th)]
    ])
    Lu = L @ Ru
    criterii.append(criteriu_varimax(Lu))

idx_max = np.argmax(criterii)
unghi_optim = unghiuri[idx_max]
th_opt = np.radians(unghi_optim)
R_optim = np.array([
    [np.cos(th_opt), -np.sin(th_opt)],
    [np.sin(th_opt), np.cos(th_opt)]
])
L_varimax = L @ R_optim
F_varimax = criteriu_varimax(L_varimax)
print(f"\nCERINȚA 8 - Unghi optim Varimax: {unghi_optim:.5f} grade")
print(f"Criteriul Varimax optim: {F_varimax:.6f}")
print("Matricea L Varimax:\n", np.round(L_varimax, 3))

# CERINȚA 9 – Salvați rezultatele și realizați graficele.
# Indicii: salveaza_tabel() și cerc_corelatii() sunt deja oferite.
# Fișiere: L_initial.csv, L_varimax.csv, R_rotatie.csv.
# Grafice: Corelatii_initiale.png, Corelatii_varimax.png.
salveaza_tabel(L, variabile, factori, DATA_OUT / "L_initial.csv")
salveaza_tabel(L_varimax, variabile, factori, DATA_OUT / "L_varimax.csv")
salveaza_tabel(R_optim, factori, factori, DATA_OUT / "R_rotatie.csv")

cerc_corelatii(L, variabile, GRAPHICS / "Corelatii_initiale.png", "Cercul Corelatiilor - Inainte de Rotatie", afiseaza=False)
cerc_corelatii(L_varimax, variabile, GRAPHICS / "Corelatii_varimax.png", "Cercul Corelatiilor - Dupa Rotatia Varimax", afiseaza=False)
print("\nCERINȚA 9 - Tabelele și graficele au fost salvate cu succes!")

# CERINȚA 10 – Interpretați rezultatele în 5–8 propoziții.
# Indicii: comparați F înainte/după, factorul dominant pentru fiecare
# variabilă și varianța totală. Scrieți în Interpretare.txt.

