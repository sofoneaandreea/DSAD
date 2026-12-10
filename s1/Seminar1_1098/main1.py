# ============================================================
# ANALIZA DATELOR - PAS CU PAS
# De la tabel CSV la distante si centri
# ============================================================


# ============================================================
# 0. IMPORTAM BIBLIOTECILE
# ============================================================

import numpy as np
import pandas as pd

# Functii pentru calcularea distantelor
from scipy.spatial import distance

# Functii create de noi in fisierul functii.py
from functii import (
    nan_replace,
    salvare_matrice,
    calcul_inertii_centrii
)


input("\nSTART - Apasa ENTER pentru a incepe...")


# ============================================================
# PASUL 1 - CITIM DATELE DIN CSV
# ============================================================

# CSV-ul este fisierul nostru cu date.
# Il transformam intr-un tabel Pandas (DataFrame).

tabel_date = pd.read_csv(
    "data_in/Teritorial_2022.csv",
    index_col=0
)


print("\n==============================")
print("PASUL 1 - TABELUL INITIAL")
print("==============================")

# Afisam primele 5 randuri
# Nu afisam tot tabelul deoarece poate fi foarte mare.
print(tabel_date.head())


print("\nDimensiunea tabelului:")
print(tabel_date.shape)


print("""
Ce am obtinut?

tabel_date = tabel Pandas

Acum avem datele organizate pe:
- randuri = observatii
- coloane = variabile
""")


input("\nENTER -> alegem variabilele numerice...")



# ============================================================
# PASUL 2 - ALEGEM COLOANELE NUMERICE
# ============================================================


# Vedem toate coloanele existente
print("\n==============================")
print("TOATE COLOANELE")
print("==============================")

print(tabel_date.columns)


# Alegem coloanele de la pozitia 3 pana la final.
#
# Acestea sunt variabilele folosite in calcule.

variabile_numerice = list(
    tabel_date.columns[3:]
)


print("\n==============================")
print("PASUL 2 - VARIABILE NUMERICE")
print("==============================")

print(variabile_numerice)


print("""
Ce am facut?

Am eliminat coloanele descriptive
si pastram doar variabilele numerice.

De ce?

Pentru ca distantele se calculeaza
doar intre valori numerice.
""")


input("\nENTER -> transformam datele in matrice...")



# ============================================================
# PASUL 3 - TRANSFORMAM TABELUL IN MATRICE NUMPY
# ============================================================


# Selectam doar coloanele numerice
# si le transformam intr-o matrice NumPy.

x = tabel_date[
    variabile_numerice
].values


print("\n==============================")
print("PASUL 3 - MATRICEA X")
print("==============================")


print("Tipul lui x:")
print(type(x))


print("\nDimensiunea lui x:")
print(x.shape)


print("\nPrimele 5 randuri:")
print(x[:5])


print("""
Ce am obtinut?

tabel_date = DataFrame Pandas

x = matrice NumPy

De ce?

Pentru ca operatiile matematice
(distante, medii, centri)
se fac mai usor pe matrice.
""")


input("\nENTER -> verificam valorile lipsa...")



# ============================================================
# PASUL 4 - VERIFICAM VALORI LIPSA
# ============================================================


print("\n==============================")
print("PASUL 4 - VALORI LIPSA")
print("==============================")


# Verificam daca exista NaN

exista_nan = np.isnan(x).any()

print("Exista valori lipsa?")
print(exista_nan)


print("""
De ce verificam?

Daca avem valori lipsa:

100   20
150   NaN
200   30

calculele de distante pot fi afectate.
""")


input("\nENTER -> inlocuim valorile lipsa...")



# Inlocuim valorile lipsa
# folosind functia noastra.

nan_replace(x)


print("\nDupa inlocuire:")
print(
    np.isnan(x).any()
)


print("""
Acum matricea x este pregatita
pentru calcule matematice.
""")


input("\nENTER -> calculam distantele Euclidiene...")



# ============================================================
# PASUL 5 - DISTANTA EUCLIDIANA
# ============================================================


# Comparam fiecare observatie cu toate celelalte.

d_euclid = distance.cdist(
    x,
    x,
    metric="euclidean"
)


print("\n==============================")
print("PASUL 5 - DISTANTE EUCLIDIENE")
print("==============================")


print("Dimensiunea matricei:")
print(d_euclid.shape)


print("\nPrimele valori:")
print(d_euclid[:5, :5])


print("""
Ce inseamna?

Fiecare rand este comparat
cu fiecare alt rand.

Rezultatul este o matrice de distante.

0 = distanta fata de propria observatie.
""")


input("\nENTER -> calculam Mahalanobis...")



# ============================================================
# PASUL 6 - DISTANTA MAHALANOBIS
# ============================================================


d_mahalanobis = distance.cdist(
    x,
    x,
    metric="mahalanobis"
)


print("\n==============================")
print("PASUL 6 - DISTANTE MAHALANOBIS")
print("==============================")


print(d_mahalanobis[:5, :5])


print("""
De ce calculam si aceasta distanta?

Pentru ca este o alta metoda
de a masura diferenta dintre observatii.

Euclidean:
- distanta geometrica directa

Mahalanobis:
- tine cont si de structura datelor
""")


input("\nENTER -> calculam grupe si centri...")



# ============================================================
# PASUL 7 - CENTRII SI INERTII
# ============================================================


inertii, centrii, d_centrii, grupe = calcul_inertii_centrii(
    x,
    tabel_date["Regiunea"].values
)


print("\n==============================")
print("PASUL 7 - GRUPE")
print("==============================")


print(grupe)


print("\nCentrii grupelor:")
print(centrii)


print("""
Ce inseamna centrul?

Este valoarea medie a unei grupe.

El reprezinta punctul central
al acelei grupe de observatii.
""")


input("\nENTER -> afisam inertii...")



# ============================================================
# PASUL 8 - INERTII
# ============================================================


print("\n==============================")
print("PASUL 8 - INERTII")
print("==============================")


for grupa in inertii:
    print(
        grupa,
        "=",
        inertii[grupa]
    )


print("""
Inertia spune cat de imprastiate
sunt valorile unei grupe fata de centru.
""")


input("\nENTER -> distante intre centri...")



# ============================================================
# PASUL 9 - DISTANTE INTRE CENTRII GRUPELOR
# ============================================================


print("\n==============================")
print("PASUL 9 - DISTANTE DINTRE CENTRI")
print("==============================")


print(d_centrii)


print("""
Acum nu mai comparam observatii individuale.

Comparam grupele intre ele
prin centrele lor.
""")


print("\n==============================")
print("FINAL - ANALIZA TERMINATA")
print("==============================")