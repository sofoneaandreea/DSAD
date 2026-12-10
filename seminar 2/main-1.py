# ============================================================
# SEMINAR 2 - ANALIZA DATELOR CU PYTHON
# ============================================================


# 1. IMPORTAM BIBLIOTECILE

import os
import pandas as pd
import numpy as np
from dotenv import load_dotenv

# 2. INCARCAM VARIABILELE DIN FISIERUL .env
load_dotenv()

# 3. CITIM CONFIGURAREA PROIECTULUI

data_folder = os.getenv("DATA_FOLDER", "data_in")
output_folder = os.getenv("OUTPUT_FOLDER", "data_out")
os.makedirs(output_folder, exist_ok=True)










# 4. VERIFICAM CONFIGURAREA

print("Folder date de intrare:", data_folder)
print("Folder rezultate:", output_folder)

# 5. VEDEM CE FISIERE AVEM IN FOLDERUL DE DATE

print("\nFisiere disponibile:")

print(os.listdir(data_folder))




# ============================================================
# 6. CITIM FISIERUL studenti.csv
# ============================================================

# Unim folderul de date cu numele fisierului: data_in + studenti.csv
cale_fisier = os.path.join(data_folder, "studenti.csv")
studenti = pd.read_csv(cale_fisier)

print("\nTabelul studenti:")
print(studenti)

# ============================================================
# 7. CITIM DATELE DIN FISIERUL CSV
# ============================================================

# Citim fisierul CSV si il transformam intr-un DataFrame (tabel Pandas)
studenti = pd.read_csv(cale_fisier)

# Afisam tabelul
print("\nTabelul studenti:")
print(studenti)



# ============================================================
# 8. EXPLORAM TABELUL
# ============================================================

# Afisam primele 5 randuri
print("\nPrimele 5 randuri:")
print(studenti.head())

# Afisam dimensiunea tabelului: (numar randuri, numar coloane)
print("\nDimensiunea tabelului:")
print(studenti.shape)

# Afisam numele coloanelor
print("\nColoanele tabelului:")
print(studenti.columns)

# Afisam tipul de date pentru fiecare coloana
print("\nTipurile de date:")
print(studenti.dtypes)

# ============================================================
# 9. CALCULAM O COLOANA NOUA
# ============================================================

# Calculam media notelor pentru fiecare student
studenti["Medie"] = (
    studenti["Python"] +
    studenti["Statistica"] +
    studenti["Nota_Finala"]
) / 3

# Afisam numele studentului si media calculata
print("\nMedia studentilor:")
print(studenti[["Student", "Medie"]])



# ============================================================
# 10. SALVAM REZULTATUL IN DATA_OUT
# ============================================================

# Construim calea pentru fisierul rezultat
cale_rezultat = os.path.join(output_folder, "studenti_rezultate.csv")

# Salvam DataFrame-ul intr-un fisier CSV
studenti.to_csv(cale_rezultat, index=False)

print("\nFisier salvat in:", cale_rezultat)


# ============================================================
# 11. FILTRAM DATELE
# ============================================================

# Selectam doar studentii care au media mai mare decat 8
studenti_buni = studenti[studenti["Medie"] > 8]

print("\nStudentii cu media mai mare decat 8:")
print(studenti_buni)

# ============================================================
# 12. SORTAM DATELE
# ============================================================

# sort_values() este o metoda Pandas pentru sortarea datelor
# by="Medie" -> sortam dupa coloana Medie
# ascending=False -> sortare descrescatoare (de la mare la mic)

studenti_sortati = studenti.sort_values(
    by="Medie",
    ascending=False
)

# Afisam doar numele studentului si media
print("\nStudentii sortati descrescator dupa medie:")
print(studenti_sortati[["Student", "Medie"]])

# Construim calea catre fisierul rezultat
cale_sortare = os.path.join(output_folder, "studenti_sortati.csv")

# Salvam tabelul sortat intr-un fisier CSV
# index=False -> nu salvam indexul Pandas (0, 1, 2, ...)
studenti_sortati.to_csv(cale_sortare, index=False)

print("\nFisier salvat:", cale_sortare)

# ============================================================
# 13. GRUPAM DATELE
# ============================================================

# groupby() grupeaza randurile dupa valorile unei coloane
# In acest exemplu grupam studentii dupa Grupa
# si calculam media notelor pentru fiecare grupa

medii_grupe = studenti.groupby("Grupa")["Medie"].mean()

print("\nMedia pe fiecare grupa:")
print(medii_grupe)


# ============================================================
# 14. COMBINAM DOUA TABELE - MERGE
# ============================================================

# Citim al doilea fisier CSV
cale_info = os.path.join(data_folder, "studenti_info.csv")
studenti_info = pd.read_csv(cale_info)

print("\nInformatii suplimentare despre studenti:")
print(studenti_info)
# Combinam cele doua tabele folosind coloana comuna "Student"
studenti_complet = studenti.merge(
    studenti_info,
    on="Student"
)
print("\nTabelul rezultat dupa merge:")
print(studenti_complet)

# ============================================================
# 15. GRUPAM DATELE DUPA O INFORMATIE DIN AL DOILEA TABEL
# ============================================================
# Calculam media studentilor pentru fiecare oras
medie_orase = studenti_complet.groupby("Oras")["Medie"].mean()

print("\nMedia studentilor pe orase:")
print(medie_orase)