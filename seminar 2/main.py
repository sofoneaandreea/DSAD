# ============================================================
# SEMINAR 2 - ANALIZA DATELOR CU PYTHON
# ============================================================

import os
import pandas as pd
import numpy as np
from dotenv import load_dotenv

# Incarcam variabilele din fisierul .env
load_dotenv()

data_folder = os.getenv("DATA_FOLDER", "data_in")
output_folder = os.getenv("OUTPUT_FOLDER", "data_out")
os.makedirs(output_folder, exist_ok=True)

print("Folder date de intrare:", data_folder)
print("Folder rezultate:", output_folder)

# 1. Citim fisierul studenti.csv
cale_studenti = os.path.join(data_folder, "studenti.csv")
studenti = pd.read_csv(cale_studenti)
print("\nTabelul studenti:\n", studenti.head())

# 2. Calculam media notelor
studenti["Medie"] = (
    studenti["Python"] +
    studenti["Statistica"] +
    studenti["Nota_Finala"]
) / 3

print("\nMedia studentilor:\n", studenti[["Student", "Medie"]])

# 3. Salvam rezultatul in data_out
cale_rezultat = os.path.join(output_folder, "studenti_rezultate.csv")
studenti.to_csv(cale_rezultat, index=False)

# 4. Filtram datele (studenti cu media > 8)
studenti_buni = studenti[studenti["Medie"] > 8]
print("\nStudentii cu media mai mare decat 8:\n", studenti_buni)

# 5. Sortam datele descrescator dupa Medie
studenti_sortati = studenti.sort_values(by="Medie", ascending=False)
cale_sortare = os.path.join(output_folder, "studenti_sortati.csv")
studenti_sortati.to_csv(cale_sortare, index=False)

# 6. Grupare dupa Grupa
medii_grupe = studenti.groupby("Grupa")["Medie"].mean()
print("\nMedia pe fiecare grupa:\n", medii_grupe)

# 7. Merge cu studenti_info.csv
cale_info = os.path.join(data_folder, "studenti_info.csv")
if os.path.exists(cale_info):
    studenti_info = pd.read_csv(cale_info)
    studenti_complet = studenti.merge(studenti_info, on="Student")
    medie_orase = studenti_complet.groupby("Oras")["Medie"].mean()
    print("\nMedia studentilor pe orase:\n", medie_orase)
    cale_complet = os.path.join(output_folder, "studenti_complet.csv")
    studenti_complet.to_csv(cale_complet, index=False)

# 8. Procesare prezenta.csv daca exista
cale_prezenta = os.path.join(data_folder, "prezenta.csv")
if os.path.exists(cale_prezenta):
    prezenta = pd.read_csv(cale_prezenta)
    cols_sapt = [c for c in prezenta.columns if c.startswith("Saptamana")]
    prezenta["Total_Prezente"] = prezenta[cols_sapt].sum(axis=1)
    cale_prezenta_out = os.path.join(output_folder, "prezenta_calculata.csv")
    prezenta.to_csv(cale_prezenta_out, index=False)
    print("\nPrezenta calculata:\n", prezenta)

print("\nSeminar 2 rulat cu succes!")
