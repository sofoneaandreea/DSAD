import os
import pandas as pd
import numpy as np

# Creare directoare
DATA_IN = "data_in"
DATA_OUT = "data_out"
os.makedirs(DATA_OUT, exist_ok=True)

# 0. Citire date
print("--- 0. CITIRE DATE ---")
industria = pd.read_csv(f"{DATA_IN}/IndustriaAlimentara.csv")
populatie = pd.read_csv(f"{DATA_IN}/PopulatieLocalitati.csv")

print("Industria alimentara (primele 5):")
print(industria.head())
print("\nPopulatie localitati (primele 5):")
print(populatie.head())

activitati = [
    "Carne", "Peste", "LegumeFructe", "Uleiuri",
    "Lactate", "Morarit", "Panificatie"
]

# 1. CERINTA 1: Selectam localitatile cu cel putin un angajat
print("\n--- 1. CERINTA 1: Localitati cu cel putin un angajat ---")
total = industria[activitati].sum(axis=1)
cerinta1 = industria.loc[total > 0]
cerinta1.to_csv(f"{DATA_OUT}/Cerinta1.csv", index=False)
print(f"Salvat in {DATA_OUT}/Cerinta1.csv (numar randuri: {len(cerinta1)})")

# 2. CERINTA 2: Procentul fiecarei activitati in cadrul fiecarei localitati
print("\n--- 2. CERINTA 2: Procentul activitatilor pe localitate ---")
total = industria[activitati].sum(axis=1)
numitor = total.replace(0, float("nan"))
procente = industria[activitati].div(numitor, axis=0).mul(100)
cerinta2 = pd.concat([industria[["Siruta", "Localitate"]], procente], axis=1)
cerinta2.to_csv(f"{DATA_OUT}/Cerinta2.csv", index=False)
print(f"Salvat in {DATA_OUT}/Cerinta2.csv")

# 3. CERINTA 3: Judetele ordonate descrescator dupa ponderea angajatilor in populatie
print("\n--- 3. CERINTA 3: Clasament judete dupa ponderea angajatilor in populatie ---")
date = industria.merge(
    populatie[["Siruta", "Judet", "Populatie"]],
    on="Siruta",
    validate="one_to_one"
)
date["TotalAngajati"] = date[activitati].sum(axis=1)
judete = date.groupby("Judet")[["TotalAngajati", "Populatie"]].sum()
judete["PonderePct"] = judete["TotalAngajati"].div(judete["Populatie"]).mul(100)
cerinta3 = judete.sort_values("PonderePct", ascending=False)
cerinta3.to_csv(f"{DATA_OUT}/Cerinta3.csv")
print(f"Salvat in {DATA_OUT}/Cerinta3.csv")
print("Primele 5 judete:\n", cerinta3.head())

# 4. CERINTA 4: Activitatea dominanta pe fiecare judet
print("\n--- 4. CERINTA 4: Activitatea dominanta pe judet ---")
angajati_judet = date.groupby("Judet")[activitati].sum()
cerinta4 = angajati_judet.idxmax(axis=1).reset_index()
cerinta4.columns = ["Judet", "ActivitateDominanta"]
cerinta4.to_csv(f"{DATA_OUT}/Cerinta4.csv", index=False)
print(f"Salvat in {DATA_OUT}/Cerinta4.csv")
print("Primele 5 inregistrari:\n", cerinta4.head())

# 5. CERINTA 5: Media ponderata a angajatilor pe activitate, pe regiune
print("\n--- 5. CERINTA 5: Media ponderata pe regiuni ---")
judet_to_regiune = {
    'ab': 'Centru', 'ar': 'Vest', 'ag': 'Sud', 'bc': 'Nord-Est', 'bh': 'Nord-Vest',
    'bn': 'Nord-Vest', 'bt': 'Nord-Est', 'br': 'Sud-Est', 'bv': 'Centru', 'bz': 'Sud-Est',
    'cl': 'Sud-Est', 'cs': 'Vest', 'cj': 'Nord-Vest', 'ct': 'Sud-Est', 'cv': 'Centru',
    'db': 'Sud', 'dj': 'Sud-Vest', 'gl': 'Sud-Est', 'gr': 'Sud', 'gj': 'Sud-Vest',
    'hr': 'Centru', 'hd': 'Vest', 'il': 'Sud', 'is': 'Nord-Est', 'if': 'Bucuresti-Ilfov',
    'mm': 'Nord-Vest', 'mh': 'Sud-Vest', 'b': 'Bucuresti-Ilfov', 'ms': 'Centru',
    'nt': 'Nord-Est', 'ot': 'Sud-Vest', 'ph': 'Sud', 'sj': 'Nord-Vest', 'sm': 'Nord-Vest',
    'sb': 'Centru', 'sv': 'Nord-Est', 'tr': 'Sud', 'tm': 'Vest', 'tl': 'Sud-Est',
    'vl': 'Sud-Vest', 'vs': 'Nord-Est', 'vn': 'Sud-Est'
}
date["Regiune"] = date["Judet"].str.lower().map(judet_to_regiune)
ponderate = date[activitati].mul(date["Populatie"], axis=0)
ponderate["Regiune"] = date["Regiune"]
sume_ponderate = ponderate.groupby("Regiune")[activitati].sum()
pop_regiuni = date.groupby("Regiune")["Populatie"].sum()
cerinta5 = sume_ponderate.div(pop_regiuni, axis=0)
cerinta5.to_csv(f"{DATA_OUT}/Cerinta5.csv")
print(f"Salvat in {DATA_OUT}/Cerinta5.csv")
print("Media ponderata pe regiuni:\n", cerinta5)

# 6. CERINTA 6: Indicii de localizare pentru judete si activitati
print("\n--- 6. CERINTA 6: Indicii de localizare ---")
ang_judete = date.groupby("Judet")[activitati].sum()
ang_national = ang_judete.sum(axis=0)
cota_angajati = ang_judete.div(ang_national, axis=1)
pop_judete = date.groupby("Judet")["Populatie"].sum()
cota_pop = pop_judete.div(pop_judete.sum())
cerinta6 = cota_angajati.div(cota_pop, axis=0)
cerinta6.to_csv(f"{DATA_OUT}/Cerinta6.csv")
print(f"Salvat in {DATA_OUT}/Cerinta6.csv")
print("Primele 5 judete - Indici de localizare:\n", cerinta6.head())


