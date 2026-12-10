"""Seminarul 5 – PCA: completati sectiunile TODO, fara a modifica functiile oferite."""
from pathlib import Path
import numpy as np
import pandas as pd
from dotenv import dotenv_values
from functii import pregatire_date, acp, tabel_varianta
from grafice import grafic_scoruri

PROIECT = Path(__file__).resolve().parent
config = dotenv_values(PROIECT / ".env")
DATA_IN = PROIECT / config["DATA_IN"]
DATA_OUT = PROIECT / config["DATA_OUT"]
GRAPHICS = PROIECT / config["GRAPHICS"]
DATA_OUT.mkdir(parents=True, exist_ok=True)
GRAPHICS.mkdir(parents=True, exist_ok=True)

# PARTE OFERITA: citire, pregatire, selectie si PCA
# Observatie: ID este identificator numeric, NU variabila de analiza.
tabel = pd.read_csv(DATA_IN / config["DATA_FILE"], encoding="utf-8-sig")
tabel = pregatire_date(tabel)
variabile = [c for c in tabel.select_dtypes(include="number").columns if c != "ID"]
x = tabel[variabile].to_numpy(dtype=float)
z, alpha, a = acp(x)
varianta = tabel_varianta(alpha)
print("Date:", x.shape, "| variabile:", variabile)
print(varianta.round(2))

# CERINTA 1: scorurile PCA
# Indiciu: folositi z, a si operatorul de inmultire matriciala @.
# TODO: creati variabila scoruri si afisati dimensiunea sa.
scoruri = z @ a
print("\nCERINTA 1 - Dimensiune scoruri:", scoruri.shape)

# CERINTA 2: PC1 si PC2
# Indiciu: selectati toate randurile si primele doua coloane cu [:, :2].
# TODO: extrageti primele doua componente.
scoruri_pc1_pc2 = scoruri[:, :2]
print("\nCERINTA 2 - Primele 5 observatii PC1 si PC2:\n", np.round(scoruri_pc1_pc2[:5], 4))

# CERINTA 3: tabelul scorurilor
# Indiciu: pd.DataFrame(), .copy(), .to_csv().
# TODO: pastrati ID si Companie; adaugati PC1 si PC2; salvati in data_out.
tabel_scoruri = tabel[["ID", "Companie"]].copy()
tabel_scoruri["PC1"] = scoruri_pc1_pc2[:, 0]
tabel_scoruri["PC2"] = scoruri_pc1_pc2[:, 1]
tabel_scoruri.to_csv(DATA_OUT / "Scoruri_PCA.csv", index=False)
print("\nCERINTA 3 - Tabelul scorurilor (primele 5 companii):\n", tabel_scoruri.head())

# CERINTA 4: corelatiile factoriale
# Indiciu: np.sqrt(), vectorii a si valorile proprii alpha.
# TODO: calculati matricea corelatiilor factoriale (PCA standardizata).
corelatii = a * np.sqrt(alpha)

# CERINTA 5: tabelul corelatiilor
# Indiciu: pd.DataFrame(..., index=variabile, columns=["PC1", "PC2"]).
# TODO: creati tabelul si salvati-l in CSV.
tabel_corelatii = pd.DataFrame(corelatii[:, :2], index=variabile, columns=["PC1", "PC2"])
tabel_corelatii.to_csv(DATA_OUT / "Corelatii_Factoriale.csv")
print("\nCERINTA 5 - Tabelul corelatiilor factoriale (PC1, PC2):\n", tabel_corelatii.round(3))

# CERINTA 6: variabilele importante
# Indiciu: .abs().nlargest(3).
# TODO: top 3 corelatii in modul pentru fiecare componenta.
top3_pc1_idx = tabel_corelatii["PC1"].abs().nlargest(3).index
top3_pc2_idx = tabel_corelatii["PC2"].abs().nlargest(3).index
print("\nCERINTA 6 - Top 3 corelatii pentru PC1 (in modul):\n", tabel_corelatii.loc[top3_pc1_idx, "PC1"])
print("\nTop 3 corelatii pentru PC2 (in modul):\n", tabel_corelatii.loc[top3_pc2_idx, "PC2"])

# CERINTA 7: observatii extreme
# Indiciu: .nlargest(3, "PC1") si .nsmallest(3, "PC1").
# TODO: identificati companiile extreme pe PC1.
top3_companii_pc1 = tabel_scoruri.nlargest(3, "PC1")[["Companie", "PC1"]]
bottom3_companii_pc1 = tabel_scoruri.nsmallest(3, "PC1")[["Companie", "PC1"]]
print("\nCERINTA 7 - Companii cu scoruri maxime pe PC1:\n", top3_companii_pc1)
print("\nCompanii cu scoruri minime pe PC1:\n", bottom3_companii_pc1)

# CERINTA 8: graficul scorurilor
# Indiciu: apelati grafic_scoruri() din grafice.py.
# TODO: salvati graficul in graphics/Scoruri_Companii_PC1_PC2.png.
afiseaza = config.get("AFISEAZA_GRAFIC", "false").lower() == "true"
cale_grafic = GRAPHICS / "Scoruri_Companii_PC1_PC2.png"
grafic_scoruri(tabel_scoruri, cale_grafic, afiseaza=afiseaza)
print(f"\nCERINTA 8 - Graficul scorurilor a fost salvat in: {cale_grafic}")

# CERINTA 9: procentul explicat de PC1 si PC2
# Indiciu: tabelul varianta are coloana "Procent_varianta".
# TODO: calculati si afisati suma procentelor primelor doua componente.
procent_pc1_pc2 = varianta["Procent_varianta"].iloc[:2].sum()
print(f"\nCERINTA 9 - Procentul total de varianta explicata de PC1 si PC2: {procent_pc1_pc2:.2f}%")

# CERINTA 10: interpretarea rezultatelor
# Indiciu: Ce variabile definesc PC1/PC2? Ce companii sunt extreme? Ce procent din variatie reprezinta planul PC1-PC2?
interpretare = f"""
CERINTA 10 - Interpretarea rezultatelor:
1. Varianta explicata:
   - Primele doua componente principale cumuleaza {procent_pc1_pc2:.2f}% din varianta totala (PC1: {varianta.loc['PC1', 'Procent_varianta']:.2f}%, PC2: {varianta.loc['PC2', 'Procent_varianta']:.2f}%), oferind o sinteza excelenta a celor 8 indicatori energetici.
2. Semnificatia componentelor:
   - PC1 este puternic corelata negativ cu marimea si consumul energetic al companiilor ({', '.join(top3_pc1_idx)}), reprezentand axa consumului si a dimensiunii organizationale.
   - PC2 este dominata de {', '.join(top3_pc2_idx)}, reflectand eficienta energetica si structura productiei/mixului de energie regenerabila.
3. Observatii extreme pe PC1:
   - Scoruri maxime: {', '.join(top3_companii_pc1['Companie'])} (companii cu valori reduse ale consumului si costurilor).
   - Scoruri minime: {', '.join(bottom3_companii_pc1['Companie'])} (mari consumatori energetici cu emisii si costuri ridicate).
"""
print(interpretare)
with open(PROIECT / "Interpretare.txt", "w", encoding="utf-8") as f:
    f.write(interpretare.strip() + "\n")
