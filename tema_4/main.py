import pandas as pd
import numpy as np
import os
from dotenv import load_dotenv


from functii import nan_replace_df, acp, tabelare_varianta
from grafice import plot_varianta


load_dotenv()
DATA_FOLDER = os.environ.get("DATA_FOLDER", "data_in")
OUTPUT_FOLDER = os.environ.get("OUTPUT_FOLDER", "data_out")
GRAPHICS_FOLDER = os.environ.get("GRAPHICS_FOLDER", "graphics")

# Creare structură foldere
os.makedirs(DATA_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(GRAPHICS_FOLDER, exist_ok=True)

cale_csv = f"{DATA_FOLDER}/Y_DNA_Tari.csv"


#  CITIREA ȘI VERIFICAREA DATELOR

print("\n--- 2. CITIREA ȘI VERIFICAREA DATELOR ---")
# index_col=0 setează prima coloană (codul țării) ca index pentru a fi ignorată în calcul
set_date = pd.read_csv(cale_csv, index_col=0)
print("Primele 5 înregistrări:\n", set_date.head())
print("\nDimensiune tabel:", set_date.shape)
print("\nDenumiri coloane:\n", set_date.columns.tolist())
print("\nNumăr valori lipsă pe coloană:\n", set_date.isna().sum())


#  PREGĂTIREA DATELOR PENTRU PCA

print("\n--- 3. PREGĂTIREA DATELOR PENTRU PCA ---")
set_date = nan_replace_df(set_date)
# Extragem exclusiv variabilele numerice
coloane_numerice = set_date.select_dtypes(include=[np.number]).columns
x = set_date[coloane_numerice].values
print(f"Dimensiune matrice x (x.shape): {x.shape}")
print("Explicație: Matricea are 39 de rânduri (țările) și 12 coloane (frecvențele haplogrupurilor).")


#  CENTRAREA ȘI STANDARDIZAREA

print("\n--- 4. CENTRAREA ȘI STANDARDIZAREA ---")
medii = np.mean(x, axis=0)
abateri = np.std(x, axis=0)
x_std = (x - medii) / abateri
print("Calcul realizat. Explicație standardizare:")
print("Aduce toate variabilele la aceeași scară (medie 0, abatere 1), astfel încât variabilele cu variații mari să nu domine direcția componentelor.")


#  MATRICEA DE CORELAȚIE

print("\n--- 5. MATRICEA DE CORELAȚIE ---")
# rowvar=False indică algoritmului că rândurile sunt observații (țări), iar coloanele sunt variabilele (haplogrupurile)
R = np.corrcoef(x_std, rowvar=False)
print(np.round(R, 3))
print("\nExplicație:")
print("Măsoară asocierile liniare: +1 = corelație pozitivă perfectă, 0 = lipsă de corelație liniară, -1 = corelație negativă perfectă.")


#  APLICAREA PCA

print("\n--- 6. APLICAREA PCA ---")
# Funcția profesoarei face standardizarea intern dacă scal=True
alpha, a = acp(x, scal=True)
print("Valorile proprii ordonate descrescător:\n", np.round(alpha, 3))
print("Explicație: Ele exprimă cantitatea de informație (varianță) extrasă de fiecare componentă.")
print(f"Componenta cu cea mai mare valoare proprie este C1: {np.round(alpha[0], 3)}")


#  TABELUL VARIANȚEI

print("\n--- 7. TABELUL VARIANȚEI ---")
tabel_varianta = tabelare_varianta(alpha)
print(tabel_varianta.round(3))
print("\nExplicație coloane:")
print("- Varianta: câtă varianță din total captează componenta respectivă.")
print("- Varianta cumulata: suma valorilor proprii până la acel punct.")
print("- Procent varianta: ponderea informației explicate de componentă.")
print("- Procent cumulat: suma procentelor; arată cât din informația totală a fost recuperată.")


#  EXPORTUL REZULTATELOR

print("\n--- 8. EXPORTUL REZULTATELOR ---")
cale_salvare = f"{OUTPUT_FOLDER}/Varianta.csv"
tabel_varianta.round(3).to_csv(cale_salvare)
print(f"Fișierul exportat cu succes în: {cale_salvare}")


#  SCREE PLOT

print("\n--- 9. SCREE PLOT ---")
cale_grafic = f"{GRAPHICS_FOLDER}/Scree_Plot_Y_DNA.png"
print(f"Graficul este generat și salvat în: {cale_grafic}")
plot_varianta(alpha, cale_grafic, scal=True, procent_minimal=80)


#  SELECTAREA COMPONENTELOR ȘI CONCLUZII (Pentru output consolă)

print("\n--- 10. CONCLUZII ȘI CRITERII DE SELECȚIE ---")
k_kaiser = sum(alpha > 1)
procente_cumulate = np.cumsum(alpha * 100 / np.sum(alpha))
k_prag = np.where(procente_cumulate >= 80)[0][0] + 1
print(f"-> Criteriul Kaiser (>1) recomandă: {k_kaiser} componente.")
print(f"-> Criteriul acoperirii de 80% recomandă: {k_prag} componente.")
print("Explicație diferențe: Criteriul Kaiser este adesea mai strict, eliminând componentele cu variație subunitară, ")
print("în timp ce criteriul procentajului forțează adăugarea de factori noi până se atinge volumul țintă de informație salvată.")


