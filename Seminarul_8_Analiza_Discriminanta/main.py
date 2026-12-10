"""Seminarul 8 – Analiza discriminantă | Fișa studenților
Completați TODO-urile. Nu sunt incluse rezolvările.
Curs 8: SST = SSW + SSB; T = W + B; varianță generalizată; teste.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from dotenv import dotenv_values
from functii import verifica_date, salveaza_csv
from grafice import scatter_grupuri

PROIECT = Path(__file__).resolve().parent
config = dotenv_values(PROIECT / ".env")
DATA_IN = PROIECT / config["DATA_IN"]
DATA_OUT = PROIECT / config["DATA_OUT"]
GRAPHICS = PROIECT / config["GRAPHICS"]
DATA_OUT.mkdir(parents=True, exist_ok=True)
GRAPHICS.mkdir(parents=True, exist_ok=True)

date = pd.read_csv(DATA_IN / config["DATA_FILE"])
predictori = ["Indicator_1", "Indicator_2", "Indicator_3", "Indicator_4"]
tinta = "Grup"
X, y = verifica_date(date, predictori, tinta)
grupuri = np.unique(y)
n, m = X.shape
q = len(grupuri)
print("Date încărcate:", n, "observații,", m, "predictori,", q, "grupuri")
print(date.head())

# CERINȚA 1 – Identificați eșantionul de bază, predictorii și variabila țintă.
# Afișați frecvențele claselor (n_k).
# Indiciu: value_counts(), groupby().
frecvente = date[tinta].value_counts().sort_index()
print("\nCERINȚA 1 - Frecvențele claselor:\n", frecvente)

# CERINȚA 2 – Calculați media generală și centrele grupurilor (G).
# Formule: x_bar = (1/n) * sum_i x_i; g_k = (1/n_k) * sum_{i in k} x_i.
# Indicii: np.mean(..., axis=0), filtrare booleană y == grup.
x_bar = np.mean(X, axis=0)
G = np.array([np.mean(X[y == g], axis=0) for g in grupuri])
print("\nCERINȚA 2 - Media generală:\n", x_bar)
print("Centrele grupurilor (G):\n", G)

# CERINȚA 3 – Calculați matricea de împrăștiere totală SST.
# SST = sum_i (x_i - x_bar)(x_i - x_bar)^T.
# Indicii: matrice centrată, operatorul @, .T.
X_centrat = X - x_bar
SST = X_centrat.T @ X_centrat
print("\nCERINȚA 3 - SST:\n", SST)

# CERINȚA 4 – Calculați matricea intra-grup SSW.
# SSW = sum_k sum_{i in k} (x_i - g_k)(x_i - g_k)^T.
# Indicii: parcurgeți grupurile cu for; folosiți np.zeros((m,m)).
SSW = np.zeros((m, m))
for i, g in enumerate(grupuri):
    X_k = X[y == g] - G[i]
    SSW += X_k.T @ X_k
print("\nCERINȚA 4 - SSW:\n", SSW)

# CERINȚA 5 – Calculați matricea inter-grup SSB.
# SSB = sum_k n_k (g_k - x_bar)(g_k - x_bar)^T.
# Verificați SST ≈ SSW + SSB cu np.allclose().
SSB = np.zeros((m, m))
for i, g in enumerate(grupuri):
    n_k = np.sum(y == g)
    diff = (G[i] - x_bar).reshape(-1, 1)
    SSB += n_k * (diff @ diff.T)
print("\nCERINȚA 5 - SSB:\n", SSB)
print("Verificare SST ≈ SSW + SSB:", np.allclose(SST, SSW + SSB))

# CERINȚA 6 – Calculați matricile de covarianță T, W, B.
# Convenția din curs: T = SST/n; W = SSW/n; B = SSB/n.
# Verificați T ≈ W + B. Nu confundați cu MST/MSW/MSB.
T = SST / n
W = SSW / n
B = SSB / n
print("\nCERINȚA 6 - Verificare T ≈ W + B:", np.allclose(T, W + B))

# CERINȚA 7 – Calculați varianța totală și varianța generalizată.
# Varianța totală: trace(T), trace(W), trace(B).
# Varianța generalizată: det(T), det(W), det(B).
# Indicii: np.trace(), np.linalg.det(). Comentați eventuale valori ~0.
var_tot_T, var_tot_W, var_tot_B = np.trace(T), np.trace(W), np.trace(B)
var_gen_T, var_gen_W, var_gen_B = np.linalg.det(T), np.linalg.det(W), np.linalg.det(B)
print(f"\nCERINȚA 7 - Varianțe totale: trace(T)={var_tot_T:.4f}, trace(W)={var_tot_W:.4f}, trace(B)={var_tot_B:.4f}")
print(f"Varianțe generalizate: det(T)={var_gen_T:.6e}, det(W)={var_gen_W:.6e}, det(B)={var_gen_B:.6e}")

# CERINȚA 8 – Calculați matricile medii de împrăștiere.
# MST = SST/(n-1), MSW = SSW/(n-q), MSB = SSB/(q-1).
# Verificați că n > q și q > 1.
MST = SST / (n - 1)
MSW = SSW / (n - q)
MSB = SSB / (q - 1)
print(f"\nCERINȚA 8 - Calculat MST, MSW, MSB. Condiția n > q > 1: {n > q > 1}")

# CERINȚA 9 – Teste univariate pentru fiecare predictor.
# Formula din curs: F_j = MSB[j,j] / MSW[j,j].
# Grade de libertate: (q-1, n-q).
# Indiciu: scipy.stats.f.sf(F_j, q-1, n-q) pentru p-value.
# Construiți tabel: predictor, F, p_value, semnificativ_la_0_05.
F_stat = np.diag(MSB) / np.diag(MSW)
p_values = stats.f.sf(F_stat, q - 1, n - q)
semnificativ = p_values < 0.05
tabel_teste = pd.DataFrame({
    "Predictor": predictori,
    "F": F_stat,
    "p_value": p_values,
    "Semnificativ_0_05": semnificativ
}).set_index("Predictor")
print("\nCERINȚA 9 - Teste univariate F:\n", tabel_teste)

# CERINȚA 10 – Indicator global și interpretare.
# Calculați Lambda Wilks = det(SSW)/det(SST), dacă determinantul
# numitorului este nenul; alternativ folosiți slogdet pentru stabilitate.
# NOTĂ: nu aplicați direct o distribuție F obișnuită lui Lambda.
# Formula de aproximare F globală din Curs 8 se discută separat.
sign_ssw, logdet_ssw = np.linalg.slogdet(SSW)
sign_sst, logdet_sst = np.linalg.slogdet(SST)
lambda_wilks = np.exp(logdet_ssw - logdet_sst)
print(f"\nCERINȚA 10 - Lambda Wilks: {lambda_wilks:.6f}")

# CERINȚA 11 – Reprezentare grafică și export.
# Funcția scatter_grupuri() este oferită. Alegeți doi predictori.
# Salvați tabelele și matricele în data_out/ și graficul în graphics/.
# Indicii: pd.DataFrame(...), salveaza_csv(), scatter_grupuri().
salveaza_csv(pd.DataFrame(G, index=grupuri, columns=predictori), DATA_OUT / "Centre_Grupuri.csv")
salveaza_csv(pd.DataFrame(T, index=predictori, columns=predictori), DATA_OUT / "T.csv")
salveaza_csv(pd.DataFrame(W, index=predictori, columns=predictori), DATA_OUT / "W.csv")
salveaza_csv(pd.DataFrame(B, index=predictori, columns=predictori), DATA_OUT / "B.csv")
salveaza_csv(pd.DataFrame(MST, index=predictori, columns=predictori), DATA_OUT / "MST.csv")
salveaza_csv(pd.DataFrame(MSW, index=predictori, columns=predictori), DATA_OUT / "MSW.csv")
salveaza_csv(pd.DataFrame(MSB, index=predictori, columns=predictori), DATA_OUT / "MSB.csv")
salveaza_csv(tabel_teste, DATA_OUT / "Teste_Univariate.csv")

afiseaza_grafic = config.get("AFISEAZA_GRAFIC", "false").lower() == "true"
scatter_grupuri(date, predictori[0], predictori[1], tinta, GRAPHICS / "Scatter_Indicatori.png", afiseaza=afiseaza_grafic)
print("\nCERINȚA 11 - Toate fișierele și graficul au fost salvate cu succes!")

# CERINȚA 12 – Interpretare (6–10 propoziții).
# Ce grupuri au centre diferite? Ce predictori discriminează mai bine?
# Cum se compară împrăștierea intra- și inter-grup?
# Ce spune Lambda despre separarea grupurilor?
# Ce limitări are analiza pe un set demonstrativ?
# Completați Interpretare.txt (nu introduceți răspunsuri aici).
print("\nCERINȚA 12 - Interpretarea este salvată în Interpretare.txt.")

print("\\nProiect pregătit. Completați TODO-urile în ordinea cerințelor.")
