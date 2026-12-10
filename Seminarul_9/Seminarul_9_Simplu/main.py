import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix, accuracy_score

# Datele de intrare și directoarele de rezultate
P = Path(__file__).resolve().parent
OUT = P / "data_out"
OUT.mkdir(exist_ok=True)
date = pd.read_csv(P / "data_in/observatii_grupuri.csv")
cols = [c for c in date.columns if c.startswith("Indicator_")]
X = date[cols].to_numpy(dtype=float)
y = date["Grup"].to_numpy()
print(date.head())

# CERINȚA 1 – Separarea datelor
# Folosiți train_test_split cu test_size=0.25, stratify=y, random_state=42.
# n, m = Xtr.shape; clase = np.unique(ytr); q = len(clase).
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
n, m = Xtr.shape
clase = np.unique(ytr)
q = len(clase)
print(f"\nCERINȚA 1: Train shape {Xtr.shape}, Test shape {Xte.shape}, {q} clase: {clase}")

# CERINȚA 2 – Centrele și matricile T, B, W
# Calculați media generală cu mean(axis=0). Pentru fiecare clasă selectați Xtr[ytr == k].
# T = Xc.T @ Xc / n; B = suma n_k * outer(g-media,g-media) / n.
# W = suma abaterilor intragrup înmulțite matricial, împărțită la n.
# Verificați cu np.allclose(T, B+W).
media = np.mean(Xtr, axis=0)
Xc = Xtr - media
T = (Xc.T @ Xc) / n

G = np.array([np.mean(Xtr[ytr == k], axis=0) for k in clase])
B = np.zeros((m, m))
W = np.zeros((m, m))
for i, k in enumerate(clase):
    X_k = Xtr[ytr == k]
    n_k = len(X_k)
    diff = (G[i] - media).reshape(-1, 1)
    B += n_k * (diff @ diff.T) / n
    diff_w = X_k - G[i]
    W += (diff_w.T @ diff_w) / n

print("CERINȚA 2: Verificare T ≈ B + W:", np.allclose(T, B + W))
pd.DataFrame(T, index=cols, columns=cols).to_csv(OUT / "T.csv")
pd.DataFrame(B, index=cols, columns=cols).to_csv(OUT / "B.csv")
pd.DataFrame(W, index=cols, columns=cols).to_csv(OUT / "W.csv")

# CERINȚA 3 – Operatorul Fisher
# T⁻¹B se calculează cu np.linalg.solve(T, B), fără inversare explicită.
TB = np.linalg.solve(T, B)
print("CERINȚA 3: Operatorul Fisher T^-1 B calculat, shape:", TB.shape)

# CERINȚA 4 – Valori și vectori proprii
# Folosiți eigh(B,T) pentru B u = alpha T u. Sortați descrescător cu argsort.
# Păstrați cel mult min(m,q-1) valori pozitive (toleranță 1e-10).
valori, vectori = eigh(B, T)
ordine = np.argsort(valori)[::-1]
valori = valori[ordine]
vectori = vectori[:, ordine]

p = min(m, q - 1)
pozitive = valori > 1e-10
alpha = valori[pozitive][:p]
U = vectori[:, pozitive][:, :p]
print(f"CERINȚA 4: Valori proprii alpha ({len(alpha)}): {np.round(alpha, 4)}")

# CERINȚA 5 – Proiecțiile Fisher
# Z = (Xtr-media) @ U; proiectați și centrele G cu aceeași medie.
Z = (Xtr - media) @ U
ZG = (G - media) @ U
proiectii_df = pd.DataFrame(Z, columns=[f"LD{i+1}" for i in range(p)])
proiectii_df["Grup"] = ytr
proiectii_df.to_csv(OUT / "proiectii.csv", index=False)
print("CERINȚA 5: Proiecțiile Fisher calculate și salvate.")

# CERINȚA 6 – Puterea de discriminare
# Aplicați F = (n-q)/(q-1) * alpha/(1-alpha). Interpretați descriptiv.
F_discrim = ((n - q) / (q - 1)) * (alpha / (1 - alpha))
putere_df = pd.DataFrame({
    "Axa": [f"LD{i+1}" for i in range(p)],
    "Alpha": alpha,
    "F_descriptiv": F_discrim
})
putere_df.to_csv(OUT / "putere.csv", index=False)
print("CERINȚA 6 - Puterea de discriminare:\n", putere_df)

# CERINȚA 7 – Graficul Fisher
# Folosiți plt.scatter pentru fiecare grup, apoi pentru centrele ZG.
fig, ax = plt.subplots(figsize=(8, 6))
for k in clase:
    mask = (ytr == k)
    ax.scatter(Z[mask, 0], Z[mask, 1], label=f"{k}", alpha=0.7)
ax.scatter(ZG[:, 0], ZG[:, 1], color="black", marker="X", s=100, label="Centre")
for i, k in enumerate(clase):
    ax.annotate(f"Centru {k}", (ZG[i, 0], ZG[i, 1]), xytext=(5, 5), textcoords="offset points", fontweight="bold")
ax.set_xlabel("LD1")
ax.set_ylabel("LD2")
ax.set_title("Proiecțiile Fisher (LD1 vs LD2)")
ax.legend()
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(OUT / "fisher.png", dpi=160)
plt.close(fig)
print("CERINȚA 7: Graficul Fisher salvat în data_out/fisher.png")

# CERINȚA 8 – Distanțe Mahalanobis
# Pentru fiecare centru g, d = Xte-g. Calculați d² = dᵀT⁻¹d.
# solve(T,d.T).T și sum(...,axis=1) calculează distanțele pe rânduri.
D2 = np.zeros((len(Xte), q))
for i, g in enumerate(G):
    d = Xte - g
    D2[:, i] = np.sum(d * np.linalg.solve(T, d.T).T, axis=1)

dist_df = pd.DataFrame(D2, columns=[f"D2_{k}" for k in clase])
dist_df.to_csv(OUT / "distante.csv", index=False)
print("CERINȚA 8: Distanțe Mahalanobis calculate.")

# CERINȚA 9 – Funcțiile de clasificare
# F = solve(T,G.T); F0 = -0.5 * sum(G.T*F,axis=0).
# Folosiți centrele originale, nu centrate, pentru scorurile pe date originale.
F_coef = np.linalg.solve(T, G.T)  # m x q
F0 = -0.5 * np.sum(G.T * F_coef, axis=0)  # q
coef_df = pd.DataFrame(F_coef, index=cols, columns=clase)
coef_df.loc["Constant"] = F0
coef_df.to_csv(OUT / "coeficienti_fisher.csv")
coef_df.to_csv(OUT / "functii_clasificare.csv")
print("CERINȚA 9: Coeficienții funcțiilor de clasificare calculați.")

# CERINȚA 10 – Scoruri și predicții
# S = Xte @ F + F0. Alegeți clasa cu scor maxim folosind argmax(axis=1).
# Verificați că este aceeași clasă ca la argmin pentru distanțe.
S = Xte @ F_coef + F0
pred_scor = clase[np.argmax(S, axis=1)]
pred_dist = clase[np.argmin(D2, axis=1)]
print("CERINȚA 10: Verificare echivalență max scor == min distanță:", np.array_equal(pred_scor, pred_dist))

scor_df = pd.DataFrame(S, columns=[f"Scor_{k}" for k in clase])
scor_df["Predictie"] = pred_scor
scor_df["Real"] = yte
scor_df.to_csv(OUT / "scoruri_test.csv", index=False)

# CERINȚA 11 – Clasificarea observațiilor noi
# Citiți observatii_noi.csv; aplicați coeficienții F și F0 deja calculați.
obs_noi = pd.read_csv(P / "data_in/observatii_noi.csv")
X_noi = obs_noi[cols].to_numpy(dtype=float)
S_noi = X_noi @ F_coef + F0
pred_noi = clase[np.argmax(S_noi, axis=1)]
obs_noi_rez = obs_noi.copy()
obs_noi_rez["Grup_Prezis"] = pred_noi
for i, k in enumerate(clase):
    obs_noi_rez[f"Scor_{k}"] = S_noi[:, i]
obs_noi_rez.to_csv(OUT / "clasificare_noi.csv", index=False)
print("CERINȚA 11: Observații noi clasificate:\n", obs_noi_rez[["ID", "Grup_Prezis"]])

# CERINȚA 12 – Evaluare și comparație
# Calculați accuracy_score și confusion_matrix. Antrenați și LDA cu priori egali.
# LDA sklearn folosește covarianța intragrup, nu T.
acc_curs = accuracy_score(yte, pred_scor)
cm_curs = confusion_matrix(yte, pred_scor, labels=clase)
cm_curs_df = pd.DataFrame(cm_curs, index=clase, columns=clase)
cm_curs_df.to_csv(OUT / "confuzie_Fisher_T.csv")

priors = [1.0 / q] * q
lda = LinearDiscriminantAnalysis(priors=priors, solver="eigen")
lda.fit(Xtr, ytr)
pred_lda = lda.predict(Xte)
acc_lda = accuracy_score(yte, pred_lda)
cm_lda = confusion_matrix(yte, pred_lda, labels=clase)
cm_lda_df = pd.DataFrame(cm_lda, index=clase, columns=clase)
cm_lda_df.to_csv(OUT / "confuzie_sklearn_LDA.csv")

print(f"\nCERINȚA 12: Acuratețe clasificator Curs (T): {acc_curs:.4f}")
print(f"Acuratețe clasificator Sklearn LDA (W): {acc_lda:.4f}")
print("Matrice confuzie Curs:\n", cm_curs_df)
print("Matrice confuzie Sklearn LDA:\n", cm_lda_df)
