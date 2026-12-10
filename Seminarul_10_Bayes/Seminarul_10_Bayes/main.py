import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.special import logsumexp
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, cohen_kappa_score
P = Path(__file__).resolve().parent
OUT = P / 'data_out'
OUT.mkdir(exist_ok=True)

# CERINȚA 1 – Probabilitatea totală și Bayes
# Calculați probabilitatea unui eveniment și posteriorii pentru două cauze.
# Formula: P(A) = Σ P(A|cₖ)P(cₖ); P(cₖ|A) = P(A|cₖ)P(cₖ)/P(A)
# Indiciu: Produsul prior × probabilitate condiționată este contribuția fiecărei cauze. Normalizarea produce posteriori cu suma 1.
priori_c = np.array([0.6, 0.4])
cond_p = np.array([0.05, 0.01])
p_A = np.sum(priori_c * cond_p)
post_c = (priori_c * cond_p) / p_A
print(f"CERINȚA 1: P(A) = {p_A:.4f}, Posteriori = {post_c}, Suma posteriori = {np.sum(post_c):.4f}")


# CERINȚA 2 – Citirea și separarea datelor
# Selectați predictorii și separați stratificat 75%/25%, seed 42.
# Formula: X: n × m; y: etichete
# Indiciu: ID nu este predictor. Toate estimările se fac numai pe antrenare.
date = pd.read_csv(P / "data_in/observatii_grupuri.csv")
cols = [c for c in date.columns if c.startswith("Indicator_")]
X = date[cols].to_numpy(dtype=float)
y = date["Grup"].to_numpy()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
n, m = Xtr.shape
clase = np.unique(ytr)
q = len(clase)
print(f"\nCERINȚA 2: Train shape {Xtr.shape}, Test shape {Xte.shape}, clase: {clase}")


# CERINȚA 3 – Probabilități apriorice
# Determinați frecvențele claselor și probabilitățile apriorice.
# Formula: πₖ = nₖ/n
# Indiciu: Frecvențele provin din train. În acest set echilibrat, priori sunt egali.
frecvente = pd.Series(ytr).value_counts()[clase].to_numpy()
priori = frecvente / n
print(f"\nCERINȚA 3: Frecvențe: {frecvente}, Priori pi_k: {priori}")


# CERINȚA 4 – Densitate prin histograme
# Estimați densitățile condiționate pentru Indicator_1, cu intervale comune.
# Formula: p̂(x|cₖ) = nⱼₖ/(nₖ Δx)
# Indiciu: Folosim aceleași margini pentru clase. Aria totală a fiecărei histograme este 1. Densitatea nu este probabilitate punctuală.
ind1_idx = 0
x1 = Xtr[:, ind1_idx]
bins = np.linspace(x1.min(), x1.max(), 6)
delta_x = bins[1] - bins[0]
print("\nCERINȚA 4 - Densitati histograme pentru Indicator_1:")
for k in clase:
    x_k = Xtr[ytr == k, ind1_idx]
    counts, _ = np.histogram(x_k, bins=bins)
    dens = counts / (len(x_k) * delta_x)
    print(f"Clasa {k}: densitate = {dens.round(4)}, arie = {np.sum(dens * delta_x):.4f}")


# CERINȚA 5 – Centre și covarianță totală
# Calculați centrele claselor și matricea T, conform cursului.
# Formula: gₖ = media clasei; T = XcᵀXc/n
# Indiciu: Cursul utilizează covarianța totală comună T, nu covarianțe separate și nu W.
media = np.mean(Xtr, axis=0)
Xc = Xtr - media
T = (Xc.T @ Xc) / n
G = np.array([np.mean(Xtr[ytr == k], axis=0) for k in clase])
print(f"\nCERINȚA 5: T shape: {T.shape}, G shape: {G.shape}")
pd.DataFrame(T, index=cols, columns=cols).to_csv(OUT / "T.csv")
pd.DataFrame(G, index=clase, columns=cols).to_csv(OUT / "G.csv")


# CERINȚA 6 – Distanțe Mahalanobis
# Calculați distanțele pătratice de la test la fiecare centru.
# Formula: dₖ² = (x−gₖ)ᵀT⁻¹(x−gₖ)
# Indiciu: solve evită inversarea explicită. D are câte un rând pentru fiecare observație de test.
D2 = np.zeros((len(Xte), q))
for i, g in enumerate(G):
    d = Xte - g
    D2[:, i] = np.sum(d * np.linalg.solve(T, d.T).T, axis=1)
pd.DataFrame(D2, columns=[f"D2_{k}" for k in clase]).to_csv(OUT / "distante.csv", index=False)
print("\nCERINȚA 6: Distanțe Mahalanobis pătratice calculate.")


# CERINȚA 7 – Densități Gaussiene și posteriori
# Calculați log-densitățile și probabilitățile aposteriorice.
# Formula: log p(x|cₖ) = −½[m ln(2π)+ln|T|+dₖ²]
# Indiciu: logsumexp normalizează stabil numeric. Posteriorii pe fiecare rând însumează 1.
sign, logdet_T = np.linalg.slogdet(T)
log_dens = -0.5 * (m * np.log(2 * np.pi) + logdet_T + D2)
log_joint = log_dens + np.log(priori)
log_evidence = logsumexp(log_joint, axis=1, keepdims=True)
log_post = log_joint - log_evidence
posteriors = np.exp(log_post)
pd.DataFrame(posteriors, columns=[f"Post_{k}" for k in clase]).to_csv(OUT / "posteriori.csv", index=False)
print("\nCERINȚA 7: Posteriori calculați. Suma pe rânduri:", np.sum(posteriors, axis=1).round(4))


# CERINȚA 8 – Funcții de clasificare
# Calculați coeficienții și constantele Bayes.
# Formula: Fₖ = T⁻¹gₖ; Fₖ₀ = −½gₖᵀFₖ + ln πₖ
# Indiciu: Față de Fisher, se adaugă ln πₖ la constantă. Centrele sunt în coordonate originale.
F_coef = np.linalg.solve(T, G.T)  # m x q
F0 = -0.5 * np.sum(G.T * F_coef, axis=0) + np.log(priori)
coef_df = pd.DataFrame(F_coef, index=cols, columns=clase)
coef_df.loc["Constant"] = F0
coef_df.to_csv(OUT / "functii_clasificare_bayes.csv")
print("\nCERINȚA 8: Coeficienții funcțiilor de clasificare Bayes calculați.")


# CERINȚA 9 – Scoruri și regula Bayes
# Alegeți clasa cu scor maxim și verificați cele trei reguli echivalente.
# Formula: Sₖ(x) = xᵀFₖ + Fₖ₀; minim dₖ² − 2 ln πₖ
# Indiciu: Cu T comună, maximizarea scorului, a posteriorului și minimizarea distanței penalizate sunt echivalente.
S = Xte @ F_coef + F0
pred_scor = clase[np.argmax(S, axis=1)]
pred_post = clase[np.argmax(posteriors, axis=1)]
penalized_dist = D2 - 2 * np.log(priori)
pred_dist = clase[np.argmin(penalized_dist, axis=1)]
echivalente = np.array_equal(pred_scor, pred_post) and np.array_equal(pred_scor, pred_dist)
print(f"\nCERINȚA 9: Verificare echivalență 3 reguli (Scor == Posterior == Distanță penalizată): {echivalente}")


# CERINȚA 10 – Efectul priorilor și observații noi
# Comparați priori egali cu scenariul 0,1 / 0,2 / 0,7; clasificați observațiile noi.
# Formula: S_nou = S + ln π_nou − ln π
# Indiciu: Scenariul alternativ este ipotetic, nu estimat din test. Nu reantrenăm modelul.
priori_alt = np.array([0.1, 0.2, 0.7])
S_alt = S + np.log(priori_alt) - np.log(priori)
pred_alt = clase[np.argmax(S_alt, axis=1)]
print(f"\nCERINȚA 10 - Predicții priori egali: {pred_scor}")
print(f"Predicții priori alternativi (0.1, 0.2, 0.7): {pred_alt}")

obs_noi = pd.read_csv(P / "data_in/observatii_noi.csv")
X_noi = obs_noi[cols].to_numpy(dtype=float)
S_noi = X_noi @ F_coef + F0
pred_noi = clase[np.argmax(S_noi, axis=1)]
obs_noi_df = obs_noi.copy()
obs_noi_df["Grup_Prezis"] = pred_noi
obs_noi_df.to_csv(OUT / "clasificare_noi.csv", index=False)
print("Observații noi clasificate:\n", obs_noi_df[["ID", "Grup_Prezis"]])


# CERINȚA 11 – Matrice de confuzie și acuratețe
# Calculați acuratețea pe clase, medie și globală.
# Formula: Aᵢ = cᵢᵢ/Σⱼ cᵢⱼ; A_med = Σ Aᵢ/q; A = tr(C)/N
# Indiciu: Rândurile sunt clase reale, coloanele clase prezise. Media pe clase diferă de globală când clasele sunt dezechilibrate.
cm = confusion_matrix(yte, pred_scor, labels=clase)
A_clase = np.diag(cm) / np.sum(cm, axis=1)
A_medie = np.mean(A_clase)
A_global = np.trace(cm) / np.sum(cm)
pd.DataFrame(cm, index=clase, columns=clase).to_csv(OUT / "confuzie.csv")
print(f"\nCERINȚA 11: Acuratețe globală: {A_global:.4f}, medie: {A_medie:.4f}, pe clase: {A_clase}")


# CERINȚA 12 – Indicele Cohen-Kappa
# Calculați acordul așteptat și Kappa; verificați cu sklearn.
# Formula: Pₑ = Σ rᵢcᵢ/N²; κ = (A−Pₑ)/(1−Pₑ)
# Indiciu: Kappa corectează acordul observat pentru acordul așteptat din marginale. Dacă Pₑ=1, indicele nu este definit.
N = np.sum(cm)
r = np.sum(cm, axis=1)
c = np.sum(cm, axis=0)
Pe = np.sum(r * c) / (N ** 2)
kappa = (A_global - Pe) / (1 - Pe) if (1 - Pe) != 0 else 1.0
kappa_sk = cohen_kappa_score(yte, pred_scor, labels=clase)
print(f"\nCERINȚA 12: Pe: {Pe:.4f}, Kappa manual: {kappa:.4f}, Kappa sklearn: {kappa_sk:.4f}")
