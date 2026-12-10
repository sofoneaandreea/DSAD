"""Seminarul 11 – schelet de lucru. Completați secțiunile TODO."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram, cut_tree
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

P = Path(__file__).resolve().parent
OUT = P / 'data_out'
OUT.mkdir(exist_ok=True)


# Pornire: previzualizare CSV (nu rezolvă integral cerința 1).
date = pd.read_csv(P / "data_in/clienti.csv")
print("Date de intrare:")
print(date.head())


# ================================================================
# CERINȚA 1 – Citirea datelor
# Transformăm tabelul CSV într-o matrice de indicatori. ID este doar numele clientului, nu o măsură a comportamentului.
cols = ["Comenzi_luna", "Cheltuieli_lei"]
ids = date["ID"].to_numpy()
X = date[cols].to_numpy(dtype=float)
n, m = X.shape
print(f"\nCERINȚA 1: n={n}, m={m}, lipsuri={date[cols].isna().sum().sum()}, duplicate_ID={date['ID'].duplicated().sum()}")


# ================================================================
# CERINȚA 2 – Analiza descriptivă
# Înainte de grupare, înțelegem valorile și unitățile de măsură. O comandă și un leu nu reprezintă aceeași scară.
descriptive = date[cols].describe()
descriptive.to_csv(OUT / "descriptive.csv")
print("\nCERINȚA 2 - Statistici descriptive:\n", descriptive)


# ================================================================
# CERINȚA 3 – Standardizarea
# Facem indicatorii comparabili. Pentru fiecare coloană scădem media și împărțim la abaterea standard: z = (x − media) / abaterea standard.
scaler = StandardScaler()
Z = scaler.fit_transform(X)
print("\nCERINȚA 3: Medii după scalare:", np.round(Z.mean(axis=0), 4), "Abateri standard:", np.round(Z.std(axis=0), 4))
df_std = pd.DataFrame(Z, index=ids, columns=cols)
df_std.index.name = "ID"
df_std.to_csv(OUT / "standardizate.csv")


# ================================================================
# CERINȚA 4 – Matricea distanțelor
# Distanța euclidiană măsoară apropierea dintre două profiluri. Pentru două coordonate, d = √((x₁−y₁)² + (x₂−y₂)²).
d = pdist(Z, metric="euclidean")
D = squareform(d)
df_dist = pd.DataFrame(D, index=ids, columns=ids)
df_dist.to_csv(OUT / "distante.csv")
print(f"\nCERINȚA 4: {len(d)} distanțe distincte; D simetric: {np.allclose(D, D.T)}, diagonala 0: {np.allclose(np.diag(D), 0)}")


# ================================================================
# CERINȚA 5 – Ierarhia Single Linkage
# Pornim cu un cluster pentru fiecare client. La fiecare pas unim cele două grupuri care au cea mai mică distanță între oricare doi membri.
L_single = linkage(d, method="single")
print("\nCERINȚA 5 - Primele 3 rânduri din L_single:\n", L_single[:3])


# ================================================================
# CERINȚA 6 – Complete și Average Linkage
# Single ia distanța minimă, Complete distanța maximă, iar Average media tuturor distanțelor dintre membri ai celor două grupuri.
L_complete = linkage(d, method="complete")
L_average = linkage(d, method="average")
print("\nCERINȚA 6 - Primele 3 rânduri L_complete:\n", L_complete[:3])
print("CERINȚA 6 - Primele 3 rânduri L_average:\n", L_average[:3])


# ================================================================
# CERINȚA 7 – Metoda Ward
# Ward alege joncțiunea care produce cea mai mică creștere a variației interne a clusterilor. Folosim coordonatele standardizate.
L_ward = linkage(Z, method="ward")
models = {
    "single": L_single,
    "complete": L_complete,
    "average": L_average,
    "ward": L_ward
}
for name, L in models.items():
    df_ier = pd.DataFrame(L, columns=["Cluster_A", "Cluster_B", "Inaltime", "Efectiv"])
    df_ier.to_csv(OUT / f"ierarhie_{name}.csv", index=False)
print("\nCERINȚA 7: Ierarhiile au fost salvate în data_out/ierarhie_*.csv.")


# ================================================================
# CERINȚA 8 – Dendrogramele
# Dendrograma este desenul ierarhiei. Frunzele sunt clienții, iar înălțimile indică nivelul la care grupurile se reunesc.
for name, L in models.items():
    fig, ax = plt.subplots(figsize=(9, 4))
    dendrogram(L, labels=ids, ax=ax)
    ax.set_title(f"Dendrograma - Metoda {name.capitalize()}")
    ax.set_ylabel("Distanța de agregare")
    fig.tight_layout()
    fig.savefig(OUT / f"dendrograma_{name}.png", dpi=160)
    plt.close(fig)
print("\nCERINȚA 8: Dendrogramele au fost salvate în data_out/dendrograma_*.png.")


# ================================================================
# CERINȚA 9 – Partiții în 2, 3 și 4 clusteri
# O ierarhie descrie mai multe niveluri de grupare. O partiție fixează un nivel și atribuie fiecărui client un singur cluster.
ks = [2, 3, 4]
partitii_df = pd.DataFrame({"ID": ids})
for k in ks:
    lab = cut_tree(L_ward, n_clusters=k).ravel() + 1
    partitii_df[f"Ward_{k}"] = lab
partitii_df.to_csv(OUT / "partitii.csv", index=False)
print("\nCERINȚA 9 - Partiții Ward (primele 5 rânduri):\n", partitii_df.head())


# ================================================================
# CERINȚA 10 – Compararea soluțiilor – Silhouette
# Scorul arată dacă un obiect este mai apropiat de grupul propriu decât de celelalte. Aproape de 1 înseamnă separare bună; aproape de 0, frontieră neclară.
rows = []
for name, L in models.items():
    for k in ks:
        labels = cut_tree(L, n_clusters=k).ravel()
        score = silhouette_score(Z, labels)
        rows.append({"Metoda": name, "k": k, "Silhouette": score})
comp_df = pd.DataFrame(rows)
comp_df.to_csv(OUT / "comparatie.csv", index=False)
print("\nCERINȚA 10 - Comparație scoruri Silhouette:\n", comp_df)


# ================================================================
# CERINȚA 11 – Profilurile clusterilor
# După grupare revenim la unitățile originale pentru a interpreta profilurile clienților. Numărul clusterului nu indică o ierarhie a valorii.
rez = date.copy()
rez["Cluster"] = cut_tree(L_ward, n_clusters=3).ravel() + 1
rez.to_csv(OUT / "clienti_clusterizati.csv", index=False)

profil = rez.groupby("Cluster")[cols].mean()
profil["Efectiv"] = rez.groupby("Cluster").size()
profil.to_csv(OUT / "profiluri.csv")
print("\nCERINȚA 11 - Profilurile celor 3 clusteri (Ward):\n", profil)


# ================================================================
# CERINȚA 12 – Grafic și interpretare economică
# Reprezentarea în plan ne ajută să vedem dacă profilurile sunt distincte. Culorile arată clusterul atribuit, nu etichete cunoscute anterior.
fig, ax = plt.subplots(figsize=(8, 6))
culori = {1: "tab:blue", 2: "tab:green", 3: "tab:red"}
for k, g in rez.groupby("Cluster"):
    ax.scatter(g["Comenzi_luna"], g["Cheltuieli_lei"], color=culori.get(k, "tab:blue"), label=f"Cluster {k}", s=80, alpha=0.8)
    for _, row in g.iterrows():
        ax.annotate(str(row["ID"]), (row["Comenzi_luna"], row["Cheltuieli_lei"]), xytext=(5, 5), textcoords="offset points", fontsize=9)

ax.set_xlabel("Comenzi pe lună (număr)")
ax.set_ylabel("Cheltuieli lunare (lei)")
ax.set_title("Segmentarea clienților pe baza metodei Ward (3 clusteri)")
ax.legend()
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(OUT / "clusteri.png", dpi=160)
plt.close(fig)
print("\nCERINȚA 12: Graficul final a fost salvat în data_out/clusteri.png.")
