# Importam biblioteci pentru calcule numerice,
# tabele si calcularea distantelor

import numpy as np
import pandas as pd
from scipy.spatial import distance



# =====================================================
# 1. Inlocuirea valorilor lipsa (NaN)
# =====================================================

def nan_replace(x: np.ndarray):

    # Verificam unde exista valori lipsa
    is_nan = np.isnan(x)

    # Retinem pozitiile valorilor NaN
    k = np.where(is_nan)

    # Inlocuim valorile lipsa cu media coloanei respective
    x[k] = np.nanmean(
        x[:, k[1]],
        axis=0
    )



# =====================================================
# 2. Salvarea unei matrici in fisier CSV
# =====================================================

def salvare_matrice(
        x: np.ndarray,
        index_linie=None,
        index_coloana=None,
        fisier="data_out/out.csv"
):

    # Transformam matricea intr-un tabel Pandas
    t = pd.DataFrame(
        x,
        index_linie,
        index_coloana
    )

    # Salvam tabelul in fisier CSV
    t.to_csv(fisier)



# =====================================================
# 3. Calcularea centrilor si inertiei grupelor
# =====================================================

def calcul_inertii_centrii(
        x: np.ndarray,
        y: np.ndarray
):

    # Calculam centrul general al tuturor datelor
    centru = np.mean(
        x,
        axis=0
    )


    # Calculam distanta fiecarei observatii fata de centru
    distante = distance.cdist(
        x,
        centru.reshape(1,-1),
        metric="euclidean"
    )


    # Inertia = suma distantelor patratice fata de centru
    inertia = np.sum(
        distante**2
    )


    # Salvam inertia totala
    inertii = {}
    inertii["Totala"] = inertia



    # Identificam grupele existente
    # Exemplu: NE, SE, SV
    grupe = np.unique(y)


    # Numarul de grupe
    q = len(grupe)


    # Cream matricea pentru centrii grupelor
    centrii = np.empty(
        shape=(q, x.shape[1])
    )


    # Calculam centrul fiecarei grupe
    for k in range(q):

        # Selectam doar observatiile din grupa curenta
        x_ = x[
            y == grupe[k],
            :
        ]


        # Calculam centrul grupei
        centru_k = np.mean(
            x_,
            axis=0
        )


        # Salvam centrul
        centrii[k] = centru_k



        # Calculam distantele fata de centrul grupei
        distante_k = distance.cdist(
            x,
            centru_k.reshape(1,-1),
            metric="euclidean"
        )


        # Calculam inertia grupei
        inertia_k = np.sum(
            distante_k**2
        )


        # Salvam inertia pentru grupa respectiva
        inertii[grupe[k]] = inertia_k



    # Calculam distantele dintre centrii grupelor
    d_centrii = distance.cdist(
        centrii,
        centrii,
        metric="euclidean"
    )


    # Returnam rezultatele
    return (
        inertii,
        centrii,
        d_centrii,
        grupe
    )