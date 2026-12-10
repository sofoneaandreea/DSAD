import numpy as np
import pandas as pd

# 1. COMPLETAM VALORILE LIPSA (DACA EXISTA)
def nan_replace_df(t):
    # Parcurgem fiecare coloana din tabel.
    for coloana in t.columns:
        if t[coloana].isna().any():
            # Coloanele numerice: completam cu media.
            if pd.api.types.is_numeric_dtype(t[coloana]):
                t[coloana] = t[coloana].fillna(t[coloana].mean())
            else:
                # Coloanele text: completam cu valoarea cea mai frecventa.
                t[coloana] = t[coloana].fillna(t[coloana].mode()[0])
    return t


# 2. ANALIZA IN COMPONENTE PRINCIPALE (PCA)
def acp(x, scal=True, ddof=0):
    # x = matricea cu date numerice: randuri = tari, coloane = variabile.
    n, m = x.shape

    # Centram datele: din fiecare valoare scadem media coloanei.
    x_ = x - np.mean(x, axis=0)

    if scal:
        # Standardizam: impartim la abaterea standard a coloanei.
        abateri = np.std(x, axis=0, ddof=ddof)
        if np.any(abateri == 0):
            raise ValueError('O coloana are abaterea standard zero.')
        x_ = x_ / abateri

    # Calculam matricea de corelatie (cand scal=True si ddof=0).
    R = (x_.T @ x_) / (n - ddof)

    # eigh() calculeaza valorile proprii si vectorii proprii.
    # Folosim eigh() deoarece R este o matrice simetrica.
    valori, vectori = np.linalg.eigh(R)

    # Ordonam componentele descrescator dupa valoarea proprie.
    ordine = np.argsort(valori)[::-1]
    alpha = valori[ordine]
    a = vectori[:, ordine]
    return alpha, a


# 3. TABELUL VARIANTEI
def tabelare_varianta(alpha):
    # Procentul arata cat explica fiecare componenta din total.
    procente = alpha * 100 / np.sum(alpha)

    # cumsum() aduna valorile succesiv (suma cumulata).
    t = pd.DataFrame({
        'Varianta': alpha,
        'Varianta cumulata': np.cumsum(alpha),
        'Procent varianta': procente,
        'Procent cumulat': np.cumsum(procente)
    }, index=['C' + str(i + 1) for i in range(len(alpha))])
    t.index.name = 'Componenta'
    return t