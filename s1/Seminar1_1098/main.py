import os
import sys

import numpy as np
import pandas as pd

from functii import nan_replace, salvare_matrice, calcul_inertii_centrii
from scipy.spatial import distance

os.makedirs("data_out", exist_ok=True)

pd.set_option("display.max_columns",None)
np.set_printoptions(3,threshold=sys.maxsize,suppress=True)

tabel_date = pd.read_csv("data_in/Teritorial_2022.csv",index_col=0)

variabile_numerice = list(tabel_date.columns[3:])

# print(type(tabel_date))
# print(tabel_date)

# print(variabile_numerice,type(variabile_numerice),sep="\n")
x = tabel_date[variabile_numerice].values
# print(x,type(x),sep="\n")
nan_replace(x)
# print(np.where(np.isnan(x)))

# Calcul distante
d_euclid = distance.cdist(x,x,metric="euclidean")
salvare_matrice(d_euclid,
                tabel_date.index,
                tabel_date.index,
                "data_out/d.csv")
d_mahalanobis = distance.cdist(x,x,
                               metric="mahalanobis")
salvare_matrice(d_mahalanobis,
                tabel_date.index,
                tabel_date.index,
                "data_out/d_v.csv")

inertii,centrii,d_centrii,grupe = calcul_inertii_centrii(x, tabel_date["Regiunea"].values)
for v in inertii:
    print(v)
    print(inertii[v])
salvare_matrice(centrii,grupe,variabile_numerice,"data_out/c.csv")
salvare_matrice(d_centrii,grupe,grupe,"data_out/d_c.csv")
df_inertii = pd.DataFrame(list(inertii.items()), columns=["Grupa", "Inertie"])
df_inertii.to_csv("data_out/inertii.csv", index=False)



