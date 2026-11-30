"""
Étape 2 : choisir les médicaments du projet.

Pour chaque nom de la liste, on garde UNE forme commercialisée
(celle dont le nom est le plus court, ex. "DOLIPRANE 1000 mg, comprimé")
et on enregistre le résultat dans medicaments.csv.

Utilisation :  python choisir_medicaments.py
"""

import pandas as pd

from load_data import lire_fichier

NOMS = [
    # Douleur / fièvre
    "DOLIPRANE 1000 MG, COMPRIM", "EFFERALGAN", "ADVIL", "NUROFEN", "ASPIRINE UPSA",
    # Digestif
    "SPASFON, COMPRIM", "SMECTA 3 G", "LOPERAMIDE", "GAVISCON", "MOPRAL", "VOGALENE", "FORLAX",
    # Allergie / rhume / gorge
    "AERIUS", "ZYRTEC ", "XYZALL", "HUMEX", "STREPSILS", "TOPLEXIL",
    # Sur ordonnance
    "CLAMOXYL", "AUGMENTIN", "LEVOTHYROX", "KARDEGIC", "VENTOLINE 100",
    "XANAX", "STILNOX",
    # Peau / muscles
    "BIAFINE", "BEPANTHEN", "FUCIDINE", "DAKTARIN", "VOLTARENE",
]

specialites = lire_fichier("CIS_bdpm.txt")
commercialises = specialites[specialites["etat_commercialisation"] == "Commercialisée"]

lignes = []
for nom in NOMS:
    # Médicaments dont le nom COMMENCE par le nom cherché
    trouves = commercialises[commercialises["denomination"].str.upper().str.startswith(nom)]
    if trouves.empty:
        print(f"   {nom:14s} -> INTROUVABLE")
        continue
    # On garde le nom le plus court (souvent la forme la plus simple)
    choix = trouves.loc[trouves["denomination"].str.len().idxmin()]
    lignes.append(choix[["cis", "denomination", "forme"]])
    print(f"OK {nom:14s} -> {choix['cis']}  {choix['denomination']}")

resultat = pd.DataFrame(lignes)
resultat.to_csv("medicaments.csv", index=False, encoding="utf-8-sig")
print(f"\n{len(resultat)} médicaments enregistrés dans medicaments.csv")