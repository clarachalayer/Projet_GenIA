"""
Chargement des fichiers de la Base de données publique des médicaments (BDPM).

Source : base-donnees-publique.medicaments.gouv.fr (ANSM, HAS, UNCAM)
Mise à jour des fichiers : 20/11/2026 (présentations : 30/11/2026)

Les fichiers sont des .txt séparés par des tabulations, sans ligne d'en-tête,
et dans des encodages qui varient. Ce script les lit SANS les modifier.

Utilisation :  python load_data.py
"""

import csv
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

# Noms des colonnes, d'après la documentation officielle de la BDPM.
COLONNES = {
    "CIS_bdpm.txt": [
        "cis", "denomination", "forme", "voies_administration",
        "statut_amm", "type_procedure_amm", "etat_commercialisation",
        "date_amm", "statut_bdm", "num_autorisation_europeenne",
        "titulaires", "surveillance_renforcee",
    ],
    "CIS_COMPO_bdpm.txt": [
        "cis", "element_pharmaceutique", "code_substance", "substance",
        "dosage", "reference_dosage", "nature_composant", "num_liaison",
    ],
    "CIS_GENER_bdpm.txt": [
        "id_groupe", "libelle_groupe", "cis", "type_generique", "num_tri",
    ],
    "CIS_CPD_bdpm.txt": [
        "cis", "condition",
    ],
    # Fichier des présentations : le nombre de colonnes de prix a changé
    # selon les versions, on garde donc seulement les premières colonnes nommées.
    "CIS_CIP_bdpm.txt": [
        "cis", "cip7", "libelle_presentation", "statut_presentation",
        "etat_commercialisation", "date_declaration", "cip13",
        "agrement_collectivites", "taux_remboursement","prix_sans_honoraires", "prix_avec_honoraires", "honoraires",
        "indications_remboursement",
    ],
}


def lire_fichier(nom: str) -> pd.DataFrame:
    """Lit un fichier BDPM en essayant UTF-8 puis Latin-1."""
    chemin = DATA_DIR / nom
    for encodage in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(
                chemin,
                sep="\t",
                header=None,
                dtype=str,
                encoding=encodage,
                quoting=csv.QUOTE_NONE,  # certains textes contiennent des guillemets
                on_bad_lines="warn",
            )
            break
        except UnicodeDecodeError:
            continue

    # Une tabulation en fin de ligne crée une colonne vide à la fin : on la retire.
    # (On ne retire QUE les colonnes vides de fin, sinon les noms se décaleraient.)
    while df.shape[1] > 0 and df.iloc[:, -1].isna().all():
        df = df.iloc[:, :-1]

    # On nomme les colonnes connues ; les éventuelles colonnes en plus
    # (ex. prix) gardent un nom générique "col_10", "col_11"...
    noms = COLONNES.get(nom, [])
    nouveaux_noms = [
        noms[i] if i < len(noms) else f"col_{i}" for i in range(df.shape[1])
    ]
    df.columns = nouveaux_noms

    # Nettoyage léger des espaces autour du texte (on ne touche pas au contenu).
    for col in df.columns:
        df[col] = df[col].str.strip()
    return df


def charger_tout() -> dict[str, pd.DataFrame]:
    """Charge les 5 fichiers et les renvoie dans un dictionnaire."""
    return {
        "specialites": lire_fichier("CIS_bdpm.txt"),
        "presentations": lire_fichier("CIS_CIP_bdpm.txt"),
        "compositions": lire_fichier("CIS_COMPO_bdpm.txt"),
        "generiques": lire_fichier("CIS_GENER_bdpm.txt"),
        "conditions": lire_fichier("CIS_CPD_bdpm.txt"),
    }


def rechercher(specialites: pd.DataFrame, texte: str) -> pd.DataFrame:
    """Recherche simple d'un médicament par son nom (insensible à la casse)."""
    masque = specialites["denomination"].str.contains(texte, case=False, na=False)
    return specialites.loc[masque, ["cis", "denomination", "forme"]]


if __name__ == "__main__":
    tables = charger_tout()

    print("=== Taille des fichiers ===")
    for nom, df in tables.items():
        print(f"{nom:15s} : {df.shape[0]:6d} lignes, {df.shape[1]:2d} colonnes")

    print("\n=== Premières lignes des spécialités ===")
    print(tables["specialites"].head(3).to_string())

    print("\n=== Test de recherche : 'DOLIPRANE' ===")
    print(rechercher(tables["specialites"], "DOLIPRANE").head(10).to_string())