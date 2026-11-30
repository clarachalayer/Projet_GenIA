"""
Étape 3 : télécharger la notice de chaque médicament de medicaments.csv.

Chaque notice est enregistrée en texte brut dans data/notices/<code CIS>.txt
Source : base-donnees-publique.medicaments.gouv.fr (ANSM)

Utilisation :  python telecharger_notices.py
"""

import re
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

URL = "https://base-donnees-publique.medicaments.gouv.fr/medicament/{cis}/extrait"
DOSSIER = Path("data/notices")
DOSSIER.mkdir(parents=True, exist_ok=True)

medicaments = pd.read_csv("medicaments.csv", dtype=str)

for _, med in medicaments.iterrows():
    cis = med["cis"]
    fichier = DOSSIER / f"{cis}.txt"

    # Déjà téléchargée ? On ne recommence pas.
    if fichier.exists():
        print(f"-- {cis} déjà présent")
        continue

    page = requests.get(URL.format(cis=cis), timeout=30)
    soup = BeautifulSoup(page.text, "html.parser")

    # La notice est dans l'onglet "Notice", bloc "contenu"
    onglet = soup.select_one("#tabpanel-notice-panel #contenu")
    if onglet is None:
        print(f"!! {cis} {med['denomination']} : pas de notice trouvée")
        continue

    texte = onglet.get_text("\n")
    texte = texte.replace("Imprimer", "")
    texte = texte.replace("Redirection vers le haut de page", "")  # lien de navigation du site
    texte = re.sub(r"[ \t]+", " ", texte)         # espaces multiples -> un seul
    texte = re.sub(r"\n\s*\n+", "\n\n", texte)     # lignes vides multiples -> une seule
    texte = re.sub(r"\n\s*·\s*\n\s*", "\n- ", texte)  # puces "·" isolées -> "- " devant la ligne
    texte = texte.strip()

    # En-tête : nom du médicament + source (exigé par la licence)
    entete = (
        f"MEDICAMENT : {med['denomination']}\n"
        f"CODE CIS : {cis}\n"
        f"SOURCE : base-donnees-publique.medicaments.gouv.fr (ANSM)\n\n"
    )
    fichier.write_text(entete + texte, encoding="utf-8")
    print(f"OK {cis} {med['denomination'][:50]}  ({len(texte)} caractères)")

    time.sleep(1)  # on attend 1 seconde entre deux pages, par politesse pour le site

print("\nTerminé. Notices dans le dossier data/notices/")