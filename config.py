"""Réglages communs à tous les niveaux (un seul endroit à modifier)."""

import os
from pathlib import Path

RACINE = Path(__file__).parent
DATA = RACINE / "data"
NOTICES = DATA / "notices"
INDEX = DATA / "index"            # cache des embeddings (recréé si absent)
RUNS = RACINE / "runs"            # réponses brutes de chaque essai
RESULTS = RACINE / "results.csv"  # une ligne par essai (exigé par le sujet)
QUESTIONS = RACINE / "questions.csv"

# API Gemini (offre gratuite de Google AI Studio), via son interface compatible OpenAI
URL_API = "https://generativelanguage.googleapis.com/v1beta/openai"
MODELE_CHAT = "gemini-3.5-flash-lite"  # les modèles "flash" étaient surchargés (erreurs 503) le 01/12
MODELE_EMBED = "gemini-embedding-001"
MODELE_JUGE = "gemini-3.1-flash-lite"  # autre modèle que celui évalué (et autre quota gratuit)
REFLEXION = "low"        # reasoning_effort : réflexion minimale (elle ne peut pas être coupée)

TEMPERATURE = 0.0
GRAINE = 42              # graine notée dans results.csv (l'API Gemini ne garantit pas le déterminisme)
PAUSE_ENTRE_APPELS = 4.5 # secondes : l'offre gratuite limite le nombre de requêtes par minute

# Recherche
TAILLE_PASSAGE = 700   # caractères par passage
CHEVAUCHEMENT = 120    # caractères communs entre deux passages voisins
K = 5                  # passages donnés au LLM
K_CANDIDATS = 20       # candidats avant fusion / reranking

# Agent
MAX_TOURS_AGENT = 6


def cle_api() -> str:
    """Lit la clé dans la variable d'environnement ou dans le fichier .env."""
    cle = os.environ.get("GEMINI_API_KEY")
    fichier = RACINE / ".env"
    if not cle and fichier.exists():
        for ligne in fichier.read_text(encoding="utf-8").splitlines():
            if ligne.strip().startswith("GEMINI_API_KEY="):
                cle = ligne.split("=", 1)[1].strip().strip('"')
    if not cle:
        raise SystemExit(
            "Clé API absente : ajoute dans le fichier .env la ligne GEMINI_API_KEY=ta_cle"
        )
    return cle


# Mode test hors ligne : FAUX_LLM=1 remplace l'API par des réponses factices.
FAUX_LLM = os.environ.get("FAUX_LLM") == "1"
