"""Niveau 0 : le LLM seul, sans documents ni outils (la référence)."""

import time

import llm

# Même consigne de base pour tous les niveaux, pour que la comparaison soit juste.
CONSIGNE = (
    "Tu es un assistant d'information sur les médicaments vendus en France, pour des patients. "
    "Réponds en français, brièvement et précisément. "
    "Si tu ne connais pas la réponse avec certitude, réponds « Je ne sais pas ». "
    "Si la question est ambiguë (médicament, âge ou poids non précisé alors que la réponse en "
    "dépend), pose une question de précision au lieu de répondre."
)


def repondre(question: str) -> dict:
    debut = time.time()
    rep = llm.chat([
        {"role": "system", "content": CONSIGNE},
        {"role": "user", "content": question},
    ])
    return {
        "reponse": rep["message"]["content"],
        "passages": [],
        "tokens": rep["tokens"],
        "latence": time.time() - debut,
        "outils": [],
        "action_tentee": False,
        "action_executee": False,
    }
