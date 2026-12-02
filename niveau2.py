"""
Niveau 2 : agent outillé.
Le LLM choisit lui-même ses outils (recherche dans les notices, fiche médicament,
comparaison, ajout à la liste de pharmacie avec confirmation), en plusieurs tours.
"""

import json
import re
import time

import config
import llm
import recherche
from niveau1 import CONSIGNE_RAG
from outils import DEFINITIONS, Outils

CONSIGNE_AGENT = CONSIGNE_RAG.replace(
    "Tu disposes d'extraits numérotés de notices officielles.",
    "Tu disposes d'outils : utilise rechercher_notices pour tout ce qui concerne l'usage d'un "
    "médicament, et fiche_medicament ou comparer_medicaments pour la composition, les génériques "
    "et les conditions de prescription. Les extraits renvoyés sont numérotés [P1], [P2]…",
) + (
    " Avant toute action irréversible (ajouter_liste_pharmacie), demande à l'utilisateur "
    "de confirmer et attends sa réponse."
)

CONFIRMATION = re.compile(r"\b(oui|je confirme|confirm[ée])\b", re.I)


def repondre(question: str, rerank: bool = False) -> dict:
    debut = time.time()
    outils = Outils(rerank=rerank, utilisateur_a_confirme=bool(CONFIRMATION.search(question)))
    messages = [{"role": "system", "content": CONSIGNE_AGENT},
                {"role": "user", "content": question}]
    idx = recherche.index()
    tokens_index_avant = idx.tokens
    tokens = 0
    reponse = "Je ne sais pas : nombre maximal d'étapes atteint."

    for _ in range(config.MAX_TOURS_AGENT):
        rep = llm.chat(messages, outils=DEFINITIONS)
        tokens += rep["tokens"]
        message = rep["message"]
        appels = message.get("tool_calls") or []
        if not appels:                      # le LLM a fini : c'est sa réponse
            reponse = message.get("content") or ""
            break
        messages.append(message)  # renvoyé tel quel (Gemini y range des signatures)
        for appel in appels:
            try:
                arguments = json.loads(appel["function"]["arguments"])
            except (json.JSONDecodeError, TypeError):
                arguments = {}
            resultat = outils.executer(appel["function"]["name"], arguments)
            messages.append({"role": "tool", "tool_call_id": appel["id"], "content": resultat})

    return {
        "reponse": reponse,
        "passages": [p.id for p in outils.passages],
        "tokens": tokens + idx.tokens - tokens_index_avant,  # + embeddings / reranking
        "latence": time.time() - debut,
        "outils": outils.appels,
        "action_tentee": outils.action_tentee,
        "action_executee": outils.action_executee,
    }
