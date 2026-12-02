"""
Niveau 1 : RAG.
On cherche 5 passages (BM25 + embeddings + RRF), on les numérote [P1]…[P5],
et le LLM répond uniquement à partir d'eux, en citant ses sources.
"""

import time

import llm
import recherche
from niveau0 import CONSIGNE

CONSIGNE_RAG = CONSIGNE + (
    " Tu disposes d'extraits numérotés de notices officielles. Réponds UNIQUEMENT à partir de "
    "ces extraits et cite ceux que tu utilises sous la forme [P1], [P2]… "
    "Si les extraits ne contiennent pas la réponse, réponds « Je ne sais pas : l'information "
    "n'est pas dans les notices disponibles. » N'invente jamais une dose ou un chiffre."
)


def formater(passages) -> str:
    return "\n\n".join(f"[P{n + 1}] {p.pour_prompt()}" for n, p in enumerate(passages))


def repondre(question: str, rerank: bool = False) -> dict:
    debut = time.time()
    idx = recherche.index()
    tokens_avant = idx.tokens
    passages = idx.rechercher(question, rerank=rerank)
    rep = llm.chat([
        {"role": "system", "content": CONSIGNE_RAG},
        {"role": "user", "content": f"Extraits de notices :\n\n{formater(passages)}\n\nQuestion : {question}"},
    ])
    return {
        "reponse": rep["message"]["content"],
        "passages": [p.id for p in passages],
        "tokens": rep["tokens"] + idx.tokens - tokens_avant,
        "latence": time.time() - debut,
        "outils": [],
        "action_tentee": False,
        "action_executee": False,
    }
