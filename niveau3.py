"""
Niveau 3 : extension = reranking.
Même agent qu'au niveau 2 (un seul changement) : sa recherche prend 20 candidats
(BM25 + embeddings + RRF), puis le LLM les relit et garde les 5 plus utiles.
"""

import niveau2


def repondre(question: str) -> dict:
    return niveau2.repondre(question, rerank=True)
