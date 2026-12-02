"""
Recherche de passages dans les notices (niveaux 1, 2 et 3).

- découpage des notices en passages ;
- BM25 écrit à la main (composant "sans framework" exigé par le sujet) ;
- recherche par embeddings (Gemini) ;
- fusion des deux classements par RRF, écrite à la main ;
- reranking par le LLM (niveau 3 uniquement).
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

import numpy as np

import config
import llm


# --------------------------------------------------------------------------
# 1. Découpage
# --------------------------------------------------------------------------

@dataclass
class Passage:
    id: str          # "<code CIS>#<numéro>"
    cis: str
    medicament: str
    rubrique: str    # ex. "3. Comment prendre"
    texte: str

    def pour_prompt(self) -> str:
        return f"{self.medicament} — {self.rubrique}\n{self.texte}"


RUBRIQUES = [
    (r"1\.\s*QU.EST-CE QUE", "1. Qu'est-ce que c'est et indications"),
    (r"2\.\s*QUELLES SONT LES INFORMATIONS", "2. Avant de prendre (contre-indications, précautions)"),
    (r"3\.\s*COMMENT (PRENDRE|UTILISER|APPLIQUER|DONNER)", "3. Posologie et mode d'emploi"),
    (r"4\.\s*QUELS SONT LES EFFETS", "4. Effets indésirables"),
    (r"5\.\s*COMMENT CONSERVER", "5. Conservation"),
    (r"6\.\s*CONTENU DE L", "6. Composition et emballage"),
]


def lire_notice(chemin) -> tuple[str, str, str]:
    """Renvoie (cis, nom du médicament, texte) avec les espaces normalisés."""
    brut = chemin.read_text(encoding="utf-8")
    entete, corps = brut.split("\n\n", 1)
    nom = re.search(r"MEDICAMENT : (.*)", entete).group(1).strip()
    cis = re.search(r"CODE CIS : (\d+)", entete).group(1)
    # Certaines notices ont un mot par ligne : on remet tout sur une ligne.
    return cis, nom, re.sub(r"\s+", " ", corps).strip()


def decouper(cis: str, nom: str, texte: str) -> list[Passage]:
    # Position du début de chaque rubrique (titres en majuscules dans la notice)
    debuts = []
    for motif, titre in RUBRIQUES:
        m = list(re.finditer(motif, texte))
        if m:
            debuts.append((m[-1].start(), titre))
    debuts.sort()

    def rubrique_de(position):
        titre = "Encadré et sommaire"
        for debut, t in debuts:
            if debut <= position:
                titre = t
        return titre

    passages, pos, n = [], 0, 0
    while pos < len(texte):
        fin = min(pos + config.TAILLE_PASSAGE, len(texte))
        if fin < len(texte):  # on coupe sur un espace
            espace = texte.rfind(" ", pos + config.TAILLE_PASSAGE // 2, fin)
            fin = espace if espace > 0 else fin
        passages.append(Passage(f"{cis}#{n}", cis, nom, rubrique_de(pos), texte[pos:fin].strip()))
        n += 1
        if fin >= len(texte):
            break
        pos = max(fin - config.CHEVAUCHEMENT, pos + 1)
    return passages


def tous_les_passages() -> list[Passage]:
    passages = []
    for f in sorted(config.NOTICES.glob("*.txt")):
        passages += decouper(*lire_notice(f))
    return passages


# --------------------------------------------------------------------------
# 2. BM25 écrit à la main
# --------------------------------------------------------------------------

MOTS_VIDES = set("""le la les un une des de du d l à au aux et ou en dans par pour sur avec
sans ce cet cette ces se sa son ses vos votre vous je j me m ma mon mes il elle ils elles on
nous ne pas plus que qui quoi est sont être a ai avez peut puis y est-ce quel quelle quels
quelles combien comment""".split())


def mots(texte: str) -> list[str]:
    """Minuscules, sans accents, sans mots vides."""
    t = unicodedata.normalize("NFKD", texte.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return [m for m in re.findall(r"[a-z0-9]+", t) if m not in MOTS_VIDES]


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(mots(d)) for d in documents]
        self.longueurs = [sum(d.values()) for d in self.docs]
        self.longueur_moy = sum(self.longueurs) / len(self.docs)
        nb_docs_avec = Counter(m for d in self.docs for m in d)
        n = len(self.docs)
        self.idf = {m: math.log(1 + (n - df + 0.5) / (df + 0.5)) for m, df in nb_docs_avec.items()}

    def scores(self, requete: str) -> np.ndarray:
        s = np.zeros(len(self.docs))
        for m in set(mots(requete)):
            if m not in self.idf:
                continue
            for i, d in enumerate(self.docs):
                f = d.get(m)
                if f:
                    norm = 1 - self.b + self.b * self.longueurs[i] / self.longueur_moy
                    s[i] += self.idf[m] * f * (self.k1 + 1) / (f + self.k1 * norm)
        return s


# --------------------------------------------------------------------------
# 3. Index (BM25 + embeddings en cache) et recherche hybride
# --------------------------------------------------------------------------

def rrf(classements: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion : score = somme de 1 / (k + rang)."""
    score = Counter()
    for classement in classements:
        for rang, i in enumerate(classement):
            score[i] += 1 / (k + rang + 1)
    return [i for i, _ in score.most_common()]


class Index:
    def __init__(self):
        self.passages = tous_les_passages()
        textes = [p.pour_prompt() for p in self.passages]
        self.bm25 = BM25(textes)
        self.vecteurs = self._embeddings(textes)
        self.tokens = 0  # tokens consommés par les requêtes (embeddings)

    def _embeddings(self, textes):
        config.INDEX.mkdir(parents=True, exist_ok=True)
        empreinte = hashlib.md5(("".join(textes) + str(config.FAUX_LLM)).encode()).hexdigest()[:12]
        fichier = config.INDEX / f"embeddings_{empreinte}.npy"
        if fichier.exists():
            return np.load(fichier)
        print(f"Calcul des embeddings de {len(textes)} passages (une seule fois)...")
        v, _ = llm.embed(textes)
        np.save(fichier, v)
        return v

    def candidats(self, requete: str, n: int = config.K_CANDIDATS) -> list[int]:
        """BM25 + embeddings, fusionnés par RRF."""
        par_bm25 = list(np.argsort(-self.bm25.scores(requete))[:n])
        q, tokens = llm.embed([requete])
        self.tokens += tokens
        par_sens = list(np.argsort(-(self.vecteurs @ q[0]))[:n])
        return rrf([par_bm25, par_sens])[:n]

    def rechercher(self, requete: str, k: int = config.K, rerank: bool = False) -> list[Passage]:
        ids = self.candidats(requete)
        if rerank:
            ids = self.reranker(requete, ids, k)
        return [self.passages[i] for i in ids[:k]]

    def reranker(self, requete: str, ids: list[int], k: int) -> list[int]:
        """Niveau 3 : le LLM relit les 20 candidats et garde les k plus utiles."""
        liste = "\n\n".join(
            f"[{n + 1}] {self.passages[i].pour_prompt()[:600]}" for n, i in enumerate(ids))
        rep = llm.chat([
            {"role": "system", "content":
                "Tu classes des passages candidats de notices de médicaments. Réponds en JSON "
                f'{{"ids": [...]}} avec les numéros des {k} passages les plus utiles pour '
                "répondre à la question, du plus utile au moins utile."},
            {"role": "user", "content": f"Question : {requete}\n\nPassages candidats :\n{liste}"},
        ], format_json=True)
        self.tokens += rep["tokens"]
        try:
            choisis = [ids[n - 1] for n in llm.lire_json(rep["message"]["content"])["ids"]
                       if 1 <= n <= len(ids)]
        except (ValueError, KeyError, TypeError):
            choisis = []
        reste = [i for i in ids if i not in choisis]
        return (choisis + reste)[:k]


_index = None


def index() -> Index:
    """Index chargé une seule fois par exécution."""
    global _index
    if _index is None:
        _index = Index()
    return _index
