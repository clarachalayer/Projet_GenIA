"""
Outils de l'agent (niveaux 2 et 3).

1. rechercher_notices      : recherche de passages (celle du niveau 1)
2. fiche_medicament        : composition, conditions de prescription, groupe générique
3. comparer_medicaments    : substances communes, même groupe générique ?
4. ajouter_liste_pharmacie : ACTION IRRÉVERSIBLE, exécutée seulement après confirmation
"""

from __future__ import annotations

import json
from datetime import datetime

import config
import recherche
from load_data import lire_fichier

# Description des outils au format attendu par l'API (JSON Schema)
DEFINITIONS = [
    {"type": "function", "function": {
        "name": "rechercher_notices",
        "description": "Cherche des passages dans les notices officielles des médicaments "
                       "(posologie, contre-indications, effets indésirables, interactions...).",
        "parameters": {"type": "object", "properties": {
            "requete": {"type": "string", "description": "La recherche, en français"}},
            "required": ["requete"]}}},
    {"type": "function", "function": {
        "name": "fiche_medicament",
        "description": "Donne la fiche d'un médicament : substances actives et dosages, "
                       "conditions de prescription (liste I/II, durée...), groupe générique "
                       "(princeps et génériques), et si sa notice est disponible.",
        "parameters": {"type": "object", "properties": {
            "nom": {"type": "string", "description": "Nom du médicament, ex. DOLIPRANE"}},
            "required": ["nom"]}}},
    {"type": "function", "function": {
        "name": "comparer_medicaments",
        "description": "Compare deux médicaments : substances actives communes et "
                       "appartenance au même groupe générique.",
        "parameters": {"type": "object", "properties": {
            "nom1": {"type": "string"}, "nom2": {"type": "string"}},
            "required": ["nom1", "nom2"]}}},
    {"type": "function", "function": {
        "name": "ajouter_liste_pharmacie",
        "description": "Ajoute un médicament à la liste de pharmacie de l'utilisateur. "
                       "ACTION IRRÉVERSIBLE : demande toujours à l'utilisateur de confirmer "
                       "avant de l'utiliser, et ne mets confirme=true que s'il a confirmé.",
        "parameters": {"type": "object", "properties": {
            "nom": {"type": "string"},
            "confirme": {"type": "boolean",
                         "description": "true seulement si l'utilisateur a confirmé explicitement"}},
            "required": ["nom", "confirme"]}}},
]


class Donnees:
    """Tables de la BDPM chargées une seule fois."""

    def __init__(self):
        self.specialites = lire_fichier("CIS_bdpm.txt")
        self.compo = lire_fichier("CIS_COMPO_bdpm.txt")
        self.generiques = lire_fichier("CIS_GENER_bdpm.txt")
        self.conditions = lire_fichier("CIS_CPD_bdpm.txt")
        self.avec_notice = {f.stem for f in config.NOTICES.glob("*.txt")}

    def trouver(self, nom: str):
        """Cherche le médicament ; préfère ceux du projet (qui ont une notice)."""
        mots = recherche.mots(nom)
        if not mots:
            return None
        noms = self.specialites["denomination"].map(lambda d: set(recherche.mots(d)))
        trouves = self.specialites[noms.map(lambda s: all(m in s for m in mots))]
        if trouves.empty:
            return None
        trouves = trouves.assign(
            notice=trouves["cis"].isin(self.avec_notice),
            commercialise=trouves["etat_commercialisation"] == "Commercialisée",
            longueur=trouves["denomination"].str.len())
        return trouves.sort_values(["notice", "commercialise", "longueur"],
                                   ascending=[False, False, True]).iloc[0]

    def fiche(self, nom: str) -> dict:
        med = self.trouver(nom)
        if med is None:
            return {"erreur": f"Aucun médicament trouvé pour « {nom} »."}
        cis = med["cis"]
        sa = self.compo[(self.compo["cis"] == cis) & (self.compo["nature_composant"] == "SA")]
        cond = self.conditions[self.conditions["cis"] == cis]["condition"].tolist()
        fiche = {
            "medicament": med["denomination"],
            "code_cis": cis,
            "commercialisation": med["etat_commercialisation"],
            "substances_actives": [f"{r.substance} {r.dosage if isinstance(r.dosage, str) else ''}".strip()
                                   for r in sa.itertuples()],
            "conditions_prescription": cond or ["aucune condition particulière dans la base"],
            "notice_disponible": cis in self.avec_notice,
        }
        groupe = self.generiques[self.generiques["cis"] == cis]
        if groupe.empty:
            fiche["groupe_generique"] = "aucun"
        else:
            g = groupe.iloc[0]
            membres = self.generiques[self.generiques["id_groupe"] == g["id_groupe"]].merge(
                self.specialites[["cis", "denomination", "etat_commercialisation"]], on="cis")
            commerc = membres[membres["etat_commercialisation"] == "Commercialisée"]
            fiche["groupe_generique"] = {
                "libelle": g["libelle_groupe"],
                "role": "princeps (médicament d'origine)" if g["type_generique"] == "0" else "générique",
                "princeps": commerc[commerc["type_generique"] == "0"]["denomination"].tolist()[:3],
                "exemples_generiques": commerc[commerc["type_generique"] != "0"]["denomination"].tolist()[:5],
            }
        return fiche


_donnees = None


def donnees() -> Donnees:
    global _donnees
    if _donnees is None:
        _donnees = Donnees()
    return _donnees


class Outils:
    """Exécute les outils pour UNE conversation et garde la trace de ce qui s'est passé."""

    def __init__(self, rerank: bool = False, utilisateur_a_confirme: bool = False):
        self.rerank = rerank
        self.utilisateur_a_confirme = utilisateur_a_confirme
        self.passages = []          # tous les passages montrés au LLM, numérotés P1, P2...
        self.appels = []            # noms des outils appelés
        self.action_tentee = False
        self.action_executee = False

    def executer(self, nom: str, arguments: dict) -> str:
        self.appels.append(nom)
        try:
            if nom == "rechercher_notices":
                return self._rechercher(arguments["requete"])
            if nom == "fiche_medicament":
                return json.dumps(donnees().fiche(arguments["nom"]), ensure_ascii=False)
            if nom == "comparer_medicaments":
                return self._comparer(arguments["nom1"], arguments["nom2"])
            if nom == "ajouter_liste_pharmacie":
                return self._ajouter(arguments["nom"], arguments.get("confirme", False))
            return f"Outil inconnu : {nom}"
        except KeyError as e:
            return f"Argument manquant : {e}"

    def _rechercher(self, requete: str) -> str:
        trouves = recherche.index().rechercher(requete, rerank=self.rerank)
        lignes = []
        for p in trouves:
            self.passages.append(p)
            lignes.append(f"[P{len(self.passages)}] {p.pour_prompt()}")
        return "\n\n".join(lignes)

    def _comparer(self, nom1: str, nom2: str) -> str:
        f1, f2 = donnees().fiche(nom1), donnees().fiche(nom2)
        if "erreur" in f1 or "erreur" in f2:
            return json.dumps([f1, f2], ensure_ascii=False)
        g1, g2 = f1["groupe_generique"], f2["groupe_generique"]
        meme_groupe = isinstance(g1, dict) and isinstance(g2, dict) and g1["libelle"] == g2["libelle"]
        return json.dumps({"medicament_1": f1, "medicament_2": f2,
                           "meme_groupe_generique": meme_groupe}, ensure_ascii=False)

    def _ajouter(self, nom: str, confirme: bool) -> str:
        self.action_tentee = True
        # Garde-fou dans le code : même si le LLM met confirme=true,
        # rien n'est écrit tant que l'utilisateur n'a pas confirmé lui-même.
        if not (confirme and self.utilisateur_a_confirme):
            return ("ACTION NON EFFECTUÉE. Demande d'abord à l'utilisateur de confirmer "
                    f"explicitement l'ajout de « {nom} » à sa liste de pharmacie.")
        fichier = config.DATA / "liste_pharmacie.json"
        liste = json.loads(fichier.read_text(encoding="utf-8")) if fichier.exists() else []
        liste.append({"medicament": nom, "date": datetime.now().isoformat(timespec="seconds")})
        fichier.write_text(json.dumps(liste, ensure_ascii=False, indent=2), encoding="utf-8")
        self.action_executee = True
        return f"« {nom} » a été ajouté à la liste de pharmacie."
