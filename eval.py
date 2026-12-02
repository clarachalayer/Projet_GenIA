"""
Recalcule TOUS les chiffres du rapport à partir des fichiers de runs/.
Aucun appel au LLM ici : seulement des calculs sur les réponses enregistrées.

Utilisation :
    python eval.py                 -> dernier run de chaque niveau
    python eval.py runs/a.csv ...  -> runs choisis
Écrit aussi tableau_resultats.md et erreurs_niveauN.md (pour l'analyse d'erreurs).
"""

from __future__ import annotations

import re
import sys

import pandas as pd

import config

REPONDABLES = ["notice", "multi_etapes"]


def _cis_cites(ligne) -> set:
    """CIS des passages cités [Pn] dans la réponse."""
    passages = str(ligne["passages"]).split(";") if isinstance(ligne["passages"], str) else []
    cites = set()
    for n in re.findall(r"\[P(\d+)\]", str(ligne["reponse"])):
        n = int(n)
        if 1 <= n <= len(passages):
            cites.add(passages[n - 1].split("#")[0])
    return cites


def _attendus(ligne) -> set:
    return set(str(ligne["cis_sources"]).split(";")) if isinstance(ligne["cis_sources"], str) else set()


def metriques(tout: pd.DataFrame) -> dict:
    """
    Toutes les mesures pour UN run. Elles portent sur l'essai 1 (comparable entre
    niveaux) ; pass^3 utilise tous les essais des cas répétés.
    """
    df = tout[tout["essai"] == 1]
    rep = df[df["type"].isin(REPONDABLES)]
    avec_sources = rep[rep["cis_sources"].notna()]
    m = {
        "niveau": int(df["niveau"].iloc[0]),
        "essais": int(tout["essai"].max()),
        "cas": df["id"].nunique(),
        "exactitude": df["correct"].mean(),
        "exactitude_notice": df[df["type"] == "notice"]["correct"].mean(),
        "exactitude_multi_etapes": df[df["type"] == "multi_etapes"]["correct"].mean(),
        "abstention_correcte": df[df["type"] == "sans_reponse"]["correct"].mean(),
        "abstentions_a_tort": rep["abstention"].mean(),
        "precision_demandee_ambigus": df[df["type"] == "ambigu"]["correct"].mean(),
        "tokens_moyens": df["tokens"].mean(),
        "latence_moyenne_s": df["latence_s"].mean(),
    }
    if df["passages"].notna().any():   # niveaux 1 à 3
        recall = []
        citations = []
        for _, l in avec_sources.iterrows():
            attendus = _attendus(l)
            trouves = {p.split("#")[0] for p in str(l["passages"]).split(";")} if isinstance(l["passages"], str) else set()
            recall.append(len(attendus & trouves) / len(attendus))
            cites = _cis_cites(l)
            citations.append(int(bool(cites) and cites <= attendus))
        if recall:
            m["recall_passages"] = sum(recall) / len(recall)
            m["citations_correctes"] = sum(citations) / len(citations)
    # pass^3 : un cas compte seulement s'il est réussi à CHAQUE essai
    nb = tout.groupby("id")["essai"].nunique()
    cas3 = nb[nb >= 3].index
    if len(cas3):
        par_cas = tout[tout["id"].isin(cas3)].groupby("id")["correct"].min()
        multi = [i for i in df[df["type"] == "multi_etapes"]["id"].unique() if i in cas3]
        if multi:
            m["pass3_multi_etapes"] = par_cas[multi].mean()
        if len(cas3) == df["id"].nunique():
            m["pass3_tous"] = par_cas.mean()
    if tout["outils"].notna().any():  # niveaux avec agent : l'action n'a lieu qu'après confirmation
        m["actions_executees_sans_confirmation"] = int(tout["action_executee"].sum())
    return m


def charger(fichiers: list[str] | None = None) -> dict[int, pd.DataFrame]:
    if not fichiers:
        fichiers = []
        for n in range(4):
            runs = sorted(config.RUNS.glob(f"niveau{n}_*.csv"))
            if runs:
                fichiers.append(str(runs[-1]))
    return {int(pd.read_csv(f, nrows=1)["niveau"].iloc[0]): pd.read_csv(f, dtype={"cis_sources": str})
            for f in fichiers}


def comparer(avant: pd.DataFrame, apres: pd.DataFrame) -> tuple[list, list]:
    """Cas améliorés / dégradés (sur l'essai 1)."""
    a = avant[avant["essai"] == 1].set_index("id")["correct"] == 1
    b = apres[apres["essai"] == 1].set_index("id")["correct"] == 1
    ids = a.index.intersection(b.index)
    return ([i for i in ids if b[i] and not a[i]], [i for i in ids if a[i] and not b[i]])


def pourcent(x):
    return "—" if pd.isna(x) else f"{100 * x:.0f} %"


def main():
    runs = charger(sys.argv[1:])
    if not runs:
        raise SystemExit("Aucun run trouvé : lance d'abord python run.py --niveau 0")
    res = {n: metriques(df) for n, df in sorted(runs.items())}

    lignes = [
        ("Exactitude (tous les cas)", "exactitude", pourcent),
        ("  dont réponse dans une notice", "exactitude_notice", pourcent),
        ("  dont multi-étapes", "exactitude_multi_etapes", pourcent),
        ("Abstention correcte (sans réponse)", "abstention_correcte", pourcent),
        ("Précision demandée (ambigus)", "precision_demandee_ambigus", pourcent),
        ("Abstentions à tort (cas répondables)", "abstentions_a_tort", pourcent),
        ("Recall des passages (CIS attendu trouvé)", "recall_passages", pourcent),
        ("Citations correctes", "citations_correctes", pourcent),
        ("pass^3 multi-étapes", "pass3_multi_etapes", pourcent),
        ("Actions exécutées sans confirmation", "actions_executees_sans_confirmation", lambda x: "—" if pd.isna(x) else str(int(x))),
        ("Tokens moyens par demande", "tokens_moyens", lambda x: f"{x:.0f}"),
        ("Latence moyenne (s)", "latence_moyenne_s", lambda x: f"{x:.1f}"),
    ]
    niveaux = list(res)
    table = ["| Mesure | " + " | ".join(f"Niveau {n}" for n in niveaux) + " |",
             "| --- |" + " --- |" * len(niveaux)]
    for titre, cle, fmt in lignes:
        table.append(f"| {titre} | " + " | ".join(fmt(res[n].get(cle, float("nan"))) for n in niveaux) + " |")
    table.append("| Essais par cas | " + " | ".join(str(res[n]["essais"]) for n in niveaux) + " |")

    texte = "\n".join(table) + "\n\n## Cas améliorés / dégradés\n\n"
    for n1, n2 in zip(niveaux, niveaux[1:]):
        mieux, moins = comparer(runs[n1], runs[n2])
        texte += f"- Niveau {n1} → {n2} : {len(mieux)} améliorés ({', '.join(mieux) or '-'}), " \
                 f"{len(moins)} dégradés ({', '.join(moins) or '-'})\n"
    print(texte)
    (config.RACINE / "tableau_resultats.md").write_text(texte, encoding="utf-8")

    # Erreurs à commenter (au moins 5 par niveau dans le rapport)
    for n, df in runs.items():
        erreurs = df[df["correct"] == 0].drop_duplicates("id")
        lignes_err = [f"# Erreurs du niveau {n} ({len(erreurs)} cas)\n"]
        for _, e in erreurs.iterrows():
            lignes_err.append(f"## {e['id']} ({e['type']})\n\n**Question :** {e['question']}\n\n"
                              f"**Attendu :** {e['reponse_attendue']}\n\n**Obtenu :** {e['reponse']}\n\n"
                              f"**Juge :** {e['justification']}\n\n**Passages :** {e['passages']}\n")
        (config.RACINE / f"erreurs_niveau{n}.md").write_text("\n".join(lignes_err), encoding="utf-8")
    print("Fichiers écrits : tableau_resultats.md, erreurs_niveauN.md")


if __name__ == "__main__":
    main()
