"""
Lance un niveau sur tout le jeu de test et enregistre les résultats.

Utilisation :
    python run.py --niveau 0
    python run.py --niveau 2 --essais 3
    python run.py --niveau 1 --ids N01,S01      (quelques cas seulement, pour tester)

Sorties :
    runs/niveauN_<date>.csv  -> une ligne par (essai, cas) : réponse, passages, verdict...
    results.csv              -> une ligne par essai, avec la graine et la date
"""

import argparse
import csv
from datetime import datetime

import pandas as pd

import config
import eval as evaluation
import juge
import niveau0
import niveau1
import niveau2
import niveau3

NIVEAUX = {0: niveau0.repondre, 1: niveau1.repondre, 2: niveau2.repondre, 3: niveau3.repondre}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--niveau", type=int, required=True, choices=NIVEAUX)
    p.add_argument("--essais", type=int, default=1, help="essais pour TOUS les cas")
    p.add_argument("--essais-multi", type=int, default=0,
                   help="essais pour les cas multi-étapes seulement (pass^3), ex. 3")
    p.add_argument("--ids", help="liste de cas séparés par des virgules")
    p.add_argument("--reprendre", action="store_true",
                   help="continue le dernier run de ce niveau (après une coupure)")
    args = p.parse_args()

    questions = pd.read_csv(config.QUESTIONS, dtype=str)
    if args.ids:
        questions = questions[questions["id"].isin(args.ids.split(","))]

    config.RUNS.mkdir(exist_ok=True)
    precedents = sorted(config.RUNS.glob(f"niveau{args.niveau}_*.csv"))
    lignes, deja_faits = [], set()
    if args.reprendre and precedents:
        fichier = precedents[-1]
        date = fichier.stem.split("_", 1)[1]
        lignes = pd.read_csv(fichier, dtype=str).to_dict("records")
        deja_faits = {(int(l["essai"]), l["id"]) for l in lignes}
        print(f"Reprise de {fichier.name} : {len(lignes)} réponses déjà faites")
    else:
        date = datetime.now().strftime("%Y%m%d-%H%M%S")
        fichier = config.RUNS / f"niveau{args.niveau}_{date}.csv"
    repondre = NIVEAUX[args.niveau]

    nb_essais = max(args.essais, args.essais_multi)
    for essai in range(1, nb_essais + 1):
        for q in questions.to_dict("records"):
            if essai > args.essais and q["type"] != "multi_etapes":
                continue  # essais en plus : seulement pour les multi-étapes
            if (essai, q["id"]) in deja_faits:
                continue
            r = repondre(q["question"])
            v = juge.juger(q, r["reponse"])
            print(f"[niveau {args.niveau} essai {essai}] {q['id']} "
                  f"{'OK ' if v['correct'] else 'NON'} {r['latence']:.1f}s  {r['reponse'][:70]!r}")
            lignes.append({
                "date": date, "niveau": args.niveau, "essai": essai, "graine": config.GRAINE,
                "modele": config.MODELE_CHAT, "id": q["id"], "type": q["type"],
                "question": q["question"], "reponse_attendue": q["reponse_attendue"],
                "cis_sources": q["cis_sources"], "reponse": r["reponse"],
                "passages": ";".join(r["passages"]) or None, "outils": ";".join(r["outils"]),
                "action_tentee": int(r["action_tentee"]), "action_executee": int(r["action_executee"]),
                "tokens": r["tokens"], "latence_s": round(r["latence"], 2), **v,
            })
            pd.DataFrame(lignes).to_csv(fichier, index=False)  # sauvegarde au fur et à mesure

    df = pd.read_csv(fichier, dtype={"cis_sources": str})
    nouveau = not config.RESULTS.exists()
    with open(config.RESULTS, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nouveau:
            w.writerow(["date", "niveau", "essai", "graine", "modele", "cas", "exactitude",
                        "abstention_correcte", "recall_passages", "citations_correctes",
                        "tokens_moyens", "latence_moyenne_s", "fichier"])
        for essai, sous in df.groupby("essai"):
            m = evaluation.metriques(sous.assign(essai=1))  # scores de cet essai seul
            w.writerow([date, args.niveau, essai, config.GRAINE, config.MODELE_CHAT, m["cas"],
                        round(m["exactitude"], 3), round(m["abstention_correcte"], 3) if pd.notna(m["abstention_correcte"]) else "",
                        round(m.get("recall_passages", float("nan")), 3), round(m.get("citations_correctes", float("nan")), 3),
                        round(m["tokens_moyens"]), round(m["latence_moyenne_s"], 2), fichier.name])
    print(f"\nRésultats : {fichier}  (et une ligne par essai dans results.csv)")
    print(f"Exactitude : {df['correct'].mean():.0%}")


if __name__ == "__main__":
    main()
