# Assistant Notices Médicaments — un système génératif qui se mesure

Projet IA Générative (Data&IA App), parcours **Texte**. Un assistant répond aux questions
sur 30 médicaments courants à partir de leurs notices officielles, en quatre niveaux,
tous mesurés avec le même jeu de test de 40 cas.

| Niveau | Fichier | Ce qui change |
| --- | --- | --- |
| 0 | `niveau0.py` | LLM seul (référence) |
| 1 | `niveau1.py` | RAG : BM25 maison + embeddings, fusion RRF, 5 passages cités |
| 2 | `niveau2.py` | Agent : 4 outils, confirmation avant l'action irréversible |
| 3 | `niveau3.py` | Agent du niveau 2 + reranking des 20 candidats par le LLM |

## Installation

```bash
pip install -r requirements.txt
```

Crée un fichier `.env` à la racine (il n'est jamais envoyé sur GitHub) :

```
GEMINI_API_KEY=ta_cle
```

La clé se crée gratuitement sur https://aistudio.google.com/apikey (offre gratuite, sans carte).

## Tout relancer

```bash
python run.py --niveau 0
python run.py --niveau 1
python run.py --niveau 2 --essais-multi 3
python run.py --niveau 3 --essais-multi 3
python eval.py
```

- `runs/niveauN_<date>.csv` : chaque réponse, ses passages, le verdict du juge.
- `results.csv` : une ligne par essai (date, graine, modèle, scores).
- `--essais-multi 3` répète 3 fois les 10 cas multi-étapes pour mesurer pass^3
  (un cas ne compte que s'il est réussi aux 3 essais) ; les autres scores portent sur l'essai 1.
- `eval.py` recalcule tous les chiffres du rapport à partir de `runs/`, sans appeler le LLM,
  et écrit `tableau_resultats.md` et `erreurs_niveauN.md`.

Pour tester sur quelques cas : `python run.py --niveau 1 --ids N01,S01`.
Pour tester le code sans clé ni réseau : `FAUX_LLM=1 python run.py --niveau 0` (réponses factices).

## Fichiers

| Fichier | Rôle |
| --- | --- |
| `questions.csv` | jeu de test : 20 cas dans les notices, 10 multi-étapes, 5 sans réponse, 5 ambigus (écrit le 01/12/2026, avant le niveau 1) |
| `config.py` | modèles, graine, tailles des passages, k |
| `llm.py` | appels HTTP à l'API Gemini (interface compatible OpenAI), mesure des tokens et de la latence |
| `recherche.py` | découpage, **BM25 et RRF écrits sans framework**, embeddings, reranking |
| `outils.py` | outils de l'agent et garde-fou de confirmation |
| `juge.py` | verdict automatique (LLM juge) enregistré dans `runs/` |
| `load_data.py`, `choisir_medicaments.py`, `telecharger_notices.py` | préparation des données |
| `verifier_api.py`, `tester_modeles.py` | diagnostic de la clé API et des modèles disponibles (choix du modèle, voir rapport) |
| `runs/essais_gemini-3.8/` | premiers essais avec `gemini-3.8-flash`, abandonné car saturé (erreurs 503) ; non utilisés dans les résultats |
| `tableau_resultats.md`, `erreurs_niveauN.md` | sorties de `eval.py` |

## Données

Base de données publique des médicaments (ANSM, HAS, UNCAM),
https://base-donnees-publique.medicaments.gouv.fr, fichiers du 20/11/2026 (présentations : 30/11/2026).
Réutilisation libre sous réserve de ne pas altérer les données et de citer la source et la date.
Aucune donnée personnelle.

## Coût

Modèles Gemini (`config.py`) via l'offre gratuite de Google AI Studio : 0 €.
L'offre gratuite limite le nombre de requêtes par minute et par jour : `PAUSE_ENTRE_APPELS`
espace les appels, et chaque réponse est enregistrée au fur et à mesure dans `runs/`.
Les tokens et la latence de chaque demande sont mesurés dans `runs/` et `results.csv`.
