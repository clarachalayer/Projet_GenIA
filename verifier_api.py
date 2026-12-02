"""
Vérifie la clé Gemini : liste les modèles accessibles, puis teste un appel de chat
et un appel d'embeddings avec les modèles de config.py.

Utilisation :  python verifier_api.py
"""

import requests

import config
import llm

r = requests.get(f"{config.URL_API}/models",
                 headers={"Authorization": f"Bearer {config.cle_api()}"}, timeout=60)
print("Liste des modèles :", r.status_code)
if r.status_code == 200:
    noms = sorted(m["id"].replace("models/", "") for m in r.json()["data"])
    print("  ", ", ".join(n for n in noms if "gemini" in n or "embedding" in n))
else:
    print(r.text[:300])

for nom, test in [
    (f"chat ({config.MODELE_CHAT})",
     lambda: llm.chat([{"role": "user", "content": "Réponds juste : OK"}])["message"]["content"]),
    (f"juge ({config.MODELE_JUGE})",
     lambda: llm.chat([{"role": "user", "content": "Réponds juste : OK"}],
                      modele=config.MODELE_JUGE)["message"]["content"]),
    (f"embeddings ({config.MODELE_EMBED})",
     lambda: f"vecteur de taille {llm.embed(['test'])[0].shape[1]}"),
]:
    try:
        print(f"Test {nom} : {test()}")
    except Exception as e:  # on affiche l'erreur sans arrêter le script
        print(f"Test {nom} : ÉCHEC -> {e}")
