"""
Diagnostic : essaie plusieurs modèles Gemini avec une toute petite question
et affiche lesquels répondent en ce moment (et en combien de temps).

Utilisation :  python tester_modeles.py
"""

import time

import requests

import config

MODELES = ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash",
           "gemini-3.1-flash-lite", "gemini-flash-latest", "gemini-flash-lite-latest",
           "gemini-2.5-flash-lite"]

for modele in MODELES:
    for effort in ("low", None):
        corps = {"model": modele, "temperature": 0,
                 "messages": [{"role": "user", "content": "Réponds juste : OK"}]}
        if effort:
            corps["reasoning_effort"] = effort
        debut = time.time()
        try:
            r = requests.post(f"{config.URL_API}/chat/completions", json=corps, timeout=45,
                              headers={"Authorization": f"Bearer {config.cle_api()}"})
            texte = (r.json()["choices"][0]["message"].get("content") or "")[:20] \
                if r.status_code == 200 else r.text[:160].replace("\n", " ")
            etat = r.status_code
        except requests.exceptions.RequestException as e:
            etat, texte = "réseau", type(e).__name__
        print(f"{modele:26s} effort={str(effort):5s} -> {etat}  {time.time() - debut:5.1f}s  {texte}")
        time.sleep(4)
