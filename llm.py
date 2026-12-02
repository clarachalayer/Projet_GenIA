"""
Appels à l'API Gemini (chat et embeddings), avec mesure des tokens et du temps.

On passe par l'interface compatible OpenAI de Gemini, avec de simples requêtes HTTP
(pas de SDK), pour voir exactement ce qui est envoyé.
"""

from __future__ import annotations

import hashlib
import json
import re
import time

import numpy as np
import requests

import config

_dernier_appel = 0.0


def _attendre_debit():
    """L'offre gratuite limite le nombre de requêtes par minute : on espace les appels."""
    global _dernier_appel
    attente = config.PAUSE_ENTRE_APPELS - (time.time() - _dernier_appel)
    if attente > 0:
        time.sleep(attente)
    _dernier_appel = time.time()


def _post(chemin: str, corps: dict) -> dict:
    for tentative in range(10):
        _attendre_debit()
        try:
            r = requests.post(
                f"{config.URL_API}/{chemin}",
                headers={"Authorization": f"Bearer {config.cle_api()}"},
                json=corps,
                timeout=90,
            )
        except requests.exceptions.RequestException as e:  # coupure réseau, délai dépassé
            pause = min(60, 5 * 2 ** tentative)
            print(f"   (réseau : {type(e).__name__}, nouvel essai dans {pause} s)")
            time.sleep(pause)
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429 and "per day" in r.text.lower():
            raise SystemExit(
                "Quota GRATUIT DU JOUR épuisé pour ce modèle. Les réponses déjà obtenues sont "
                "enregistrées dans runs/. Relance demain, ou change de modèle dans config.py.")
        if r.status_code in (429, 500, 502, 503, 504):  # trop de requêtes / panne : on réessaie
            pause = min(60, 5 * 2 ** tentative)
            print(f"   (API {r.status_code}, nouvel essai dans {pause} s)")
            time.sleep(pause)
            continue
        raise RuntimeError(f"Erreur API {r.status_code} : {r.text[:400]}")
    raise RuntimeError("API indisponible après plusieurs tentatives")


def chat(messages: list, outils: list | None = None, modele: str = config.MODELE_CHAT,
         format_json: bool = False) -> dict:
    """
    Envoie une conversation au LLM.
    Renvoie {"message": dict, "tokens": int, "latence": float}.
    format_json est seulement une indication : la réponse se lit avec lire_json().
    """
    if config.FAUX_LLM:
        return _faux_chat(messages, outils, format_json)

    corps = {"model": modele, "messages": messages, "temperature": config.TEMPERATURE}
    if config.REFLEXION:
        corps["reasoning_effort"] = config.REFLEXION
    if outils:
        corps["tools"] = outils
        corps["tool_choice"] = "auto"

    debut = time.time()
    rep = _post("chat/completions", corps)
    message = rep["choices"][0]["message"]
    message["content"] = message.get("content") or ""
    return {
        "message": message,
        "tokens": (rep.get("usage") or {}).get("total_tokens", 0),
        "latence": time.time() - debut,
    }


def lire_json(texte: str) -> dict:
    """Extrait le premier objet JSON d'une réponse (même entourée de ```json ... ```)."""
    m = re.search(r"\{.*\}", texte or "", re.S)
    if not m:
        raise ValueError("pas de JSON dans la réponse")
    return json.loads(m.group(0))


def embed(textes: list[str]) -> tuple[np.ndarray, int]:
    """Vecteurs normalisés (un par texte) + nombre de tokens consommés."""
    if config.FAUX_LLM:
        return _faux_embed(textes), 0

    vecteurs, tokens = [], 0
    for i in range(0, len(textes), 50):  # par paquets de 50
        rep = _post("embeddings", {"model": config.MODELE_EMBED, "input": textes[i:i + 50]})
        vecteurs += [d["embedding"] for d in sorted(rep["data"], key=lambda d: d.get("index", 0))]
        tokens += (rep.get("usage") or {}).get("total_tokens", 0)
        if len(textes) > 50:
            print(f"   embeddings : {min(i + 50, len(textes))}/{len(textes)}")
    v = np.array(vecteurs, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True), tokens


# ---------------------------------------------------------------------------
# Faux LLM : sert UNIQUEMENT à tester le code sans clé ni réseau (FAUX_LLM=1).
# ---------------------------------------------------------------------------

def _faux_chat(messages, outils, format_json):
    texte_user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
    if format_json:  # juge ou reranking
        if "passages candidats" in messages[0]["content"]:
            contenu = '```json\n{"ids": [1, 2, 3, 4, 5]}\n```'
        else:
            contenu = json.dumps({"correct": True, "abstention": False, "justification": "test"})
        message = {"role": "assistant", "content": contenu}
    elif outils and not any(m["role"] == "tool" for m in messages):
        nom = "ajouter_liste_pharmacie" if "ajoute" in texte_user.lower() else "rechercher_notices"
        args = {"nom": "SMECTA", "confirme": False} if nom.startswith("ajouter") else {"requete": texte_user}
        message = {"role": "assistant", "content": "", "tool_calls": [{
            "id": "abc123xyz", "type": "function",
            "function": {"name": nom, "arguments": json.dumps(args)}}]}
    else:
        message = {"role": "assistant", "content": "Réponse factice [P1]."}
    return {"message": message, "tokens": 100, "latence": 0.01}


def _faux_embed(textes):
    v = np.zeros((len(textes), 256), dtype=np.float32)
    for i, t in enumerate(textes):
        for mot in t.lower().split():
            v[i, int(hashlib.md5(mot.encode()).hexdigest(), 16) % 256] += 1
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
