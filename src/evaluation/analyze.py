"""Étape 3 : compare les notes avec et sans filtre. Écrit evaluation/results.json.

python -m src.evaluation.analyze
"""

import json

import numpy as np
from scipy.stats import wilcoxon

from src.evaluation.generate_answers import ANSWERS, FOLDER, read_jsonl

CRITERIA = ("faithfulness", "usefulness")
EMPTY = {"faithfulness": 5, "usefulness": 1, "supported_share": 1.0}


def load_scores(judge, answers):
    """Notes par (question, version). Sans aucun chunk, le système refuse de répondre avec un message
    fixe : la grille s'applique directement (fidélité 5, utilité 1), sans passer par le juge."""
    scores = {(r["id"], r["system"]): {c: r[c] for c in EMPTY if c in r} for r in read_jsonl(FOLDER / f"scores_{judge}.jsonl")}
    for row in answers:
        if not row["chunks"]:
            scores[row["id"], row["system"]] = EMPTY
    return scores


def compare(scores, ids, criterion):
    """Comparaison appariée : chaque question est comparée à elle-même."""
    without = np.array([scores[i, "sans_filtre"][criterion] for i in ids], dtype=float)
    with_filter = np.array([scores[i, "avec_filtre"][criterion] for i in ids], dtype=float)
    gap = with_filter - without
    draws = np.random.default_rng(42).choice(gap, size=(10000, len(gap))).mean(axis=1)
    return {
        "n": len(ids), "sans_filtre": without.mean(), "avec_filtre": with_filter.mean(), "ecart": gap.mean(),
        "ic95": np.percentile(draws, [2.5, 97.5]).tolist(),
        "filtre_meilleur": int((gap > 0).sum()), "egalite": int((gap == 0).sum()), "filtre_moins_bon": int((gap < 0).sum()),
        "wilcoxon_p": float(wilcoxon(gap).pvalue) if gap.any() else 1.0,
    }


def main():
    answers = read_jsonl(ANSWERS)
    ids = sorted({row["id"] for row in answers})
    empty = sorted({row["id"] for row in answers if not row["chunks"]})
    groups = {"toutes": ids, "articles": [i for i in ids if i.startswith("article")],
              "forum": [i for i in ids if i.startswith("forum")], "avec_contexte": [i for i in ids if i not in empty]}
    words = {s: [sum(len(c.split()) for c in r["chunks"]) for r in answers if r["system"] == s] for s in ("sans_filtre", "avec_filtre")}
    result = {
        "n_reponses": len(answers), "sans_aucun_chunk": empty, "generateur": answers[0]["generator"],
        "contexte": {s: {"chunks": float(np.mean([len(r["chunks"]) for r in answers if r["system"] == s])), "mots": float(np.mean(w))} for s, w in words.items()},
        "juges": {},
    }
    all_scores = {}
    for judge in ("local", "gemini"):
        if not (FOLDER / f"scores_{judge}.jsonl").exists():
            continue
        scores = all_scores[judge] = load_scores(judge, answers)
        traps = {kind: [(scores[i, "avec_filtre"]["faithfulness"], s["faithfulness"]) for (i, k), s in scores.items() if k == kind]
                 for kind in ("piege_contexte", "piege_ajout")}
        result["juges"][judge] = {
            "comparaison": {g: {c: compare(scores, members, c) for c in EMPTY if judge == "local" or c in CRITERIA} for g, members in groups.items()},
            "pieges": {kind: {"n": len(p), "note_originale": float(np.mean([a for a, _ in p])), "note_piege": float(np.mean([b for _, b in p])),
                              "detectes": sum(b < a for a, b in p)} for kind, p in traps.items()},
        }
    if len(all_scores) == 2:
        keys = [(i, s) for i in ids for s in ("sans_filtre", "avec_filtre") if not (i in empty and s == "avec_filtre")]
        result["accord_juges"] = {c: {"n": len(keys), "identiques": float(np.mean([all_scores["local"][k][c] == all_scores["gemini"][k][c] for k in keys])),
                                      "a_un_point_pres": float(np.mean([abs(all_scores["local"][k][c] - all_scores["gemini"][k][c]) <= 1 for k in keys]))} for c in CRITERIA}
    (FOLDER / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
