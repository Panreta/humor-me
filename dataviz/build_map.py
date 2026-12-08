"""Build the joke map: place a sample of rJokes by meaning, colour them, and measure how much real distance a flat
picture keeps.

Steps: sample up to 400 jokes per score -> turn each into 384 numbers with all-MiniLM-L6-v2 (jokes that mean similar
things get similar numbers) -> squash to 2D two ways (PCA keeps straight-line spread, UMAP keeps close neighbours)
-> check each map against the real distances -> write pictures, numbers and a local interactive page.

Writes (committed, no joke text): results/*.png, results/map_numbers.json
Writes (local only, holds joke text, gitignored): out/joke_map.html

Usage (from the repo root, with dataviz/requirements.txt installed):
    python dataviz/build_map.py [path/to/dpo_state.jsonl]
"""
import base64
import collections
import json
import pathlib
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import umap
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

HERE = pathlib.Path(__file__).parent
SRC = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "NewlyData/dpo_state.jsonl")
RES, OUT = HERE / "results", HERE / "out"
PER, K, SEED = 400, 10, 0
MODES = ["wordsmith", "cynic", "neurotic", "observer", "absurdist", "optimist", "none"]
MODE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#898781"]
rng = random.Random(SEED)

rows = [json.loads(l) for l in SRC.open()]
counts = collections.Counter(r["score"] for r in rows)
by = collections.defaultdict(list)
for r in rows:
    if len(r["text"]) < 500:
        by[r["score"]].append(r)
sample = [r for s in sorted(by) for r in rng.sample(by[s], min(PER, len(by[s])))]
score = np.array([r["score"] for r in sample], float)
print(len(sample), "jokes in the sample")

X = SentenceTransformer("all-MiniLM-L6-v2").encode(
    [r["text"] for r in sample], batch_size=128, show_progress_bar=True, normalize_embeddings=True)
pca = PCA(n_components=2, random_state=SEED).fit(X)
maps = {"pca": pca.transform(X),
        "umap": umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=SEED).fit_transform(X)}

# 1. Distance kept: on 20,000 random pairs, do far-apart jokes stay far apart on the map? (rank agreement, 1 = perfect)
n = len(X)
i, j = np.array([rng.randrange(n) for _ in range(20000)]), np.array([rng.randrange(n) for _ in range(20000)])
real = 1 - (X[i] * X[j]).sum(1)
keep = {k: float(spearmanr(real, np.linalg.norm(M[i] - M[j], axis=1))[0]) for k, M in maps.items()}

# 2. Neighbours kept: of each joke's 10 truly closest jokes, the share that are also among its 10 closest on the map.
true_nn = NearestNeighbors(n_neighbors=K + 1, metric="cosine").fit(X).kneighbors(X, return_distance=False)[:, 1:]
near = {}
for k, M in maps.items():
    map_nn = NearestNeighbors(n_neighbors=K + 1).fit(M).kneighbors(M, return_distance=False)[:, 1:]
    near[k] = float(np.mean([len(set(a) & set(b)) / K for a, b in zip(true_nn, map_nn)]))
chance_near = K / (n - 1)

# 3. Does meaning predict score? Each joke's score vs the average score of its 10 truly closest jokes.
nb_corr = float(spearmanr(score, score[true_nn].mean(1))[0])
shuffled = score.copy(); np.random.default_rng(SEED).shuffle(shuffled)
nb_corr_shuffled = float(spearmanr(shuffled, shuffled[true_nn].mean(1))[0])
# Same, after taking out the part of the score that length explains (longer jokes get more upvotes).
loglen = np.log([len(r["text"]) for r in sample])
resid = score - np.polyval(np.polyfit(loglen, score, 1), loglen)
nb_corr_no_len = float(spearmanr(resid, resid[true_nn].mean(1))[0])
len_corr = float(spearmanr(loglen, score)[0])

numbers = {
    "jokes_total": len(rows), "jokes_in_map": n, "per_score_cap": PER, "model": "all-MiniLM-L6-v2",
    "distance_kept_rank_agreement": keep, "nearest10_kept": near, "nearest10_kept_by_chance": chance_near,
    "pca_spread_kept": float(pca.explained_variance_ratio_.sum()),
    "score_vs_neighbour_score_rank_agreement": nb_corr, "same_with_scores_shuffled": nb_corr_shuffled,
    "same_with_length_effect_removed": nb_corr_no_len, "length_vs_score_rank_agreement": len_corr,
}
RES.mkdir(exist_ok=True)
(RES / "map_numbers.json").write_text(json.dumps(numbers, indent=2) + "\n")
print(json.dumps(numbers, indent=2))

# Pictures (dots only, no joke text, so they can be committed).
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e",
                     "xtick.color": "#898781", "ytick.color": "#898781"})
score_cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#2a78d6", "#0d366b"])
order = np.argsort(score)  # draw high scores last so they sit on top
for k, M in maps.items():
    fig, ax = plt.subplots(figsize=(8, 7), dpi=130)
    sc = ax.scatter(M[order, 0], M[order, 1], c=score[order], cmap=score_cmap, vmin=0, vmax=11, s=7, linewidths=0)
    fig.colorbar(sc, ax=ax, label="score (about ln upvotes)", shrink=.8)
    ax.set_title(f"{k.upper()} map, coloured by score   ({n:,} jokes, up to {PER} per score)", loc="left")
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(RES / f"map_{k}_score.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 7), dpi=130)
    for m, c in zip(MODES, MODE_COLORS):
        idx = [t for t, r in enumerate(sample) if r["mode"] == m]
        ax.scatter(M[idx, 0], M[idx, 1], c=c, s=7, linewidths=0, label=f"{m} ({len(idx)})")
    ax.legend(markerscale=2.5, frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    ax.set_title(f"{k.upper()} map, coloured by mode", loc="left")
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(RES / f"map_{k}_mode.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4), dpi=130)
ax.bar(range(12), [counts.get(s, 0) for s in range(12)], color="#2a78d6", width=.92)
ax.set_xticks(range(12)); ax.set_xlabel("score (about ln upvotes)"); ax.set_ylabel("jokes")
ax.set_title(f"How many of the {len(rows):,} jokes got each score", loc="left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(RES / "score_counts.png"); plt.close(fig)

# Local interactive page: real vectors go in too (1 byte per number) so a click can show true distances.
q = np.clip(np.round(X * 127), -127, 127).astype(np.int8)
norm = lambda M: ((M - M.min(0)) / (M.max(0) - M.min(0))).round(4).tolist()
data = {"jokes": [{"t": r["text"], "s": r["score"], "m": r["mode"], "safe": not any(r["safety"].values())}
                  for r in sample],
        "pca": norm(maps["pca"]), "umap": norm(maps["umap"]), "dim": X.shape[1],
        "vec": base64.b64encode(q.tobytes()).decode(), "numbers": numbers, "modes": MODES}
OUT.mkdir(exist_ok=True)
html = (HERE / "templates" / "joke_map.html").read_text()
(OUT / "joke_map.html").write_text(html.replace("/*DATA*/null", json.dumps(data)))
print("wrote", RES, "and", OUT / "joke_map.html")
