"""Compare exact search with two approximate (ANN) indexes on all 89,740 songs.

The songs are split into the same 3 shards as in the cluster, by song id.
Each shard gets its own FAISS index, every query asks all 3 shards for
their top 5, and the 15 answers are merged into one top 5, the same
scatter-gather as the coordinator. The cluster itself does not run here.

Indexes (FAISS):
    flat: compares the query with every song. Exact, the baseline.
    hnsw: a graph linking each song to nearby songs; a search walks it.
    ivf:  songs grouped into clusters; a search looks in the nprobe closest.

Saves two charts in results/: recall against time per query, and build time.

Run from the repo root:  python -m scripts.run_ann
"""
import time
from pathlib import Path

import faiss
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

from scripts.prepare_data import FEATURES, RAW_CSV, load_and_clean, normalize
from src.coordinator import shard_for

N_SHARDS = 3
N_QUERIES = 200    # songs taken out of the index and used as queries
K = 5
SEED = 42
HNSW_LINKS = 32    # M: links per song in the graph
IVF_LISTS = 100    # nlist: clusters per shard
IVF_PROBES = [1, 5, 10]
TIE_TOLERANCE = 1e-6
RESULTS_DIR = Path("results")
COLORS = {"flat": "#257de0", "hnsw": "#f47230", "ivf": "#00b894"}  # one color per index kind


def load_songs():
    """Return the ids and vectors of the indexed songs, and the query vectors.

    The queries are N_QUERIES songs picked at random and left out of the index.
    """
    tracks = normalize(load_and_clean(RAW_CSV))
    ids = tracks["track_id"].to_numpy()
    vectors = tracks[FEATURES].to_numpy(dtype="float32")  # FAISS works on float32
    picked = np.random.default_rng(SEED).choice(len(ids), N_QUERIES, replace=False)
    is_query = np.zeros(len(ids), dtype=bool)
    is_query[picked] = True
    return ids[~is_query], vectors[~is_query], vectors[is_query]


def build_index(kind, vectors, probes=1):
    """Build one FAISS index of the given kind over vectors."""
    dimension = vectors.shape[1]
    if kind == "flat":
        index = faiss.IndexFlatL2(dimension)
    elif kind == "hnsw":
        index = faiss.IndexHNSWFlat(dimension, HNSW_LINKS)
    else:
        quantizer = faiss.IndexFlatL2(dimension)
        index = faiss.IndexIVFFlat(quantizer, dimension, IVF_LISTS)
        index.train(vectors)  # finds the cluster centers
        index.nprobe = probes
    index.add(vectors)
    return index


def build_shards(kind, ids, vectors, probes=1):
    """Split the songs into shards by id and build one index per shard.

    Returns:
        A list of (index, ids of the songs in that index).
    """
    shard_of = np.array([shard_for(song_id, N_SHARDS) for song_id in ids])
    shards = []
    for shard in sorted(set(shard_of)):
        in_shard = shard_of == shard
        shards.append((build_index(kind, vectors[in_shard], probes), ids[in_shard]))
    return shards


def search_shards(shards, query):
    """Ask every shard for its top K and merge them, like the coordinator.

    Returns:
        A list of K (distance, song id) pairs, closest first. FAISS returns
        squared distances, which sort the same way as distances.
    """
    hits = []
    for index, shard_ids in shards:
        distances, positions = index.search(query.reshape(1, -1), K)
        hits += [(distance, shard_ids[position])
                 for distance, position in zip(distances[0], positions[0]) if position != -1]
    return sorted(hits)[:K]


def recall_at_k(hits, true_hits):
    """Share of the returned songs that are as close as the true K-th song.

    Counting by distance, not by id: songs with identical vectors tie, and
    any of them is a right answer.
    """
    kth_distance = true_hits[-1][0]
    return sum(distance <= kth_distance + TIE_TOLERANCE for distance, _ in hits) / K


def main():
    """Build each index on the shards, run the queries, print the table."""
    ids, vectors, queries = load_songs()
    print(f"{len(ids)} songs in {N_SHARDS} shards, {len(queries)} queries, top {K}")

    # ground truth: exact search over all songs on one machine, no shards
    exact = [(build_index("flat", vectors), ids)]
    truth = [search_shards(exact, query) for query in queries]

    setups = [("flat", "exact", {}), ("hnsw", f"M={HNSW_LINKS}", {})]
    setups += [("ivf", f"nlist={IVF_LISTS}, nprobe={probes}", {"probes": probes}) for probes in IVF_PROBES]

    print(f"{'index':<6} {'settings':<22} {'recall@5':>9} {'ms/query':>9} {'build s':>8}")
    results = []
    for kind, settings, options in setups:
        started = time.perf_counter()
        shards = build_shards(kind, ids, vectors, **options)
        build_seconds = time.perf_counter() - started

        started = time.perf_counter()
        answers = [search_shards(shards, query) for query in queries]
        ms_per_query = (time.perf_counter() - started) * 1000 / len(queries)

        recall = np.mean([recall_at_k(hits, true_hits) for hits, true_hits in zip(answers, truth)])
        print(f"{kind:<6} {settings:<22} {recall:>9.2f} {ms_per_query:>9.3f} {build_seconds:>8.2f}")
        results.append({"kind": kind, "settings": settings, "probes": options.get("probes"),
                "recall": recall, "ms": ms_per_query, "build": build_seconds})

    RESULTS_DIR.mkdir(exist_ok=True)
    save_tradeoff_chart(results)
    save_build_chart(results)

def save_tradeoff_chart(results):
    """Plot recall@5 against ms per query, one point per setup, the IVF points joined."""
    figure, axes = plt.subplots(figsize=(7, 4.5))
    for kind in ("flat", "ivf", "hnsw"):  # hnsw last, so it shows on top where it meets ivf
        rows = [row for row in results if row["kind"] == kind]
        axes.plot([row["ms"] for row in rows], [row["recall"] for row in rows], marker="o", markersize=9,
                  markeredgecolor="white", markeredgewidth=1.5, linewidth=2, color=COLORS[kind], label=kind)
        for row in rows:
            label = f"ivf, nprobe={row['probes']}" if kind == "ivf" else kind
            offset = (0, 10) if kind == "hnsw" else (0, -16)  # hnsw and ivf sit close together
            axes.annotate(label, (row["ms"], row["recall"]), textcoords="offset points", xytext=offset,
                          ha="center", fontsize=9, color="#191919")
    axes.set_xscale("log")  # spreads out the fast indexes
    ticks = [0.02, 0.05, 0.1, 0.2, 0.5, 1]
    axes.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
    axes.xaxis.set_minor_formatter(NullFormatter())
    axes.set_xlabel("time per query (ms, log scale), lower is faster")
    axes.set_ylabel("recall@5, higher is better")
    axes.set_title("HNSW matches exact search at half the time; IVF trades recall for speed", loc="left")
    axes.legend(frameon=False, loc="lower right")
    axes.margins(x=0.15, y=0.12)
    style(axes)
    figure.savefig(RESULTS_DIR / "ann_tradeoff.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_build_chart(results):
    """Plot the time to build each kind of index, one bar per kind."""
    builds = {}
    for row in results:
        builds.setdefault(row["kind"], row["build"])  # nprobe does not change IVF's build
    figure, axes = plt.subplots(figsize=(7, 2.6))
    kinds = list(builds)
    axes.barh(kinds, [builds[kind] for kind in kinds], height=0.5, color="#257de0")
    for position, kind in enumerate(kinds):
        axes.annotate(f"{builds[kind]:.2f} s", (builds[kind], position), textcoords="offset points",
                      xytext=(6, -3), fontsize=9, color="#191919")
    axes.invert_yaxis()
    axes.set_xlabel("build time for all 3 shards (s)")
    axes.set_title("Time to build each index", loc="left")
    style(axes)
    figure.savefig(RESULTS_DIR / "ann_build_time.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def style(axes):
    """Light grid behind the data, no top or right border."""
    axes.grid(color="#e6e6e6", linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color("#9c9c9c")
    axes.tick_params(colors="#666666")


if __name__ == "__main__":
    main()