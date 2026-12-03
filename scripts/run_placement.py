"""Compare hash placement with similarity placement on all 89,740 songs.

Hash placement (the cluster's): a song's shard comes from its id, so every
shard holds a random mix and every search asks every shard.

Similarity placement (D10): k-means groups the song vectors into one cluster
per shard. A search asks only the shards whose cluster centers are closest
to the query. This is the IVF idea from run_ann, used across machines.

Runs with 3, 8 and 16 shards: hash asks more shards as the count grows,
similarity still asks 1 or 2. Every shard uses exact search here, so any
recall lost comes from the placement alone.

Saves two charts in results/: a map of the songs colored by shard for each
placement, and messages per query against recall.

Run from the repo root:  python -m scripts.run_placement
"""
import faiss
import matplotlib.pyplot as plt
import numpy as np

from scripts.run_ann import K, RESULTS_DIR, SEED, build_index, load_songs, recall_at_k, search_shards, style
from src.coordinator import shard_for

SHARD_COUNTS = [3, 8, 16]
MAP_SONGS = 4000   # songs drawn on the map; all 89,740 would be one blob
COLORS = {"hash": "#257de0", "similarity, 1 nearest": "#f47230", "similarity, 2 nearest": "#00b894"}
SHARD_COLORS = ["#257de0", "#f47230", "#00b894"]  # S1, S2, S3 on the map


def hash_shards(ids, vectors, count):
    """Split the songs into count shards by id, the cluster's way, one index per shard.

    Returns:
        A list of (index, ids of the songs in that index).
    """
    shard_of = np.array([shard_for(song_id, count) for song_id in ids])
    return [(build_index("flat", vectors[shard_of == shard]), ids[shard_of == shard])
            for shard in sorted(set(shard_of))]


def similarity_shards(ids, vectors, count):
    """Group the songs into count clusters with k-means, one index per cluster.

    Returns:
        A list of (index, ids of the songs in that index), and the cluster
        centers, one row per shard.
    """
    kmeans = faiss.Kmeans(vectors.shape[1], count, niter=25, seed=SEED)
    kmeans.train(vectors)
    _, cluster_of = kmeans.index.search(vectors, 1)
    cluster_of = cluster_of[:, 0]
    shards = [(build_index("flat", vectors[cluster_of == shard]), ids[cluster_of == shard])
              for shard in range(count)]
    return shards, kmeans.centroids


def nearest_shards(query, centers, count):
    """Return the shards whose centers are closest to the query, closest first."""
    distances = ((centers - query) ** 2).sum(axis=1)
    return list(np.argsort(distances)[:count])


def main():
    """Run the queries against both placements for each shard count and print the table."""
    ids, vectors, queries = load_songs()
    print(f"{len(ids)} songs, {len(queries)} queries, top {K}")

    # ground truth: exact search over all songs on one machine
    exact = [(build_index("flat", vectors), ids)]
    truth = [search_shards(exact, query) for query in queries]

    print(f"{'shards':>6}  {'placement':<22} {'asked':>5} {'messages':>9} {'recall@5':>9} {'sizes':>14}")
    results = []
    for count in SHARD_COUNTS:
        by_hash = hash_shards(ids, vectors, count)
        by_similarity, centers = similarity_shards(ids, vectors, count)
        rows = [("hash", by_hash, count), ("similarity, 1 nearest", by_similarity, 1),
                ("similarity, 2 nearest", by_similarity, 2)]
        for name, shards, asked in rows:
            recalls = []
            for query, true_hits in zip(queries, truth):
                if shards is by_hash:
                    chosen = shards  # hash: every shard
                else:
                    chosen = [shards[shard] for shard in nearest_shards(query, centers, asked)]
                recalls.append(recall_at_k(search_shards(chosen, query), true_hits))
            sizes = [len(shard_ids) for _, shard_ids in shards]
            # one search message out and one result back per shard asked
            print(f"{count:>6}  {name:<22} {asked:>5} {2 * asked:>9} {np.mean(recalls):>9.2f} "
                  f"{min(sizes):>6} to {max(sizes)}")
            results.append({"shards": count, "placement": name, "messages": 2 * asked,
                            "recall": np.mean(recalls)})
        if count == 3:
            centers_for_map = centers

    RESULTS_DIR.mkdir(exist_ok=True)
    save_map_chart(ids, vectors, centers_for_map)
    save_tradeoff_chart(results)
    print(f"charts saved to {RESULTS_DIR}/placement_map.png and placement_tradeoff.png")


def save_map_chart(ids, vectors, centers):
    """Draw a sample of songs in 2D, colored by shard, hash next to similarity, 3 shards.

    The 5 features are squashed to 2 with PCA: the two directions along which
    the songs spread out most.
    """
    sample = np.random.default_rng(SEED).choice(len(ids), MAP_SONGS, replace=False)
    points = vectors[sample] - vectors[sample].mean(axis=0)
    _, _, directions = np.linalg.svd(points, full_matrices=False)
    flat = points @ directions[:2].T
    by_hash = [int(shard_for(song_id, 3)[1:]) - 1 for song_id in ids[sample]]  # "S2" -> 1
    by_similarity = [nearest_shards(vector, centers, 1)[0] for vector in vectors[sample]]

    figure, panels = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True)
    for axes, shard_of, title in ((panels[0], by_hash, "Hash placement (by song id)"),
                                  (panels[1], by_similarity, "Similarity placement (k-means)")):
        for shard in range(3):
            chosen = [i for i, value in enumerate(shard_of) if value == shard]
            axes.scatter(flat[chosen, 0], flat[chosen, 1], s=6, alpha=0.6, color=SHARD_COLORS[shard],
                         label=f"S{shard + 1}", linewidths=0)
        axes.set_title(title, loc="left")
        axes.set_xticks([])
        axes.set_yticks([])
        style(axes)
    panels[1].legend(frameon=False, markerscale=3, loc="upper right")
    figure.suptitle(f"{MAP_SONGS:,} songs, 5 features drawn in 2D, colored by the shard that holds them",
                    x=0.01, ha="left")
    figure.savefig(RESULTS_DIR / "placement_map.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_tradeoff_chart(results):
    """Two panels against the number of shards: messages per query, and recall@5, one line per placement."""
    figure, (cost, quality) = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for placement, color in COLORS.items():
        rows = [row for row in results if row["placement"] == placement]
        counts = [row["shards"] for row in rows]
        for axes, key in ((cost, "messages"), (quality, "recall")):
            axes.plot(counts, [row[key] for row in rows], marker="o", markersize=8, markeredgecolor="white",
                      markeredgewidth=1.5, linewidth=2, color=color, label=placement)
    cost.set_ylabel("messages per query")
    quality.set_ylabel("recall@5")
    for axes in (cost, quality):
        axes.set_xticks(SHARD_COUNTS)
        axes.set_xlabel("number of shards")
        style(axes)
    cost.legend(frameon=False, loc="upper left")
    figure.text(0.01, -0.1,
                "Figure: hash vs similarity placement at 3, 8 and 16 shards.\n"
                "Left: messages one search sends (a query out and an answer back per shard asked). "
                "Right: how many of the true top 5 the search finds.",
                ha="left", va="top", fontsize=10)
    figure.savefig(RESULTS_DIR / "placement_tradeoff.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()