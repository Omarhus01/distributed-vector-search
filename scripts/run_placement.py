"""Compare hash placement with similarity placement on all 89,740 songs.

Hash placement (the cluster's): a song's shard comes from its id, so every
shard holds a random mix and every search asks every shard.

Similarity placement (D10): k-means groups the song vectors into one cluster
per shard. A search asks only the shards whose cluster centers are closest
to the query. This is the IVF idea from run_ann, used across machines.

Runs with 3, 8 and 16 shards: hash asks more shards as the count grows,
similarity still asks 1 or 2. Every shard uses exact search here, so any
recall lost comes from the placement alone.

Run from the repo root:  python -m scripts.run_placement
"""
import faiss
import numpy as np

from scripts.run_ann import K, SEED, build_index, load_songs, recall_at_k, search_shards
from src.coordinator import shard_for

SHARD_COUNTS = [3, 8, 16]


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


if __name__ == "__main__":
    main()