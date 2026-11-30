"""Crash a primary during uploads and count acked writes that were lost.

Runs the same upload stream in async and in sync mode over several seeds.
A write is lost when the uploader got "ok" but no copy of the song's shard
that is still up holds the song.

Run from the repo root:  python -m scripts.run_lost_writes
"""
import json
from collections import Counter
from pathlib import Path

from src.cluster_setup import build_cluster
from src.coordinator import shard_for
from src.faults import crash

N_UPLOADS = 100
FIRST_UPLOAD_MS = 200
GAP_MS = 20             # time between uploads
CRASH_NODE = "n1"       # primary of S1
CRASH_AT_MS = 1000
END_MS = 6000
SEEDS = range(1, 11)
RESULTS_DIR = Path("results")


def run_once(songs, uploads, ack_mode, seed):
    """Upload songs, crash CRASH_NODE mid-stream, and return the cluster and the writes.

    Returns:
        The SimCluster and a dict of {write_id: song}.
    """
    cluster = build_cluster(songs, seed=seed, ack_mode=ack_mode)
    writes = {}

    def upload(song):
        cluster.scheduler.trace.client("c1", f"upload: {song['name']}")
        writes[cluster.coordinator.put(song)] = song

    for i, song in enumerate(uploads[:N_UPLOADS]):
        cluster.scheduler.call_later(FIRST_UPLOAD_MS + i * GAP_MS, lambda song=song: upload(song))
    cluster.scheduler.call_later(CRASH_AT_MS, lambda: crash(cluster, CRASH_NODE))
    cluster.scheduler.run_until(END_MS)
    return cluster, writes


def count_lost(cluster, writes):
    """Return how many writes got "ok" but are on no copy that is still up."""
    lost = 0
    for write_id, song in writes.items():
        if cluster.coordinator.finished_writes.get(write_id) != "ok":
            continue
        shard = shard_for(song["id"], len(cluster.coordinator.shard_map))
        copies_up = [node_id for node_id in cluster.coordinator.shard_map[shard] if node_id not in cluster.crashed]
        if not any(song["id"] in cluster.nodes[node_id].shards[shard] for node_id in copies_up):
            lost += 1
    return lost


def main():
    """Run both ack modes over every seed, print a table and save one viewer per mode."""
    songs = json.loads(Path("data/songs.json").read_text())
    uploads = json.loads(Path("data/uploads.json").read_text())
    RESULTS_DIR.mkdir(exist_ok=True)

    print(f"{N_UPLOADS} uploads, {CRASH_NODE} crashed at {CRASH_AT_MS} ms, {len(SEEDS)} seeds")
    print(f"{'mode':<6} {'ok':>5} {'timeout':>8} {'retry_later':>12} {'lost':>5} {'lost per run':>13}")
    for ack_mode in ("async", "sync"):
        statuses = Counter()
        lost = 0
        for seed in SEEDS:
            cluster, writes = run_once(songs, uploads, ack_mode, seed)
            statuses.update(cluster.coordinator.finished_writes.values())
            lost += count_lost(cluster, writes)
            if seed == SEEDS[0]:
                cluster.scheduler.trace.save_viewer(RESULTS_DIR / f"lost_writes_{ack_mode}.html")
        print(f"{ack_mode:<6} {statuses['ok']:>5} {statuses['timeout']:>8} {statuses['retry_later']:>12} "
              f"{lost:>5} {lost / len(SEEDS):>13.1f}")
    print(f"viewers saved to {RESULTS_DIR}/lost_writes_async.html and lost_writes_sync.html")


if __name__ == "__main__":
    main()