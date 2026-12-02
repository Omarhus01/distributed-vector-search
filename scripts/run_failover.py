"""Failover scenarios: a primary crashes during uploads, and the coordinator crashes.

1. Sync uploads, n1 (primary of S1) crashes and comes back. Shows the
   promotion of n3, that no acked write is lost, and that n1 returns as a
   replica holding every song.
2. Uploads and searches, c1 crashes. The client retries on c2, which takes
   over. Shows that uploads and searches keep working.

Saves a viewer for each scenario in results/.

Run from the repo root:  python -m scripts.run_failover
"""
import json
from collections import Counter
from pathlib import Path

from src.cluster_setup import build_cluster
from src.coordinator import shard_for
from src.faults import crash, recover

RESULTS_DIR = Path("results")
CLIENT_WAIT_MS = 1100  # a bit longer than the coordinator's timeouts
MAX_TRIES = 6


def primary_crash(songs, uploads):
    """Scenario 1: sync uploads every 20 ms, n1 down from 1000 ms to 4000 ms."""
    cluster = build_cluster(songs, ack_mode="sync")
    writes = {}

    def upload(song):
        cluster.scheduler.trace.client("c1", f"upload: {song['name']}")
        writes[cluster.coordinator.put(song)] = song

    for i, song in enumerate(uploads[:100]):
        cluster.scheduler.call_later(200 + i * 20, lambda song=song: upload(song))
    cluster.scheduler.call_later(1000, lambda: crash(cluster, "n1"))
    cluster.scheduler.call_later(4000, lambda: recover(cluster, "n1"))
    cluster.scheduler.run_until(8000)

    statuses = Counter(cluster.coordinator.finished_writes.values())
    lost = 0
    for write_id, song in writes.items():
        shard = shard_for(song["id"], len(cluster.coordinator.shard_map))
        primary = cluster.coordinator.shard_map[shard][0]
        acked = cluster.coordinator.finished_writes[write_id] == "ok"
        if acked and song["id"] not in cluster.nodes[primary].shards[shard]:
            lost += 1
    old, new = cluster.nodes["n1"], cluster.nodes["n3"]
    print("1. sync uploads, n1 crashes at 1000 ms and comes back at 4000 ms")
    print(f"   writes: {dict(statuses)}, acked but lost: {lost}")
    print(f"   S1 primary now: {cluster.coordinator.shard_map['S1'][0]} e{cluster.coordinator.shard_epochs['S1']}")
    print(f"   n1 S1: {old.brief_state()['S1']}")
    print(f"   n3 S1: {new.brief_state()['S1']}")
    print(f"   n1 holds every S1 song n3 holds: {old.shards['S1'] == new.shards['S1']}")
    cluster.scheduler.trace.save_viewer(RESULTS_DIR / "failover_primary.html")


def coordinator_crash(songs, uploads, queries):
    """Scenario 2: an upload and a search every 100 ms, c1 down from 2000 ms on.

    The client sends to c1. If the answer is not a success after
    CLIENT_WAIT_MS, it tries the other coordinator, up to MAX_TRIES times.
    """
    cluster = build_cluster(songs)
    coordinators = [cluster.coordinator, cluster.standby]
    outcomes = Counter()

    def upload(song, tries=0):
        coordinator = coordinators[tries % 2]
        write_id = coordinator.put(song)

        def check():
            status = coordinator.finished_writes.get(write_id)
            if status in ("ok", "exists"):
                outcomes[f"upload ok via {coordinator.node_id}"] += 1
            elif tries + 1 < MAX_TRIES:
                upload(song, tries + 1)
            else:
                outcomes["upload failed"] += 1

        cluster.scheduler.call_later(CLIENT_WAIT_MS, check)

    def search(query, tries=0):
        coordinator = coordinators[tries % 2]
        query_id = coordinator.search(query["vector"], 5)

        def check():
            answer = coordinator.finished.get(query_id)
            if answer is not None and not answer["missing_shards"]:
                outcomes[f"search answered via {coordinator.node_id}"] += 1
            elif tries + 1 < MAX_TRIES:
                search(query, tries + 1)
            else:
                outcomes["search failed"] += 1

        cluster.scheduler.call_later(CLIENT_WAIT_MS, check)

    for i in range(60):
        cluster.scheduler.call_later(200 + i * 100, lambda song=uploads[i]: upload(song))
        cluster.scheduler.call_later(250 + i * 100, lambda query=queries[i % len(queries)]: search(query))
    cluster.scheduler.call_later(2000, lambda: crash(cluster, "c1"))
    cluster.scheduler.run_until(20000)

    print("2. an upload and a search every 100 ms, c1 crashes at 2000 ms")
    for outcome, count in sorted(outcomes.items()):
        print(f"   {outcome}: {count}")
    print(f"   c2: {cluster.standby.brief_state()['role']}")
    cluster.scheduler.trace.save_viewer(RESULTS_DIR / "failover_coordinator.html")


def main():
    """Run both scenarios and save their viewers."""
    songs = json.loads(Path("data/songs.json").read_text())
    uploads = json.loads(Path("data/uploads.json").read_text())
    queries = json.loads(Path("data/queries.json").read_text())
    RESULTS_DIR.mkdir(exist_ok=True)
    primary_crash(songs, uploads)
    coordinator_crash(songs, uploads, queries)
    print(f"viewers saved to {RESULTS_DIR}/failover_primary.html and failover_coordinator.html")


if __name__ == "__main__":
    main()