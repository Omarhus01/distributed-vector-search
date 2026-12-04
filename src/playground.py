"""Small helpers for the notebooks: start a cluster, upload, search, crash, and look inside.

Each helper wraps code that already exists in src/, so a notebook cell stays
one or two lines. Simulated time only moves when a helper waits, so add_song,
delete_song and search wait until their answer is back before returning.
"""
import json
import tempfile
from html import escape
from pathlib import Path

import pandas as pd

from src import faults
from src.cluster_setup import build_cluster
from src.coordinator import shard_for

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
STEP_MS = 5        # how far time moves per step while waiting for an answer
MAX_WAIT_MS = 3000  # longer than the search and write timeouts


def load(name):
    """Return the songs in data/<name>.json as a list of dicts."""
    return json.loads((DATA_DIR / f"{name}.json").read_text())


SONGS = load("songs")      # the 1,000 songs the cluster starts with
UPLOADS = load("uploads")  # 200 songs that are not in the cluster yet
CATALOG = {song["id"]: song for song in SONGS + UPLOADS}


def start_cluster(ack_mode="async", seed=1, replication_factor=2):
    """Build the cluster with the 1,000 songs: c1 active, c2 standby, n1 to n3.

    Args:
        ack_mode: "async" or "sync", when the primary answers a write.
        seed: seed for the simulated network.
        replication_factor: copies of each shard, from 1 to 3.
    """
    return build_cluster(SONGS, seed=seed, replication_factor=replication_factor, ack_mode=ack_mode)


def find_song(text):
    """Find songs whose name or artist contains text, and say if each is in the cluster yet.

    Returns:
        A table of up to 10 songs with id, name, artist, genre and where it is.
    """
    text = text.lower()
    in_cluster = {song["id"] for song in SONGS}
    rows = [{"id": song["id"], "name": song["name"], "artist": song["artist"], "genre": song["genre"],
             "status": "in the cluster" if song["id"] in in_cluster else "not uploaded yet"}
            for song in CATALOG.values()
            if text in song["name"].lower() or text in song["artist"].lower()]
    return pd.DataFrame(rows[:10])


def make_song(name, danceability, energy, acousticness, valence, tempo):
    """Make a new song from five values between 0 and 1.

    Tempo is scaled too: 0 is the slowest song in the dataset and 1 the fastest.
    """
    values = [danceability, energy, acousticness, valence, tempo]
    if not all(0 <= value <= 1 for value in values):
        raise ValueError("every value must be between 0 and 1")
    song = {"id": f"my-{name.lower().replace(' ', '-')}", "name": name, "artist": "you",
            "genre": "your own", "vector": values}
    CATALOG[song["id"]] = song
    return song


def now(cluster):
    """Return the simulated time in milliseconds."""
    return cluster.scheduler.now_ms()


def wait(cluster, ms):
    """Move simulated time forward by ms: messages arrive, heartbeats run, timers fire."""
    cluster.scheduler.run_until(now(cluster) + ms)


def active_coordinator(cluster):
    """Return the coordinator that is in charge now: c1, or c2 after it took over."""
    for coordinator in (cluster.coordinator, cluster.standby):
        if coordinator is not None and coordinator.role == "active" and coordinator.node_id not in cluster.crashed:
            return coordinator
    return cluster.coordinator


def wait_for(cluster, results, key):
    """Run time forward until results has key, for at most MAX_WAIT_MS."""
    deadline = now(cluster) + MAX_WAIT_MS
    while key not in results and now(cluster) < deadline:
        wait(cluster, STEP_MS)
    return results.get(key, "no answer")


def add_song(cluster, song):
    """Upload a song and return the result: ok, exists, timeout, retry_later or not_active."""
    coordinator = active_coordinator(cluster)
    cluster.scheduler.trace.client(coordinator.node_id, f"upload: {song['name']}")
    write_id = coordinator.put({"id": song["id"], "vector": song["vector"]})
    return wait_for(cluster, coordinator.finished_writes, write_id)


def delete_song(cluster, song):
    """Delete a song and return the result: ok, not_found, timeout, retry_later or not_active."""
    coordinator = active_coordinator(cluster)
    cluster.scheduler.trace.client(coordinator.node_id, f"delete: {song['name']}")
    write_id = coordinator.delete(song["id"])
    return wait_for(cluster, coordinator.finished_writes, write_id)


def search(cluster, song, k=5):
    """Find the k songs closest to a song and return them as a table.

    Prints the shards that didn't answer, if any.
    """
    coordinator = active_coordinator(cluster)
    cluster.scheduler.trace.client(coordinator.node_id, f"search: {song['name']}")
    query_id = coordinator.search(song["vector"], k)
    answer = wait_for(cluster, coordinator.finished, query_id)
    if answer == "no answer":
        print("no answer from the coordinator")
        return pd.DataFrame()
    if answer["missing_shards"]:
        print("missing shards:", ", ".join(answer["missing_shards"]))
    rows = []
    for song_id, distance in answer["hits"]:
        found = CATALOG.get(song_id, {"name": song_id, "artist": "?", "genre": "?"})
        rows.append({"name": found["name"], "artist": found["artist"], "genre": found["genre"],
                     "distance": round(distance, 3)})
    return pd.DataFrame(rows)


def where_is(cluster, song):
    """Return where a song lives right now: its shard, the shard's nodes, and which of them hold it.

    A song is lost when no live node holds it. A crashed node may still have
    it in memory, but nobody can reach it there.
    """
    coordinator = active_coordinator(cluster)
    shard = shard_for(song["id"], len(coordinator.shard_map))
    primary, *replicas = coordinator.shard_map[shard]
    holding = [node_id for node_id, node in cluster.nodes.items()
               if song["id"] in node.shards.get(shard, {})]
    return {"shard": shard, "primary": primary, "replicas": replicas,
            "epoch": coordinator.shard_epochs.get(shard, 1),
            "live nodes holding it": [node for node in holding if node not in cluster.crashed],
            "crashed nodes holding it": [node for node in holding if node in cluster.crashed]}


def crash(cluster, node_id):
    """Cut a node off from the network, as if the machine went down."""
    faults.crash(cluster, node_id)


def recover(cluster, node_id):
    """Bring a crashed node back."""
    faults.recover(cluster, node_id)


def status(cluster):
    """Return what the active coordinator thinks of each node and who leads each shard."""
    coordinator = active_coordinator(cluster)
    return {"coordinator": f"{coordinator.node_id} (epoch {coordinator.coord_epoch})",
            "nodes": dict(coordinator.status),
            "primaries": {shard: f"{nodes[0]} (epoch {coordinator.shard_epochs.get(shard, 1)})"
                          for shard, nodes in coordinator.shard_map.items()}}


def show_viewer(cluster, height=650):
    """Show the dslabs viewer for everything that happened so far, inside the notebook."""
    from IPython.display import HTML, display
    path = Path(tempfile.mkdtemp()) / "viewer.html"
    cluster.scheduler.trace.save_viewer(path)
    page = escape(path.read_text(), quote=True)
    display(HTML(f'<iframe srcdoc="{page}" style="width:100%;height:{height}px;border:0"></iframe>'))