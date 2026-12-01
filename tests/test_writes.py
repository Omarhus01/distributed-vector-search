from dslabs import SimNetwork, SimScheduler

from src.cluster_setup import build_cluster, placement
from src.coordinator import shard_for
from src.faults import crash
from src.storage_node import StorageNode

SONGS = [
    {"id": "Neon Run", "vector": [0.85, 0.75, 0.05]},
    {"id": "City Lights", "vector": [0.70, 0.60, 0.20]},
    {"id": "Sunday Coffee", "vector": [0.30, 0.40, 0.80]},
    {"id": "Rainy Porch", "vector": [0.20, 0.30, 0.90]},
]
NEW_SONG = {"id": "Night Drive", "vector": [0.80, 0.70, 0.10], "name": "Night Drive",
            "artist": "Test Artist", "genre": "synthwave"}


def hit_ids(cluster, query_id):
    return [song_id for song_id, _ in cluster.coordinator.finished[query_id]["hits"]]


def test_uploaded_song_is_found_by_search():
    cluster = build_cluster(SONGS)
    write_id = cluster.coordinator.put(NEW_SONG)
    cluster.scheduler.run_until(1000)
    query_id = cluster.coordinator.search(NEW_SONG["vector"], 1)
    cluster.scheduler.run_until(2000)

    assert cluster.coordinator.finished_writes[write_id] == "ok"
    assert hit_ids(cluster, query_id) == ["Night Drive"]


def test_uploading_a_song_twice_returns_exists():
    cluster = build_cluster(SONGS)
    first = cluster.coordinator.put(NEW_SONG)
    cluster.scheduler.run_until(1000)
    second = cluster.coordinator.put(NEW_SONG)
    cluster.scheduler.run_until(2000)

    assert cluster.coordinator.finished_writes[first] == "ok"
    assert cluster.coordinator.finished_writes[second] == "exists"
    shard = shard_for(NEW_SONG["id"], 3)
    primary = cluster.coordinator.shard_map[shard][0]
    assert cluster.nodes[primary].shard_states[shard].last_seq == 1  # logged once


def test_deleted_song_is_not_found_by_search():
    cluster = build_cluster(SONGS)
    write_id = cluster.coordinator.delete("Neon Run")
    cluster.scheduler.run_until(1000)
    query_id = cluster.coordinator.search([0.85, 0.75, 0.05], 4)
    cluster.scheduler.run_until(2000)

    assert cluster.coordinator.finished_writes[write_id] == "ok"
    assert "Neon Run" not in hit_ids(cluster, query_id)


def test_deleting_a_missing_song_returns_not_found():
    cluster = build_cluster(SONGS)
    write_id = cluster.coordinator.delete("No Such Song")
    cluster.scheduler.run_until(1000)

    assert cluster.coordinator.finished_writes[write_id] == "not_found"


def test_all_copies_match_after_writes_in_both_ack_modes():
    for ack_mode in ("async", "sync"):
        cluster = build_cluster(SONGS, ack_mode=ack_mode)
        for i in range(20):
            cluster.coordinator.put({"id": f"song-{i}", "vector": [i / 20, 0.5, 0.5]})
        cluster.coordinator.delete("Rainy Porch")
        cluster.scheduler.run_until(3000)

        assert set(cluster.coordinator.finished_writes.values()) == {"ok"}
        for shard, nodes in placement(2).items():
            primary, replica = (cluster.nodes[node_id] for node_id in nodes)
            assert primary.shards[shard] == replica.shards[shard]
            assert primary.shard_states[shard].last_seq == replica.shard_states[shard].last_seq


def test_replica_holds_back_an_entry_that_arrives_early():
    scheduler = SimScheduler()
    network = SimNetwork(scheduler, seed=1)
    inbox = []
    network.register("n1", inbox.append)  # fake primary: stores the acks
    replica = StorageNode("n2", ["n1", "n2"], network.endpoint("n2"), scheduler)
    replica.load_shard("S1", {}, role="replica")
    entry_1 = {"seq": 1, "op": "put", "song_id": "a", "vector": [0.1]}
    entry_2 = {"seq": 2, "op": "put", "song_id": "b", "vector": [0.2]}

    replica.on_message({"type": "replicate", "from": "n1", "shard": "S1", "epoch": 1, "entry": entry_2})
    assert replica.shard_states["S1"].last_seq == 0  # seq 2 waits for seq 1
    assert "b" not in replica.shards["S1"]

    replica.on_message({"type": "replicate", "from": "n1", "shard": "S1", "epoch": 1, "entry": entry_1})
    assert replica.shard_states["S1"].last_seq == 2  # both applied, in order
    assert [entry["seq"] for entry in replica.shard_states["S1"].log] == [1, 2]


def test_write_to_shard_with_dead_primary_returns_retry_later():
    cluster = build_cluster(SONGS, replication_factor=1)  # no replica to promote
    shard = shard_for(NEW_SONG["id"], 3)
    crash(cluster, cluster.coordinator.shard_map[shard][0])
    cluster.scheduler.run_until(3000)  # past dead_after_ms
    write_id = cluster.coordinator.put(NEW_SONG)

    assert cluster.coordinator.finished_writes[write_id] == "retry_later"