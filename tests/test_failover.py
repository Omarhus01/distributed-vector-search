import json
from pathlib import Path

from src.cluster_setup import build_cluster
from src.coordinator import shard_for
from src.faults import crash, lose_messages, recover, remove_fault

SONGS = json.loads(Path("data/songs.json").read_text())
UPLOADS = json.loads(Path("data/uploads.json").read_text())
S1_UPLOADS = [song for song in UPLOADS if shard_for(song["id"], 3) == "S1"]


class RecordingTransport:
    """Stands in for a node's transport and keeps what the node sends."""

    def __init__(self):
        self.sent = []

    def send(self, to, msg):
        self.sent.append((to, msg))

    def note(self, text):
        pass


def test_dead_primary_is_replaced_by_its_replica():
    cluster = build_cluster(SONGS)
    crash(cluster, "n1")  # primary of S1; its replica is n3
    cluster.scheduler.run_until(3000)

    assert cluster.coordinator.shard_map["S1"][0] == "n3"
    assert cluster.coordinator.shard_epochs["S1"] == 2
    assert cluster.nodes["n3"].shard_states["S1"].role == "primary"
    assert cluster.nodes["n3"].shard_states["S1"].epoch == 2


def test_writes_go_to_the_new_primary():
    cluster = build_cluster(SONGS)
    crash(cluster, "n1")
    cluster.scheduler.run_until(3000)
    write_id = cluster.coordinator.put(S1_UPLOADS[0])
    cluster.scheduler.run_until(4000)

    assert cluster.coordinator.finished_writes[write_id] == "ok"
    assert S1_UPLOADS[0]["id"] in cluster.nodes["n3"].shards["S1"]


def test_old_primary_comes_back_as_replica_holding_every_song():
    cluster = build_cluster(SONGS, ack_mode="sync")
    crash(cluster, "n1")
    cluster.scheduler.run_until(3000)
    for song in S1_UPLOADS[:5]:
        cluster.coordinator.put(song)
    cluster.scheduler.run_until(4000)
    recover(cluster, "n1")
    cluster.scheduler.run_until(7000)

    old, new = cluster.nodes["n1"].shard_states["S1"], cluster.nodes["n3"].shard_states["S1"]
    assert old.role == "replica"
    assert old.epoch == 2
    assert old.last_seq == new.last_seq == 5
    assert cluster.nodes["n1"].shards["S1"] == cluster.nodes["n3"].shards["S1"]


def test_write_with_an_old_epoch_is_rejected():
    cluster = build_cluster(SONGS)
    crash(cluster, "n1")
    cluster.scheduler.run_until(3000)  # n3 is now S1's primary, epoch 2
    new_primary = cluster.nodes["n3"]
    new_primary.transport = RecordingTransport()
    new_primary.on_message({"type": "put", "from": "c1", "write_id": 99, "shard": "S1", "epoch": 1,
                            "coord_epoch": 1, "song": S1_UPLOADS[0], "wait_for": []})

    reply = new_primary.transport.sent[0][1]
    assert reply["status"] == "stale_epoch"
    assert S1_UPLOADS[0]["id"] not in new_primary.shards["S1"]


def test_sync_mode_loses_no_acked_write_when_the_primary_crashes():
    cluster = build_cluster(SONGS, ack_mode="sync")
    writes = {}

    def upload(song):
        writes[cluster.coordinator.put(song)] = song

    for i, song in enumerate(UPLOADS[:100]):
        cluster.scheduler.call_later(200 + i * 20, lambda song=song: upload(song))
    cluster.scheduler.call_later(1000, lambda: crash(cluster, "n1"))
    cluster.scheduler.run_until(6000)

    finished = cluster.coordinator.finished_writes
    acked = [song for write_id, song in writes.items() if finished[write_id] == "ok"]
    for song in acked:
        shard = shard_for(song["id"], 3)
        primary = cluster.coordinator.shard_map[shard][0]
        assert song["id"] in cluster.nodes[primary].shards[shard]


def test_replica_catches_up_after_lost_messages():
    cluster = build_cluster(SONGS)
    loss = lose_messages(cluster, 0.2)
    for i, song in enumerate(UPLOADS[:60]):
        cluster.scheduler.call_later(100 + i * 20, lambda song=song: cluster.coordinator.put(song))
    cluster.scheduler.run_until(2000)
    remove_fault(cluster, loss)
    for i, song in enumerate(UPLOADS[60:80]):  # the next writes show each replica its gap
        cluster.scheduler.call_later(100 + i * 20, lambda song=song: cluster.coordinator.put(song))
    cluster.scheduler.run_until(5000)

    for shard, (primary, replica) in cluster.coordinator.shard_map.items():
        assert cluster.nodes[primary].shards[shard] == cluster.nodes[replica].shards[shard]


def test_standby_takes_over_when_c1_crashes():
    cluster = build_cluster(SONGS)
    crash(cluster, "c1")
    cluster.scheduler.run_until(3000)
    standby = cluster.standby
    write_id = standby.put(UPLOADS[0])
    query_id = standby.search(SONGS[0]["vector"], 5)
    cluster.scheduler.run_until(4000)

    assert standby.role == "active"
    assert standby.coord_epoch == 2
    assert standby.finished_writes[write_id] == "ok"
    assert standby.finished[query_id]["missing_shards"] == []


def test_returning_c1_steps_down():
    cluster = build_cluster(SONGS)
    crash(cluster, "c1")
    cluster.scheduler.run_until(3000)
    recover(cluster, "c1")
    cluster.scheduler.run_until(4000)

    write_id = cluster.coordinator.put(UPLOADS[0])

    assert cluster.coordinator.role == "standby"
    assert cluster.coordinator.finished_writes[write_id] == "not_active"  # ends at once, nothing sent


def test_new_coordinator_rebuilds_the_shard_map_from_the_nodes():
    cluster = build_cluster(SONGS)
    crash(cluster, "n1")
    cluster.scheduler.run_until(3000)  # c1 promotes n3 for S1
    crash(cluster, "c1")
    # c2 takes over about 2 s after c1 goes silent, with the old shard map (n1 first for S1),
    # and rebuilds once n1, which sends no pong, is dead to it too
    cluster.scheduler.run_until(9000)

    assert cluster.standby.ready
    assert cluster.standby.shard_map["S1"][0] == "n3"
    assert cluster.standby.shard_epochs["S1"] == 2