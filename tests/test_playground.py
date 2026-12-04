"""Tests for the notebook helpers in src/playground.py."""
from src.coordinator import shard_for
from src.playground import (UPLOADS, add_song, crash, delete_song, find_song, make_song, search,
                            start_cluster, status, wait, where_is)


def test_uploaded_song_is_found_and_repeated_writes_change_nothing():
    cluster = start_cluster()
    song = UPLOADS[0]
    assert add_song(cluster, song) == "ok"
    assert add_song(cluster, song) == "exists"
    assert search(cluster, song)["name"][0] == song["name"]
    assert delete_song(cluster, song) == "ok"
    assert delete_song(cluster, song) == "not_found"


def test_where_is_reports_the_shard_and_both_copies_after_replication():
    cluster = start_cluster()
    song = UPLOADS[1]
    add_song(cluster, song)
    wait(cluster, 500)
    place = where_is(cluster, song)
    assert place["shard"] == shard_for(song["id"], 3)
    assert sorted(place["live nodes holding it"]) == sorted([place["primary"], *place["replicas"]])


def test_async_can_lose_a_song_when_its_primary_crashes_right_after_ok_and_sync_never_does():
    lost = {"async": 0, "sync": 0}
    for mode in lost:
        for seed in range(1, 11):
            cluster = start_cluster(ack_mode=mode, seed=seed)
            song = make_song("test song", 0.8, 0.7, 0.1, 0.9, 0.55)
            assert add_song(cluster, song) == "ok"
            crash(cluster, where_is(cluster, song)["primary"])
            wait(cluster, 3000)
            if not where_is(cluster, song)["live nodes holding it"]:
                lost[mode] += 1
    assert lost["async"] > 0
    assert lost["sync"] == 0


def test_coordinator_crash_hands_over_to_c2():
    cluster = start_cluster()
    crash(cluster, "c1")
    wait(cluster, 3000)
    assert status(cluster)["coordinator"].startswith("c2")
    assert add_song(cluster, UPLOADS[2]) == "ok"


def test_find_song_says_if_a_song_is_uploaded_yet():
    table = find_song(UPLOADS[0]["name"])
    assert "not uploaded yet" in set(table["status"])