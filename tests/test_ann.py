import json
from pathlib import Path

import numpy as np

from scripts.run_ann import build_shards, search_shards

SONGS = json.loads(Path("data/songs.json").read_text())
QUERIES = json.loads(Path("data/queries.json").read_text())


def test_sharded_flat_index_finds_the_true_top_5():
    ids = np.array([song["id"] for song in SONGS])
    vectors = np.array([song["vector"] for song in SONGS], dtype="float32")
    shards = build_shards("flat", ids, vectors)

    for query in QUERIES:
        hits = search_shards(shards, np.array(query["vector"], dtype="float32"))
        assert [song_id for _, song_id in hits] == [song_id for song_id, _ in query["true_top_k"]]