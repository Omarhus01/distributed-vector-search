"""Tests for our animated viewer."""
import json

from src.playground import UPLOADS, add_song, crash, start_cluster, wait
from src.viewer import viewer_html


def test_viewer_embeds_the_run_and_what_the_coordinator_saw():
    cluster = start_cluster()
    add_song(cluster, UPLOADS[0])
    crash(cluster, "n1")
    wait(cluster, 3000)

    page = viewer_html(cluster.scheduler.trace, "failover_primary")

    assert "<title>n1, the primary of S1, crashes" in page
    assert "__DATA__" not in page
    data = json.loads(page.split("const DATA = ")[1].split(";\nconst run")[0].replace("<\\/", "</"))
    assert ["n1", "crashed"] in [[e["node"], e["text"]] for e in data["run"]["events"] if e["kind"] == "note"]
    assert data["seen"]["n1"][-1][2] == "dead"
    assert data["really"]["n1"][-1][2] == "crashed"