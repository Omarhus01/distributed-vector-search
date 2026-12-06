"""Tests for saving a run's viewer and logs."""
import json

from src import logs
from src.playground import UPLOADS, add_song, crash, start_cluster, wait


def test_save_run_writes_the_viewer_a_readable_log_and_json(tmp_path, monkeypatch):
    monkeypatch.setattr(logs, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(logs, "LOG_DIR", tmp_path / "logs")
    cluster = start_cluster()
    add_song(cluster, UPLOADS[0])
    crash(cluster, "n2")
    wait(cluster, 3000)

    viewer = logs.save_run(cluster, "test_run")

    assert viewer.exists()
    text = (tmp_path / "logs" / "test_run.log").read_text(encoding="utf-8")
    assert text.startswith("scenario: test_run")
    assert "client requests: upload 1" in text
    assert "n2  crashed" in text
    events = json.loads((tmp_path / "logs" / "test_run.json").read_text())["events"]
    assert any(event["kind"] == "note" and event["text"] == "crashed" for event in events)