"""Our own animated viewer of a run, in the style of the Raft visualization.

Nodes are circles. Messages are dots that move between them, colored by kind, and a
dropped message turns into a red cross. Hover a message to read everything in it,
with song names, and click it to pin those details on the side. The ring around a
node shows what the coordinator in charge thinks of it, and an arc grows while the
coordinator hears nothing from it. A banner says which faults are on, a list on the
side tells what happened in plain words, and markers on the time slider jump to the
key moments.

The page reads the same trace as the logs and needs no internet connection.
"""
import json
from pathlib import Path

from src.log_plots import KIND_COLORS, KINDS, TITLES, network_faults, node_rows

TEMPLATE = Path(__file__).with_name("viewer.html")
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def song_names(events):
    """Return {song id: name} for every song id that appears in the run's messages."""
    known = {}
    for name in ("songs", "uploads"):
        path = DATA_DIR / f"{name}.json"
        if path.exists():
            known.update({song["id"]: song.get("name", song["id"]) for song in json.loads(path.read_text(encoding="utf-8"))})
    names = {}
    for event in events:
        if event["kind"] != "send":
            continue
        msg = event["msg"]
        if "song" in msg and isinstance(msg["song"], dict):
            names[msg["song"]["id"]] = msg["song"].get("name") or known.get(msg["song"]["id"], msg["song"]["id"])
        ids = [msg.get("song_id"), msg.get("entry", {}).get("song_id")]
        ids += [entry.get("song_id") for entry in msg.get("entries", [])]
        ids += [hit[0] for hit in msg.get("hits", [])]
        for song_id in ids:
            if song_id and song_id not in names:
                names[song_id] = known.get(song_id, song_id)
    return names


def heard_times(events):
    """For each coordinator, the times it received a message from each node, which resets that node's silence."""
    heard = {"c1": {}, "c2": {}}
    for event in events:
        if event["kind"] == "deliver" and event["to"] in heard:
            heard[event["to"]].setdefault(event["frm"], []).append(event["t_ms"])
    return heard


def viewer_html(trace, name, dead_ms=2000):
    """Return the viewer page for a trace, as one self-contained HTML string."""
    run = trace.to_dict()
    really, seen, _ = node_rows(run["events"], run["nodes"], run["end_ms"])
    slow_ms = {event["node"]: int(event["text"].split()[3])
               for event in run["events"] if event["kind"] == "note" and event["text"].startswith("slowed down by")}
    data = {
        "title": TITLES.get(name, name.replace("_", " ")),
        "run": run,
        "really": really,
        "seen": seen,
        "faults": network_faults(run["events"], run["end_ms"]),
        "pongs": heard_times(run["events"]),
        "names": song_names(run["events"]),
        "slow_ms": slow_ms,
        "dead_ms": dead_ms,
        "kinds": KINDS,
        "kind_colors": KIND_COLORS,
    }
    page = TEMPLATE.read_text(encoding="utf-8")
    page = page.replace("__TITLE__", data["title"]).replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    return page


def save_viewer(trace, path, name):
    """Write the viewer page for a trace to path and return the path."""
    path = Path(path)
    path.write_text(viewer_html(trace, name), encoding="utf-8")
    return path