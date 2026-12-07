"""Pictures of a run, drawn from its trace: a timeline and two space-time diagrams.

The timeline shows the whole run at a glance. Each node gets two rows: what really
happened to it (up, crashed, slowed down) and what the coordinator in charge thought
of it (alive, suspected, dead). Under the nodes, a chart counts the messages sent
every 250 ms by kind, with dropped messages in red.

The space-time diagrams come from dslabs: one line per node, time running left to right,
and one arrow per message. The full one has every message of the run. The zoomed one
shows the 2.8 seconds around the first thing that went wrong, without heartbeats.
"""
import copy
import re
import sys
from collections import Counter

import matplotlib
if "ipykernel" not in sys.modules:  # in a notebook, keep its inline charts
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from dslabs.diagram import Diagram

BUCKET_MS = 250
KINDS = {  # message type -> the kind it is counted as
    "search": "searches", "results": "searches",
    "put": "uploads and replication", "write_result": "uploads and replication",
    "replicate": "uploads and replication", "replicate_ack": "uploads and replication",
    "ping": "heartbeats", "pong": "heartbeats",
    "promote": "failover and catch-up", "follow": "failover and catch-up",
    "catch_up": "failover and catch-up", "catch_up_reply": "failover and catch-up",
}
KIND_COLORS = {"searches": "#2a78d6", "uploads and replication": "#2f9e72",
               "heartbeats": "#a0aec0", "failover and catch-up": "#805ad5"}
REALLY_COLORS = {"up": "#cbd5e0", "crashed": "#1a202c", "slowed": "#dd6b20"}
SEEN_COLORS = {"alive": "#68d391", "suspected": "#f6ad55", "dead": "#e53e3e",
               "no coordinator": "#edf2f7", "standby": "#e2e8f0", "active": "#90cdf4"}
DROP_COLOR = "#c53030"
STATUS = re.compile(r"^(\w+): (\w+) -> (\w+)$")
TITLES = {
    "first_run": "A healthy cluster answers 20 searches",
    "crash_1_copies_n2_down": "1 copy of each shard: n2 crashes, then comes back",
    "crash_2_copies_n2_down": "2 copies of each shard: n2 crashes, then comes back",
    "crash_2_copies_n2_n3_down": "2 copies of each shard: n2 and n3 crash, then come back",
    "crash_3_copies_n2_n3_down": "3 copies of each shard: n2 and n3 crash, then come back",
    "slow_n2": "n2 slows down by 600 ms, but never looks dead",
    "lossy_network": "The network loses 10% of messages for a while",
    "failover_primary": "n1, the primary of S1, crashes during uploads, n3 takes over, n1 comes back as a replica",
    "failover_coordinator": "c1 crashes, c2 takes over",
    "writes_async": "Async uploads: n1 crashes in the middle of the stream",
    "writes_sync": "Sync uploads: n1 crashes in the middle of the stream",
}


def intervals(changes, end_ms, first):
    """Turn [(t_ms, state)] changes into [(start, end, state)] pieces, starting in state first."""
    pieces, start, state = [], 0, first
    for t_ms, new in sorted(changes, key=lambda change: change[0]):
        if new != state:
            pieces.append((start, t_ms, state))
            start, state = t_ms, new
    pieces.append((start, end_ms, state))
    return [piece for piece in pieces if piece[1] > piece[0]]


def node_rows(events, nodes, end_ms):
    """Return, for each node, its 'really' pieces, its 'seen as' pieces and its labeled events."""
    notes = [event for event in events if event["kind"] == "note"]
    crash_times = {}
    really, seen, labels = {}, {}, {node: [] for node in nodes}
    for node in nodes:
        changes = []
        for note in notes:
            if note["node"] != node:
                continue
            if note["text"] == "crashed":
                changes.append((note["t_ms"], "crashed"))
                crash_times.setdefault(node, note["t_ms"])
            elif note["text"] == "recovered":
                changes.append((note["t_ms"], "up"))
            elif note["text"].startswith("slowed down"):
                changes.append((note["t_ms"], "slowed"))
        for note in notes:
            if note["text"] == f"fault removed: slow({node})":
                changes.append((note["t_ms"], "up"))
        really[node] = intervals(changes, end_ms, "up")

    c1_down = crash_times.get("c1", end_ms + 1)
    takeover = next((note["t_ms"] for note in notes if note["node"] == "c2" and "taking over" in note["text"]), None)
    for node in nodes:
        if node == "c2":
            changes = [(takeover, "active")] if takeover is not None else []
            seen[node] = intervals(changes, end_ms, "standby")
            continue
        watcher = "c2" if node == "c1" else None
        changes = []
        for note in notes:
            match = STATUS.match(note["text"])
            if not match or match.group(1) != node:
                continue
            if watcher == "c2" and note["node"] == "c2":
                changes.append((note["t_ms"], match.group(3)))
            elif watcher is None:
                in_charge = (note["node"] == "c1" and note["t_ms"] < c1_down) or \
                            (note["node"] == "c2" and takeover is not None and note["t_ms"] >= takeover)
                if in_charge:
                    changes.append((note["t_ms"], match.group(3)))
        if watcher is None and node.startswith("n") and c1_down <= end_ms:
            changes.append((c1_down, "no coordinator"))
            if takeover is not None:
                changes.append((takeover, "alive"))
        seen[node] = intervals(changes, end_ms, "alive")

    for note in notes:
        text = note["text"]
        if "promoted to primary" in text:
            labels[note["node"]].append((note["t_ms"], "promoted: " + text.split(":")[0] + ", epoch " + text.split()[-1]))
        elif "demoted to replica" in text:
            labels[note["node"]].append((note["t_ms"], "demoted: " + text.split(":")[0]))
        elif "taking over" in text:
            labels["c2"].append((note["t_ms"], "takes over"))
    return really, seen, labels


def network_faults(events, end_ms):
    """Return [(start, end, label)] for faults that hit the whole network."""
    faults, open_fault = [], None
    for event in events:
        if event["kind"] != "note":
            continue
        if event["text"].startswith("network loses"):
            open_fault = (event["t_ms"], event["text"].replace("network loses", "").strip())
        elif event["text"].startswith("fault removed: drop") and open_fault:
            faults.append((open_fault[0], event["t_ms"], open_fault[1]))
            open_fault = None
    if open_fault:
        faults.append((open_fault[0], end_ms, open_fault[1]))
    return faults


def draw_timeline(run, name, path):
    """Draw the timeline of a run (a trace.to_dict()) and save it as a PNG."""
    events, nodes, end_ms = run["events"], run["nodes"], max(run["end_ms"], 1)
    really, seen, labels = node_rows(events, nodes, end_ms)

    fig, (lanes, chart) = plt.subplots(2, 1, figsize=(12, 6.8), sharex=True,
                                       gridspec_kw={"height_ratios": [3, 2], "hspace": 0.32})
    fig.suptitle(TITLES.get(name, name.replace("_", " ")), x=0.125, ha="left", fontsize=13, weight="bold")
    for start, end, label in network_faults(events, end_ms):
        lanes.axvspan(start, end, color="#fefcbf", zorder=0)
        lanes.text((start + end) / 2, len(nodes) - 0.35, f"network: {label} lost", ha="center", fontsize=9, color="#744210")

    for row, node in enumerate(reversed(nodes)):
        for start, end, state in really[node]:
            lanes.barh(row + 0.28, end - start, left=start, height=0.22, color=REALLY_COLORS[state], zorder=2)
        for start, end, state in seen[node]:
            lanes.barh(row - 0.1, end - start, left=start, height=0.42, color=SEEN_COLORS[state], zorder=2)
        for t_ms, text in labels[node]:
            lanes.plot([t_ms], [row - 0.1], marker="v", color="#1a202c", markersize=7, zorder=3)
            lanes.annotate(text, (t_ms, row - 0.1), xytext=(5, -13), textcoords="offset points", fontsize=8, zorder=4)
    lanes.set_yticks(range(len(nodes)))
    lanes.set_yticklabels(list(reversed(nodes)), fontsize=10, weight="bold")
    lanes.set_ylim(-0.6, len(nodes))
    for side in ("top", "right", "left"):
        lanes.spines[side].set_visible(False)
    lanes.tick_params(axis="y", length=0)
    legend = [Patch(color=REALLY_COLORS["up"], label="really: up"),
              Patch(color=REALLY_COLORS["crashed"], label="really: crashed"),
              Patch(color=REALLY_COLORS["slowed"], label="really: slowed down"),
              Patch(color=SEEN_COLORS["alive"], label="seen as alive"),
              Patch(color=SEEN_COLORS["suspected"], label="suspected"),
              Patch(color=SEEN_COLORS["dead"], label="dead"),
              Patch(color=SEEN_COLORS["no coordinator"], label="no coordinator in charge"),
              Patch(color=SEEN_COLORS["standby"], label="c2 on standby"),
              Patch(color=SEEN_COLORS["active"], label="c2 in charge")]
    lanes.legend(handles=legend, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=9, fontsize=8, frameon=False,
                 title="thin bar: what really happened to the node   thick bar: what the coordinator in charge thought of it",
                 title_fontsize=9, alignment="left")

    buckets = range(0, end_ms + BUCKET_MS, BUCKET_MS)
    sent = {kind: Counter() for kind in KIND_COLORS}
    drops = Counter()
    for event in events:
        bucket = event["t_ms"] // BUCKET_MS * BUCKET_MS
        if event["kind"] == "send":
            sent[KINDS.get(event["msg"]["type"], "failover and catch-up")][bucket] += 1
        elif event["kind"] == "drop":
            drops[bucket] += 1
    bottom = [0] * len(buckets)
    for kind, color in KIND_COLORS.items():
        heights = [sent[kind][bucket] for bucket in buckets]
        chart.bar(list(buckets), heights, width=BUCKET_MS * 0.9, bottom=bottom, align="edge", color=color, label=kind)
        bottom = [b + h for b, h in zip(bottom, heights)]
    if drops:
        chart.plot([bucket + BUCKET_MS / 2 for bucket in buckets], [drops[bucket] for bucket in buckets],
                   "x-", color=DROP_COLOR, markersize=5, linewidth=1.2, label="dropped")
    chart.set_ylabel(f"messages per {BUCKET_MS} ms")
    chart.set_xlabel("simulated time (ms)")
    chart.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8, frameon=False, ncol=5)
    chart.set_xlim(0, end_ms)
    for side in ("top", "right"):
        chart.spines[side].set_visible(False)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def zoom_window(run):
    """Return the (start, end) window of the zoomed diagram: around the first thing that went wrong."""
    notes = [event["t_ms"] for event in run["events"] if event["kind"] == "note"]
    start = max(0, notes[0] - 300) if notes else 0
    return start, min(run["end_ms"], start + 2800)


def save_diagrams(trace, run, full_path, zoom_path):
    """Save the full space-time diagram and the zoomed one, without heartbeats, as SVG."""
    Diagram(trace, timers=False).save(full_path)
    quiet = copy.copy(trace)
    quiet.events = [event for event in trace.events
                    if not (getattr(event, "msg", None) and event.msg.get("type") in ("ping", "pong"))]
    Diagram(quiet, t_range=zoom_window(run), timers=False, labels=False, states=False).save(zoom_path)