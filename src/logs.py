"""Save what happened in a run: the viewer, a readable log, and the same log as JSON.

Every script calls save_run once per scenario. The readable log starts with a summary
(how long the run lasted, how many messages were sent, delivered and dropped, and every
crash, fault, status change and promotion), then lists every event in time order.
"""
from collections import Counter
from pathlib import Path

from src.log_plots import draw_timeline, save_diagrams
from src.viewer import save_viewer

RESULTS_DIR = Path("results")
LOG_DIR = Path("logs")


def summary(trace, name):
    """Return the summary at the top of a readable log."""
    run = trace.to_dict()
    events = run["events"]
    kinds = Counter(event["kind"] for event in events)
    sent = Counter(event["msg"]["type"] for event in events if event["kind"] == "send")
    drops = Counter(event["rule"] for event in events if event["kind"] == "drop")
    requests = Counter(event["text"].split(":")[0] for event in events if event["kind"] == "client")
    notes = [event for event in events if event["kind"] == "note"]
    lines = [
        f"scenario: {name}",
        f"simulated time: {run['end_ms']} ms",
        f"nodes: {', '.join(run['nodes'])}",
        f"messages: {kinds['send']} sent, {kinds['deliver']} delivered, {kinds['drop']} dropped",
        "sent by type: " + ", ".join(f"{kind} {count}" for kind, count in sent.most_common()),
        "dropped because: " + (", ".join(f"{rule} {count}" for rule, count in drops.most_common()) or "nothing dropped"),
        "client requests: " + (", ".join(f"{kind} {count}" for kind, count in requests.most_common()) or "none"),
        "",
        "what happened (crashes, faults, status changes, promotions):",
    ]
    lines += [f"  {event['t_ms']:>6} ms  {event['node']:<3} {event['text']}" for event in notes] or ["  nothing"]
    return "\n".join(lines)


def save_run(cluster, name):
    """Save the viewer to results/<name>.html, the log to logs/<name>.log and logs/<name>.json,
    and its pictures to logs/<name>_timeline.png, logs/<name>_diagram_full.svg and
    logs/<name>_diagram_zoom.svg.

    Returns:
        The path of the viewer.
    """
    trace = cluster.scheduler.trace
    RESULTS_DIR.mkdir(exist_ok=True)
    LOG_DIR.mkdir(exist_ok=True)
    viewer = save_viewer(trace, RESULTS_DIR / f"{name}.html", name)
    trace.save_json(LOG_DIR / f"{name}.json")
    log = f"{summary(trace, name)}\n\nevery event, in time order:\n{trace.timeline()}\n"
    (LOG_DIR / f"{name}.log").write_text(log, encoding="utf-8")
    run = trace.to_dict()
    draw_timeline(run, name, LOG_DIR / f"{name}_timeline.png")
    save_diagrams(trace, run, LOG_DIR / f"{name}_diagram_full.svg", LOG_DIR / f"{name}_diagram_zoom.svg")
    return viewer