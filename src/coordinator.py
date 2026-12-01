"""Coordinator: sends queries to shards, merges the replies, tracks node health."""
import zlib
from dataclasses import dataclass, field

from dslabs.protocols import Message, Scheduler, Transport


def shard_for(song_id, num_shards):
    """Return the id of the shard that holds a song, such as "S2".

    Uses crc32 instead of hash() because hash() gives a different result on
    each run of Python.
    """
    return f"S{zlib.crc32(song_id.encode()) % num_shards + 1}"


@dataclass
class Coordinator:
    """Receives queries, sends each one to the shards and merges the replies.

    Each shard can be stored on several nodes (shard_map, primary first). For
    each query the coordinator asks one node per shard. It pings all nodes on
    a timer and marks each node alive, suspected or dead by how long the node
    has been silent. A query ends when every shard answered or after
    query_timeout_ms.
    A write goes to the primary of the song's shard, which orders it and
    sends it on to the replicas.  
    When a primary goes dead, the coordinator promotes the replica with the
    highest last_seq and raises the shard's epoch. When a node comes back
    after being dead, it is told to follow the current primary and catch up.
    A shard copy that has not answered a search after retry_after_ms is
    asked again on its next copy.
    """

    node_id: str
    peers: list[str]
    transport: Transport
    scheduler: Scheduler
    shard_map: dict[str, list[str]] = field(default_factory=dict)  # shard -> nodes holding it, primary first
    query_timeout_ms: int = 1000
    pending: dict[int, dict] = field(default_factory=dict)   # query_id -> query still waiting
    finished: dict[int, dict] = field(default_factory=dict)  # query_id -> final answer
    next_query_id: int = 1
    heartbeat_ms: int = 500
    suspect_after_ms: int = 1000  # silent this long: suspected
    dead_after_ms: int = 2000     # silent this long: dead
    last_heard: dict[str, int] = field(default_factory=dict)  # node -> time of its last pong
    status: dict[str, str] = field(default_factory=dict)      # node -> alive / suspected / dead
    write_timeout_ms: int = 1000
    pending_writes: dict[int, dict] = field(default_factory=dict)   # write_id -> write still waiting
    finished_writes: dict[int, str] = field(default_factory=dict)   # write_id -> final status
    next_write_id: int = 1
    shard_epochs: dict[str, int] = field(default_factory=dict)  # shard -> epoch of its current primary
    reports: dict[str, dict] = field(default_factory=dict)  # node -> shard report from its last pong
    coord_epoch: int = 1
    retry_after_ms: int = 500  # silent this long: ask another copy of the shard


    def search(self, vector, k):
        """Start a query and return its query id.

        Sends the search to one node per shard. The answer appears in
        self.finished[query_id] when all shards reply or the timeout passes.

        Args:
            vector: the query vector.
            k: number of songs to return.
        """
        query_id = self.next_query_id
        self.next_query_id += 1

        # one node per shard: alive first, else suspected
        chosen = {}
        for shard, nodes in self.shard_map.items():
            node = self.pick_node(nodes)
            if node is not None:
                chosen[shard] = node
        skipped = sorted(set(self.shard_map) - set(chosen))
        self.pending[query_id] = {"k": k, "waiting_for": set(chosen), "skipped": skipped,
                                  "hits": [], "errors": {}, "vector": vector, "asked": dict(chosen)}

        if not chosen:
            self.finish(query_id)  # no node to ask for any shard
            return query_id

        for shard, node in chosen.items():
            self.transport.send(node, {
                "type": "search", "query_id": query_id, "shard": shard, "vector": vector, "k": k,
            })

        def timeout():
            self.finish(query_id)
        
        def retry():
            self.retry_on_next_copy(query_id)
        self.pending[query_id]["cancel_timeout"] = self.scheduler.call_later(self.query_timeout_ms, timeout)
        self.pending[query_id]["cancel_retry"] = self.scheduler.call_later(self.retry_after_ms, retry)
        
        return query_id
    
           

    def retry_on_next_copy(self, query_id):
        """Ask the next copy of every shard that has not answered yet (D9).

        Runs once per query, retry_after_ms after it started. The first reply
        for a shard counts, from either copy.
        """
        query = self.pending.get(query_id)
        if query is None:
            return
        for shard in query["waiting_for"]:
            others = [node for node in self.shard_map[shard]
                        if node != query["asked"][shard] and self.status.get(node, "alive") != "dead"]
            if others:
                query["asked"][shard] = others[0]
                self.transport.send(others[0], {"type": "search", "query_id": query_id, "shard": shard,
                                                "vector": query["vector"], "k": query["k"]})

    def put(self, song):
        """Start adding a song and return its write id.

        The final status appears in self.finished_writes[write_id]: ok,
        exists, timeout or retry_later.

        Args:
            song: dict with "id" and "vector".
        """
        return self.send_write({"type": "put", "song": song}, song["id"])

    def delete(self, song_id):
        """Start deleting a song and return its write id.

        The final status appears in self.finished_writes[write_id]: ok,
        not_found, timeout or retry_later.
        """
        return self.send_write({"type": "delete", "song_id": song_id}, song_id)

    def send_write(self, msg, song_id):
        """Send a write to the primary of the song's shard.

        If the primary is not alive, the write ends at once with
        "retry_later". Otherwise it ends with the primary's write_result or
        with "timeout" after write_timeout_ms. wait_for lists the shard's
        alive copies: in sync mode the primary answers once they all acked.

        Args:
            msg: the put or delete message, without write_id and shard.
            song_id: id of the song the write is about.
        """
        write_id = self.next_write_id
        self.next_write_id += 1
        shard = shard_for(song_id, len(self.shard_map))
        primary = self.shard_map[shard][0]
        if self.status.get(primary, "alive") != "alive":
            self.finished_writes[write_id] = "retry_later"
            return write_id

        alive_copies = [node for node in self.shard_map[shard] if self.status.get(node, "alive") == "alive"]
        msg.update({"write_id": write_id, "shard": shard, "wait_for": alive_copies,
                    "epoch": self.shard_epochs.get(shard, 1), "coord_epoch": self.coord_epoch})
        self.transport.send(primary, msg)

        def timeout():
            self.finish_write(write_id, "timeout")

        self.pending_writes[write_id] = {"cancel_timeout": self.scheduler.call_later(self.write_timeout_ms, timeout)}
        return write_id

    def finish_write(self, write_id, status):
        """End a write and store its status. The first result counts; later ones are ignored."""
        write = self.pending_writes.pop(write_id, None)
        if write is None:
            return  # already finished
        write["cancel_timeout"]()
        self.finished_writes[write_id] = status

    def pick_node(self, nodes):
        """Return the node to ask for a shard.

        Args:
            nodes: nodes that hold the shard, primary first.

        Returns:
            The first alive node. If none is alive, the first suspected node.
            If all are dead, None.
        """
        for wanted in ("alive", "suspected"):
            for node in nodes:
                if self.status.get(node, "alive") == wanted:
                    return node
        return None

    def on_message(self, msg: Message) -> None:
        """Handle a results, write_result or pong message. Raises ValueError for other types."""
        if msg["type"] == "results":
            self.handle_results(msg)
        elif msg["type"] == "write_result":
            self.finish_write(msg["write_id"], msg["status"])
        elif msg["type"] == "pong":
            self.last_heard[msg["from"]] = self.scheduler.now_ms()
            if "shards" in msg:
                self.reports[msg["from"]] = msg["shards"]
            self.check_nodes()
        else:
            raise ValueError(f"Unknown message type in {msg!r}")

    def handle_results(self, msg):
        """Add one shard's reply to its query.

        Finishes the query when every shard has replied. Ignores replies for
        queries that finished and second replies for a shard.
        """
        query = self.pending.get(msg["query_id"])
        if query is None:
            return  # late reply; the query is finished
        if msg["shard"] not in query["waiting_for"]:
            return  # this shard already answered from another copy
        query["waiting_for"].discard(msg["shard"])
        if "error" in msg:
            query["errors"][msg["shard"]] = msg["error"]
        else:
            query["hits"].extend(msg["hits"])
        if not query["waiting_for"]:
            query["cancel_timeout"]()
            query["cancel_retry"]()
            self.finish(msg["query_id"])

    def finish(self, query_id):
        """End a query and store its answer in self.finished.

        The answer is a dict with:
            hits: top k songs from the replies, as [song_id, distance].
            missing_shards: shards with no reply or no node to ask.
            errors: {shard: error text} from nodes that replied with an error.
        """
        query = self.pending.pop(query_id, None)
        if query is None:
            return
        merged = sorted(query["hits"], key=lambda hit: (hit[1], hit[0]))[: query["k"]]
        self.finished[query_id] = {
            "hits": merged,
            "missing_shards": sorted(set(query["waiting_for"]) | set(query["skipped"])),
            "errors": query["errors"],
        }

    def brief_state(self):
        """Return node status, query counts and write counts for the viewer."""
        return {"nodes": dict(self.status), "waiting": len(self.pending), "done": len(self.finished),
                "writes waiting": len(self.pending_writes), "writes done": len(self.finished_writes),
                "primaries": {shard: f"{nodes[0]} e{self.shard_epochs.get(shard, 1)}"
                              for shard, nodes in self.shard_map.items()}}

    def start(self):
        """Mark every node alive and start the heartbeat."""
        for node in {node for nodes in self.shard_map.values() for node in nodes}:
            self.last_heard[node] = self.scheduler.now_ms()
            self.status[node] = "alive"
        self.heartbeat()

    def heartbeat(self):
        """Ping every node, update node status and schedule the next heartbeat."""
        for node in self.last_heard:
            self.transport.send(node, {"type": "ping", "coord_epoch": self.coord_epoch})
        self.check_nodes()
        self.scheduler.call_later(self.heartbeat_ms, self.heartbeat)

    def check_nodes(self):
        """Update each node's status from the time since its last pong.

        Silent for suspect_after_ms: suspected. Silent for dead_after_ms: dead.
        Otherwise alive. Each change is logged. A node that goes dead may need
        a new primary for its shards; a node that comes back from dead is told
        to follow the current primaries.
        """
        now = self.scheduler.now_ms()
        went_dead, came_back = [], []
        for node, heard in self.last_heard.items():
            silent = now - heard
            if silent >= self.dead_after_ms:
                new_status = "dead"
            elif silent >= self.suspect_after_ms:
                new_status = "suspected"
            else:
                new_status = "alive"
            if new_status != self.status[node]:
                self.transport.note(f"{node}: {self.status[node]} -> {new_status}")
                if new_status == "dead":
                    went_dead.append(node)
                elif self.status[node] == "dead":
                    came_back.append(node)
                self.status[node] = new_status
        for node in went_dead:
            self.on_node_dead(node)
        for node in came_back:
            self.on_node_back(node)

    def on_node_dead(self, node):
        """Fail over every shard whose primary is the node that went dead."""
        for shard, nodes in self.shard_map.items():
            if nodes[0] == node:
                self.fail_over(shard)

    def on_node_back(self, node):
        """Tell a node that came back to follow the current primary of each shard it holds.

        If a shard was left with no live primary, this node may be the one to promote.
        """
        for shard, nodes in self.shard_map.items():
            if node not in nodes:
                continue
            if self.status[nodes[0]] == "dead":
                self.fail_over(shard)
            elif nodes[0] != node:
                self.transport.send(node, {"type": "follow", "shard": shard, "primary": nodes[0],
                                           "coord_epoch": self.coord_epoch})

    def fail_over(self, shard):
        """Promote the alive copy of shard with the highest last_seq.

        The new primary gets epoch + 1 and moves to the front of shard_map.
        If no copy is alive, the shard keeps its dead primary and writes to it
        get "retry_later" until a copy comes back.
        """
        nodes = self.shard_map[shard]
        candidates = [node for node in nodes if self.status.get(node) == "alive"]
        if not candidates:
            self.transport.note(f"{shard}: no live copy to promote")
            return

        def last_seq(node):
            return self.reports.get(node, {}).get(shard, {}).get("last_seq", -1)

        new_primary = max(candidates, key=last_seq)
        epoch = self.shard_epochs.get(shard, 1) + 1
        others = [node for node in nodes if node != new_primary]
        self.shard_map[shard] = [new_primary] + others
        self.shard_epochs[shard] = epoch
        self.transport.send(new_primary, {"type": "promote", "shard": shard, "epoch": epoch,
                                          "replicas": others, "coord_epoch": self.coord_epoch})
        self.transport.note(f"{shard}: promote {new_primary}, epoch {epoch}")

