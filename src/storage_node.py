"""Storage node: holds shards of songs, answers searches and applies writes."""
from dataclasses import dataclass, field

from dslabs.protocols import Message, Scheduler, Transport

from src.similarity import top_k


@dataclass
class ShardState:
    """What a node knows about its copy of one shard, besides the songs.

    The primary gives every write a sequence number (seq) and appends it to
    the log. Replicas apply log entries in seq order.
    """

    role: str                     # "primary" or "replica"
    replicas: list[str]           # other nodes holding this shard (the primary sends writes to them)
    base: dict[str, list[float]]  # songs loaded at startup; the log holds only later writes
    epoch: int = 1
    log: list[dict] = field(default_factory=list)
    last_seq: int = 0
    held_back: dict[int, dict] = field(default_factory=dict)       # seq -> entry that arrived early
    waiting_acks: dict[int, dict] = field(default_factory=dict)    # seq -> sync write waiting for acks


@dataclass
class StorageNode:
    """A node that stores shards and answers search, write and ping messages.

    A shard is one slice of the song collection, stored as {song_id: vector}.
    A node can hold several shards: its own and copies of other nodes' shards.
    For each shard the node is either the primary, which orders and accepts
    writes, or a replica, which applies the primary's writes in order.

    ack_mode decides when the primary answers a write:
        async: once the primary has logged and applied it. The primary sends
            the write on to the replicas replication_delay_ms later.
        sync: once every replica in the write's wait_for list has acked it.
    """

    node_id: str
    peers: list[str]
    transport: Transport
    scheduler: Scheduler
    shards: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    shard_states: dict[str, ShardState] = field(default_factory=dict)
    ack_mode: str = "async"
    replication_delay_ms: int = 100  # async only: how long the primary waits before sending a write on

    def load_shard(self, shard_id, songs, role="primary", replicas=()):
        """Store a shard on this node.

        Args:
            shard_id: name of the shard, such as "S1".
            songs: dict of {song_id: vector}.
            role: "primary" or "replica".
            replicas: the other nodes holding this shard.
        """
        self.shards[shard_id] = dict(songs)
        self.shard_states[shard_id] = ShardState(role=role, replicas=list(replicas), base=dict(songs))

    def on_message(self, msg: Message) -> None:
        """Handle a message from the network.

        A search message gets a results reply. A ping message gets a pong
        reply. Put, delete, replicate and replicate_ack are writes. Raises
        ValueError for other message types.
        """
        if msg["type"] == "search":
            self.handle_search(msg)
        elif msg["type"] == "ping":
            self.transport.send(msg["from"], {"type": "pong"})
        elif msg["type"] in ("put", "delete"):
            self.handle_write(msg)
        elif msg["type"] == "replicate":
            self.handle_replicate(msg)
        elif msg["type"] == "replicate_ack":
            self.handle_replicate_ack(msg)
        else:
            raise ValueError(f"Unknown message type in {msg!r}")

    def handle_search(self, msg):
        """Search one shard and send the result to the sender.

        The reply holds the top k songs of the shard. If this node does not
        hold the shard, the reply holds an error text instead.
        """
        reply = {"type": "results", "query_id": msg["query_id"], "shard": msg["shard"]}
        if msg["shard"] not in self.shards:
            # an empty reply would hide a wrong shard id, so send an error
            reply["error"] = f"{self.node_id} does not hold {msg['shard']}"
        else:
            reply["hits"] = top_k(msg["vector"], self.shards[msg["shard"]], msg["k"])
        self.transport.send(msg["from"], reply)

    def handle_write(self, msg):
        """Accept a put or delete as the shard's primary.

        Checks the write, gives it the next seq, logs and applies it, and
        sends it to every replica. Adding a song that exists returns "exists",
        deleting a missing song returns "not_found", so a retried write
        changes nothing.
        """
        shard = msg["shard"]
        state = self.shard_states.get(shard)
        if state is None or state.role != "primary":
            self.send_write_result(msg["from"], msg["write_id"], shard, "not_primary")
            return

        songs = self.shards[shard]
        if msg["type"] == "put":
            if msg["song"]["id"] in songs:
                self.send_write_result(msg["from"], msg["write_id"], shard, "exists")
                return
            entry = {"seq": state.last_seq + 1, "op": "put",
                     "song_id": msg["song"]["id"], "vector": msg["song"]["vector"]}
        else:
            if msg["song_id"] not in songs:
                self.send_write_result(msg["from"], msg["write_id"], shard, "not_found")
                return
            entry = {"seq": state.last_seq + 1, "op": "delete", "song_id": msg["song_id"]}

        self.apply(shard, entry)
        if self.ack_mode == "async":
            # async replication runs in the background, so replicas lag behind the primary
            self.scheduler.call_later(self.replication_delay_ms, lambda: self.send_to_replicas(shard, entry))
        else:
            self.send_to_replicas(shard, entry)

        waiting = set(msg["wait_for"]) - {self.node_id}
        if self.ack_mode == "async" or not waiting:
            self.send_write_result(msg["from"], msg["write_id"], shard, "ok")
        else:
            state.waiting_acks[entry["seq"]] = {"write_id": msg["write_id"], "reply_to": msg["from"],
                                                "waiting": waiting}

    def send_to_replicas(self, shard, entry):
        """Send one log entry to every replica of the shard."""
        state = self.shard_states[shard]
        for replica in state.replicas:
            self.transport.send(replica, {"type": "replicate", "shard": shard,
                                        "epoch": state.epoch, "entry": entry})

    def apply(self, shard, entry):
        """Append a log entry and change the songs it names."""
        state = self.shard_states[shard]
        if entry["op"] == "put":
            self.shards[shard][entry["song_id"]] = entry["vector"]
        else:
            self.shards[shard].pop(entry["song_id"], None)
        state.log.append(entry)
        state.last_seq = entry["seq"]

    def handle_replicate(self, msg):
        """Apply the primary's writes in seq order, as a replica.

        An entry that arrives before the ones it follows waits in held_back.
        The ack carries last_seq, which tells the primary every entry up to
        last_seq is applied.
        """
        shard = msg["shard"]
        state = self.shard_states[shard]
        entry = msg["entry"]
        if entry["seq"] > state.last_seq:
            state.held_back[entry["seq"]] = entry
        while state.last_seq + 1 in state.held_back:
            self.apply(shard, state.held_back.pop(state.last_seq + 1))
        # ack even a duplicate, in case the earlier ack was lost
        self.transport.send(msg["from"], {"type": "replicate_ack", "shard": shard, "seq": state.last_seq})

    def handle_replicate_ack(self, msg):
        """Count a replica's ack toward every sync write it covers.

        A write is answered "ok" once every node it waits for has acked.
        """
        state = self.shard_states[msg["shard"]]
        for seq in sorted(state.waiting_acks):
            if seq > msg["seq"]:
                break
            write = state.waiting_acks[seq]
            write["waiting"].discard(msg["from"])
            if not write["waiting"]:
                del state.waiting_acks[seq]
                self.send_write_result(write["reply_to"], write["write_id"], msg["shard"], "ok")

    def send_write_result(self, to, write_id, shard, status):
        """Tell the coordinator how a write ended."""
        self.transport.send(to, {"type": "write_result", "write_id": write_id,
                                 "shard": shard, "status": status})
    
    def brief_state(self):
        """Return {shard_id: "songs, seq"} for the viewer."""
        return {shard_id: f"{len(songs)} songs, seq {self.shard_states[shard_id].last_seq}"
                for shard_id, songs in self.shards.items()}