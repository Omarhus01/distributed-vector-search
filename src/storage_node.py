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
    epoch: int = 1                # goes up by one each time the shard gets a new primary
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
    
    When a primary dies, the coordinator promotes a replica with a higher
    epoch. Messages with an older epoch are rejected, and a node that falls
    behind asks its primary to catch it up. coord_epoch does the same for
    coordinators: a node rejects orders from a coordinator older than the
    newest one it has heard from.
    """

    node_id: str
    peers: list[str]
    transport: Transport
    scheduler: Scheduler
    shards: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    shard_states: dict[str, ShardState] = field(default_factory=dict)
    ack_mode: str = "async"
    replication_delay_ms: int = 100  # async only: how long the primary waits before sending a write on
    coord_epoch: int = 0  # the epoch of the newest coordinator this node has heard from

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
        reply. Put, delete, replicate and replicate_ack are writes. Promote,
        follow, catch_up and catch_up_reply are failover. Raises ValueError
        for other message types.
        """
        if msg["type"] == "search":
            self.handle_search(msg)
        elif msg["type"] == "ping":
            if self.from_old_coordinator(msg):
                return
            self.transport.send(msg["from"], {"type": "pong", "shards": self.shard_report()})
        elif msg["type"] in ("put", "delete"):
            self.handle_write(msg)
        elif msg["type"] == "replicate":
            self.handle_replicate(msg)
        elif msg["type"] == "replicate_ack":
            self.handle_replicate_ack(msg)
        elif msg["type"] == "promote":
            self.handle_promote(msg)
        elif msg["type"] == "follow":
            self.handle_follow(msg)
        elif msg["type"] == "catch_up":
            self.handle_catch_up(msg)
        elif msg["type"] == "catch_up_reply":
            self.handle_catch_up_reply(msg)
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
        changes nothing. A write from an old coordinator, to a node that is
        not the primary, or with another epoch than the shard's is rejected.
        """
        shard = msg["shard"]
        if self.from_old_coordinator(msg):
            self.send_write_result(msg["from"], msg["write_id"], shard, "stale_coord")
            return
        state = self.shard_states.get(shard)
        if state is None or state.role != "primary":
            self.send_write_result(msg["from"], msg["write_id"], shard, "not_primary")
            return
        if msg["epoch"] != state.epoch:
            self.send_write_result(msg["from"], msg["write_id"], shard, "stale_epoch")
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
        last_seq is applied. A message from an older epoch is ignored. A
        newer epoch or a gap in the log makes the replica ask to catch up.
        """
        shard = msg["shard"]
        state = self.shard_states[shard]
        if msg["epoch"] < state.epoch:
            # the primary is old, ignore it
            return
        if msg["epoch"] > state.epoch:
            self.ask_catch_up_request(shard, msg["from"])  #  a new primary: our log may differ from its log
            return
        entry = msg["entry"]
        if entry["seq"] > state.last_seq:
            state.held_back[entry["seq"]] = entry
        while state.last_seq + 1 in state.held_back:
            self.apply(shard, state.held_back.pop(state.last_seq + 1))
        if state.held_back:
            self.ask_catch_up(shard, msg["from"])  # we are missing an entry, ask the primary for it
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

    def from_old_coordinator(self, msg):
        """Return True, and tell the sender, if msg comes from an older coordinator.

        Otherwise remember the sender's coord_epoch if it is newer.
        """
        coord_epoch = msg.get("coord_epoch", 0)
        if coord_epoch < self.coord_epoch:
            self.transport.send(msg["from"], {"type": "stale_coord", "coord_epoch": self.coord_epoch})
            return True
        self.coord_epoch = coord_epoch
        return False

    def shard_report(self):
        """Return {shard_id: {role, epoch, last_seq}}, sent in every pong."""
        return {shard_id: {"role": state.role, "epoch": state.epoch, "last_seq": state.last_seq}
                for shard_id, state in self.shard_states.items()}

    def handle_promote(self, msg):
        """Become the shard's primary for a new epoch.

        Keeps the songs and the log as they are and keeps counting seq from
        last_seq. Entries held back from the old primary are dropped.
        """
        if self.from_old_coordinator(msg):
            return
        state = self.shard_states[msg["shard"]]
        if msg["epoch"] <= state.epoch:
            return  # a repeat of a promotion we already have
        state.role = "primary"
        state.epoch = msg["epoch"]
        state.replicas = list(msg["replicas"])
        state.held_back.clear()
        self.transport.note(f"{msg['shard']}: promoted to primary, epoch {state.epoch}")

    def handle_follow(self, msg):
        """Become, or stay, a replica of msg["primary"] and ask it to catch us up.

        Sent to a node that comes back after being dead, including an old
        primary. Sync writes it was still waiting on are dropped: the
        coordinator has timed them out.
        """
        if self.from_old_coordinator(msg):
            return
        shard = msg["shard"]
        state = self.shard_states[shard]
        if state.role == "primary":
            self.transport.note(f"{shard}: demoted to replica of {msg['primary']}")
        state.role = "replica"
        state.replicas = []
        state.waiting_acks.clear()
        self.ask_catch_up(shard, msg["primary"])

    def ask_catch_up(self, shard, primary):
        """Ask the primary for the log entries this node is missing."""
        state = self.shard_states[shard]
        self.transport.send(primary, {"type": "catch_up", "shard": shard,
                                      "epoch": state.epoch, "last_seq": state.last_seq})

    def handle_catch_up(self, msg):
        """Send a replica the log entries it is missing, as the primary.

        Same epoch: the entries after its last_seq. Older epoch: the whole
        log, because its log may hold entries this primary never had.
        """
        state = self.shard_states[msg["shard"]]
        if state.role != "primary":
            return
        full = msg["epoch"] != state.epoch
        entries = state.log if full else [entry for entry in state.log if entry["seq"] > msg["last_seq"]]
        self.transport.send(msg["from"], {"type": "catch_up_reply", "shard": msg["shard"],
                                          "epoch": state.epoch, "entries": entries, "full": full})

    def handle_catch_up_reply(self, msg):
        """Apply the entries the primary sent and take its epoch.

        A full reply rebuilds the shard from the base songs plus the
        primary's log. That throws away writes the old primary never sent on.
        """
        shard = msg["shard"]
        state = self.shard_states[shard]
        if msg["epoch"] < state.epoch:
            return
        if msg["full"]:
            self.shards[shard] = dict(state.base)
            state.log = []
            state.last_seq = 0
            state.held_back.clear()
        for entry in msg["entries"]:
            if entry["seq"] > state.last_seq:
                state.held_back[entry["seq"]] = entry
        while state.last_seq + 1 in state.held_back:
            self.apply(shard, state.held_back.pop(state.last_seq + 1))
        state.epoch = msg["epoch"]
        self.transport.send(msg["from"], {"type": "replicate_ack", "shard": shard, "seq": state.last_seq})
    
    def brief_state(self):
        """Return {shard_id: "role, epoch, songs, seq"} for the viewer."""
        return {shard_id: f"{state.role} e{state.epoch}, {len(self.shards[shard_id])} songs, "
                        f"seq {state.last_seq}"
                for shard_id, state in self.shard_states.items()}