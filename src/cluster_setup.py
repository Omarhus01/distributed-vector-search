"""Build the simulated cluster: two coordinators and three storage nodes.

Each shard is stored on replication_factor nodes. c1 is the active
coordinator and c2 the standby.
"""
from dataclasses import dataclass, field

from dslabs import SimNetwork, SimScheduler

from src.coordinator import Coordinator, shard_for
from src.storage_node import StorageNode

STORAGE_NODES = ["n1", "n2", "n3"]
SHARDS = ["S1", "S2", "S3"]  # shard i's primary is STORAGE_NODES[i]


def placement(replication_factor):
    """Return which nodes hold each shard, primary first.

    The primary of shard i is STORAGE_NODES[i]. Each further copy goes to the
    node before it in the list, wrapping around. With replication_factor 2:
    S1 -> [n1, n3], S2 -> [n2, n1], S3 -> [n3, n2].

    Args:
        replication_factor: copies of each shard, from 1 to the node count.

    Returns:
        Dict of {shard: [node, ...]}.

    Raises:
        ValueError: if replication_factor is out of range.
    """
    if not 1 <= replication_factor <= len(STORAGE_NODES):
        raise ValueError(f"replication_factor must be between 1 and {len(STORAGE_NODES)}")
    n = len(STORAGE_NODES)
    return {shard: [STORAGE_NODES[(i - j) % n] for j in range(replication_factor)]
            for i, shard in enumerate(SHARDS)}

@dataclass
class SimCluster:
    """Everything one simulation run needs: scheduler, network, coordinators and nodes."""

    scheduler: SimScheduler
    network: SimNetwork
    coordinator: Coordinator  # c1, active at the start
    nodes: dict[str, StorageNode]
    crashed: dict = field(default_factory=dict)  # node -> the rule that cut it off
    standby: Coordinator | None = None  # c2


def split_into_shards(songs):
    """Group songs by the shard their id maps to.

    Args:
        songs: list of dicts with "id" and "vector".

    Returns:
        Dict of {shard: {song_id: vector}}.
    """
    shards = {shard: {} for shard in SHARDS}
    for song in songs:
        shards[shard_for(song["id"], len(SHARDS))][song["id"]] = song["vector"]
    return shards


def build_cluster(songs, seed=1, replication_factor=2, ack_mode="async"):
    """Create the network, the storage nodes and the coordinator.

    Each shard is loaded on every node that placement assigns to it. The
    first node in the list is the shard's primary, the rest are replicas.
    Both coordinators start their heartbeat: c1 pings the storage nodes, c2
    pings c1.

    Args:
        songs: list of dicts with "id" and "vector".
        seed: seed for the simulated network.
        replication_factor: copies of each shard.
        ack_mode: "async" or "sync", when the primary answers a write.

    Returns:
        A SimCluster.
    """
    scheduler = SimScheduler()
    network = SimNetwork(scheduler, seed=seed)
    all_ids = ["c1", "c2"] + STORAGE_NODES
    shard_map = placement(replication_factor)

    nodes = {node_id: StorageNode(node_id, all_ids, network.endpoint(node_id), scheduler, ack_mode=ack_mode)
             for node_id in STORAGE_NODES}
    for shard, songs_in_shard in split_into_shards(songs).items():
        primary, *replicas = shard_map[shard]
        nodes[primary].load_shard(shard, songs_in_shard, role="primary", replicas=replicas)
        for node_id in replicas:
            nodes[node_id].load_shard(shard, songs_in_shard, role="replica")

    coordinator = Coordinator("c1", all_ids, network.endpoint("c1"), scheduler, shard_map=shard_map,
                              peer_coordinator="c2")
    
    standby = Coordinator("c2", all_ids, network.endpoint("c2"), scheduler,
                          shard_map={shard: list(nodes) for shard, nodes in shard_map.items()},
                          role="standby", peer_coordinator="c1")

    # register after loading so the first viewer snapshot shows shard sizes
    for node_id, node in nodes.items():
        network.register(node_id, node.on_message)
    network.register("c1", coordinator.on_message)
    network.register("c2", standby.on_message)

    coordinator.start()
    standby.start()

    return SimCluster(scheduler, network, coordinator, nodes, standby=standby)