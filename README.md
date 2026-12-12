# Distributed Vector Search

This is a vector search system I built to find songs similar to a song a user looks for. The songs are split into shards, and each node holds one shard plus a replica of another node's shard, so the search keeps working when some of those nodes fail. Anyone using the system can also upload and delete songs while it runs, and a second coordinator takes over if the first one dies.

The simulated cluster holds a sample of 1,000 songs, with two coordinators and three storage nodes. Another 200 songs are held back so the write experiments have new songs to upload. The search experiments at the end run outside the simulator, on all 89,740 songs.

Blog post: [How do you search millions of songs across machines? Distributed vector search explained](https://dev.to/omarhus01/how-do-you-search-millions-of-songs-across-machines-distributed-vector-search-explained-2eia)

## Results at a glance

| What I tested | Result |
|---|---|
| Search with no failures | recall@5 of 1.00, the same answers as searching all songs on one machine |
| 1 copy of each shard, one node crashed | 0.65, since that shard's songs are gone |
| 2 copies, one node crashed | 1.00 with the retry on the other copy |
| A slow node | 0.65 before the retry, 1.00 with it |
| 10% of messages lost | 0.93 |
| A primary crashes during uploads | async loses about 3 acked songs per run, sync loses none but gets 1.8x the timeouts |
| The coordinator crashes | c2 takes over, and all 60 uploads and 60 searches succeed |
| ANN on all 89,740 songs | HNSW keeps recall at 1.00 in about a third of the time of exact search |
| Hash vs similarity placement, 16 shards | 32 messages per search and 1.00 recall, against 4 messages and 0.98 |

## Project history

The project was built in two phases.

1) Phase 1 (progress report, Oct 31): search only. Songs split into three shards with replicas, one coordinator, heartbeats, and crash, slow node, and lossy network experiments. The code and README from then are under the [`phase1` tag](https://github.com/Omarhus01/distributed-vector-search/tree/phase1), and its screenshots are in `screenshots/phase1/`.
2) Phase 2 (final): writes with async and sync replication, failover when a primary dies, retrying a slow shard on its replica, a standby coordinator, and search experiments on all 89,740 songs with FAISS. Its screenshots are in `screenshots/phase2/`.

## How it works

Every song is a vector of five audio features. Finding similar songs means finding the closest vectors.

| Feature | What it measures | Range |
|---|---|---|
| Danceability | How easy it is to dance to (rhythm, beat strength) | 0 to 1 |
| Energy | How intense and loud it feels | 0 to 1 |
| Acousticness | How likely it is to be acoustic rather than electronic | 0 to 1 |
| Valence | How happy it sounds (high) or sad (low) | 0 to 1 |
| Tempo | Speed in beats per minute | 0 to 243 BPM, scaled to 0 to 1 |

A small example with three songs (after scaling):

| Song | Danceability | Energy | Acousticness | Valence | Tempo |
|---|---|---|---|---|---|
| A, upbeat pop | 0.80 | 0.70 | 0.10 | 0.90 | 0.55 |
| B, another pop song | 0.75 | 0.72 | 0.15 | 0.85 | 0.52 |
| C, slow acoustic ballad | 0.20 | 0.30 | 0.90 | 0.20 | 0.30 |

The distance between A and B is 0.09, and between A and C it is 1.31. So if A is the query, B comes back first and C is far down the list.

The songs are split into three shards. Each shard lives on two nodes, a primary and a replica on a different node, so no shard depends on one machine. The nodes that hold the songs are storage nodes. Each one keeps its shards and, when the coordinator asks, searches only its own songs and sends back its top 5.

![Shard placement](diagrams/shard_placement.png)

A coordinator takes each query and sends it to one live copy of every shard. Each shard returns its own 5 closest songs, and the coordinator merges them into one final top 5. The merge gives the right answer because any song in the global top 5 has to be in its own shard's top 5.

A write (uploading or deleting a song) goes the other way: the coordinator finds the song's shard and sends the write only to that shard's primary. The primary numbers the write, applies it, and copies it to the replica.

```mermaid
graph TD
    U["uploaders and listeners"] -->|search, put, delete| C1["c1: active coordinator"]
    U -.->|retry if c1 is silent| C2["c2: standby coordinator"]
    C2 -.->|ping| C1
    C1 -->|search, write, ping| N1["n1: S1 primary, S2 replica"]
    C1 -->|search, write, ping| N2["n2: S2 primary, S3 replica"]
    C1 -->|search, write, ping| N3["n3: S3 primary, S1 replica"]
    N1 -->|replicate S1| N3
    N2 -->|replicate S2| N1
    N3 -->|replicate S3| N2
```

The coordinator also pings every node every 500 ms. If a node is silent for 1 second, the coordinator suspects it and sends that shard's queries to the replica instead. If it is silent for 2 seconds, it marks the node dead, and if the dead node was a primary, the replica takes its place. It can't tell a slow node from a dead one, since both are just silent, so the suspected stage gives a node a chance to come back before it is written off. If a dead primary comes back, it does not take its old role back. It becomes a replica of the new primary and catches up from it.

I used the [dslabs](https://github.com/cscheffler/dslabs) library from the first couple of classes as the simulator, and built the whole system on top of it: the nodes, sharding, replicas, writes, failure detection, failover, and the failure experiments. Every failure replays the same way from its seed, and I first watched each scenario in the dslabs viewer. Later I built my own viewer, along with logs and timelines for every scenario (see [Watching a run](#watching-a-run)).

## Install

You need Python 3.10 or newer.

```bash
git clone https://github.com/Omarhus01/distributed-vector-search.git
cd distributed-vector-search
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac/Linux
pip install -r requirements.txt
```

On Windows, run `$env:PYTHONUTF8 = "1"` first. dslabs reads its viewer file as UTF-8, and Windows doesn't by default, so saving the viewer crashes without it. If Windows blocks `pytest.exe`, run `python -m pytest` instead.

## Data

I used the [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset). The cluster's files (`data/songs.json`, `data/queries.json`, `data/uploads.json`) are already in the repo, so the cluster and the tests run without downloading anything. The search experiments on all 89,740 songs need the full CSV in `data/raw/dataset.csv`:

```bash
mkdir data/raw
curl -L -o data/raw/dataset.csv https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv
```

To rebuild the cluster's files from the CSV:

```bash
python -m scripts.prepare_data
```

The script removes duplicate songs (the same song shows up once for every genre it is listed under), scales the features to 0 to 1, and picks 1,000 songs for the cluster, 20 other songs as test queries, and 200 more for uploads. For each query it finds the true 5 closest songs by comparing it with all 1,000 songs on one machine, and I use these as the answer key to check the cluster against. To confirm the answer key itself is right, I checked one distance by hand, and a test computes the same top 5 a second way (with numpy) and makes sure they match.

## Quick start

```bash
python -m scripts.run_queries
```



This runs the cluster and sends the 20 test queries through it. For each query, it counts how many of the 5 returned songs are in the answer key, then prints the average as recall@5, where 1.00 means every query got all 5 right. With no failures I get 1.00, so splitting the songs across three nodes gives the same answers as searching all of them on one machine.

It also saves `results/first_run.html`. Open it in a browser and press Play to watch every query go out to the nodes and the answers come back.

To run the tests (44 of them):

```bash
python -m pytest
```
## What's in the repo

`src/` is the system itself, `scripts/` are the experiments that run it and break it, and `tests/` check that the system does what it should.

**The system (`src/`)**

| File | What it does |
|---|---|
| `storage_node.py` | `StorageNode`: holds shards, answers searches, orders and replicates writes, promotes, follows, and catches up |
| `coordinator.py` | `Coordinator`: routes searches and writes, merges replies, retries slow shards, tracks nodes with heartbeats, fails over dead primaries, and takes over as standby |
| `cluster_setup.py` | Builds the cluster, splits the songs into shards, places the copies, and sets up c1 and c2 |
| `similarity.py` | Distance and brute-force top-k, used by everything that ranks songs |
| `faults.py` | Crash, recover, slow down, and lose messages |
| `metrics.py` | recall@k and the answer key over the current songs |
| `viewer.py`, `viewer.html` | The animated viewer of a run |
| `logs.py` | Saves the viewer, the log, the trace, the timeline, and the diagrams for a run |
| `log_plots.py` | Draws the timeline and the zoomed space-time diagram |
| `playground.py` | Short helpers for the class notebook: start a cluster, add and search songs, crash and recover nodes |

**The experiments (`scripts/`)**

| Script | What it runs |
|---|---|
| `prepare_data.py` | Raw CSV to song vectors, test queries, uploads, and the answer key |
| `run_queries.py` | The test queries through a healthy cluster, measuring recall |
| `run_crash.py` | Crashes nodes with 1, 2, or 3 copies of each shard, measuring recall |
| `run_other_failures.py` | A slow node and a lossy network |
| `run_writes.py` | A primary crash during uploads, async vs sync, over 10 seeds |
| `run_failover.py` | A primary crash during sync uploads, and a coordinator crash with client retry |
| `run_ann.py` | Exact search vs HNSW and IVF on all 89,740 songs, with FAISS |
| `run_placement.py` | Hash vs similarity placement with 3, 8, and 16 shards |

**Everything else**

| Folder | What's in it |
|---|---|
| `tests/` | 44 tests, one file per part of the system |
| `logs/` | The log, trace, timeline, and diagrams of every scenario |
| `data/` | The 1,000 songs, the test queries, and the 200 uploads, made by `prepare_data.py` |
| `screenshots/` | Viewer screenshots and charts, split into `phase1/` (progress report) and `phase2/` (now) |
| `diagrams/` | The shard placement diagram |
| `results/` | Viewers and charts the scripts save when you run them (not in git) |


## Watching a run

Every script saves two things for each scenario it runs: a viewer in `results/` that you open in the browser, and the logs in `logs/`. The logs are in git, so you can read them without running anything.

### The viewer

I started with the dslabs viewer, but it was hard to follow if you hadn't written the code. So I built my own, in the style of the [Raft visualization](https://raft.github.io/). Open any file in `results/`, for example `results/failover_primary.html`, and press Play.

![2 copies, n2 crashed: c1 sees n2 as dead and promotes n1 to primary of S2](screenshots/phase2/crash_promote.png)

| What you see | What it means |
|---|---|
| Circles | The nodes: c1 and c2 at the top, n1, n2 and n3 at the bottom. Inside each storage node: its shards, its role in each, the epoch, and the number of songs |
| Color of the ring | What the coordinator in charge thinks of the node: green is alive, orange is suspected, red is dead |
| Arc on the ring | Grows while the coordinator hears nothing from the node. It is gray up to half, orange after half, and a full red circle after 2 seconds, when the node is declared dead |
| Gray circle with a red ✗ | The node is really down |
| Dashed orange halo | The node is slowed down |
| Moving dots | Messages, colored by kind: searches, uploads and replication, heartbeats (small and gray), failover and catch-up |
| Red ✗ on a line | A dropped message |
| Banner at the top | The faults that are on right now, and whether c2 is in charge |
| "What happened" list | Crashes, status changes, and promotions in plain words. Click a line to jump there |
| Marks on the time slider | The same moments: red for crashes and faults, orange for status changes, purple for promotions |

The ring and the gray ✗ show two different things on purpose: what really happened to a node, and what the coordinator knows about it. The gap between the two is the time it takes to detect a failure.

Hover a message to read everything in it, with song names: the song being uploaded, the 5 songs a node returned with their distances, or the writes sent in a catch-up. Click it to pause and keep those details on the side. "message names" puts a short label on every message, and the speed goes down to 0.01x, where one second of the run takes 100 seconds.

### The logs

For every scenario, `logs/` has five files:

| File | What's in it |
|---|---|
| `<scenario>.log` | A summary at the top (messages sent, delivered, and dropped, by type and by reason, the client requests, and every crash, fault, status change, and promotion), then every event in time order |
| `<scenario>.json` | The whole dslabs trace, which can be loaded back and replayed |
| `<scenario>_timeline.png` | The timeline of the run (below) |
| `<scenario>_diagram_full.svg` | The dslabs space-time diagram of the whole run: one line per node, one arrow per message |
| `<scenario>_diagram_zoom.svg` | The same diagram zoomed in on the first fault, without the heartbeats, so the arrows can be read one by one |

The scenarios are `first_run`, `crash_1_copies_n2_down`, `crash_2_copies_n2_down`, `crash_2_copies_n2_n3_down`, `crash_3_copies_n2_n3_down`, `slow_n2`, `lossy_network`, `failover_primary`, `failover_coordinator`, `writes_async`, and `writes_sync`.

![Timeline of the primary failover: n1 is down from 1000 to 4000 ms, c1 suspects it at 2000 ms and marks it dead at 3000 ms](logs/failover_primary_timeline.png)

The timeline has two parts. At the top, each node has two bars: the thin one is what really happened to it, and the thick one is what the coordinator in charge thought of it. In this run n1 goes down at 1000 ms, c1 suspects it at 2000 ms and marks it dead at 3000 ms, so for 2 seconds c1 still treats n1 as a node it can send to. n1 comes back at 4000 ms and c1 sees it as alive at 4109 ms. The bottom part counts the messages in every 250 ms, colored by kind, with a red line for the dropped ones. The purple at 3000 and 4000 ms is the promotion and the catch-up.

## Breaking it

### Crashes

```bash
python -m scripts.run_crash
```

This script runs the 20 test queries in three rounds: first with all nodes working, then again while one or two nodes are crashed, and then again after the nodes recover. A crash cuts the node off from the network, so every message to it or from it is dropped. Recall is 1.00 before and after every crash, so the table only shows the middle round.

| Copies of each shard (replication factor) | Crashed nodes | Recall during the crash, before the retry | Recall during the crash, with the retry |
|---|---|---|---|
| 1 | n2 | 0.65 | 0.65 |
| 2 | n2 | 0.97 | 1.00 |
| 2 | n2, n3 | 0.67 | 0.72 |
| 3 | n2, n3 | 0.88 | 0.93 |

The three cases (1, 2, and 3 copies) are: each node holds only one shard, each node holds one shard and a replica of another, and each node holds one shard along with replicas of the other two.

With 1 copy and n2 crashed, recall drops to 0.65 with or without the retry. n2 is the only node holding S2, which has around 319 of the 1,000 songs. While n2 is down, the cluster still returns 5 songs for every query, but only from S1 and S3. Whenever some of the true 5 songs are in S2, they are replaced by worse matches from the other shards. No retry can fix this, since there is no other copy to ask.

Before the retry, with 2 or 3 copies, recall still dropped a bit during the crash, and that came from timing, not from missing data. Right after a crash, the coordinator doesn't know about it yet: it only suspects a node after 1 second without an answer. In that first second it kept sending queries to the crashed node, and those queries waited for the 1 second timeout and came back without that shard's songs.

With the retry, the coordinator asks a shard's other copy if the first one hasn't answered within 500 ms, so the queries in that first second get their answer from the replica. That's why 2 copies with n2 down is now 1.00. With n2 and n3 both down and 2 copies, S3 still has no live copy at all, so 0.72 is as high as it can go. With 3 copies, n1 holds every shard, but recall is 0.93, not 1.00. The retry only asks the next copy in the list, and for S3 that is n2, which is also down but not marked dead yet. Those queries wait for the timeout before the coordinator knows to ask n1.

The phase 1 screenshots of these runs are in `screenshots/phase1/` (`crash_drops.png`, `crash_two_down.png`, `crash_failover.png`).

### Other failures

```bash
python -m scripts.run_other_failures
```

This uses 2 copies of each shard and the same three rounds as the crash test, but instead of crashing a node, it causes a different failure in the middle round.

| Failure | Recall during the failure, before the retry | Recall during the failure, with the retry |
|---|---|---|
| n2 slow (every message to or from it takes 600 ms longer) | 0.65 | 1.00 |
| 10% of all messages lost at random | 0.76 | 0.93 |

The slow node was the result I didn't expect in phase 1. n2 still answers the pings, only late, so the coordinator thinks it is alive most of the time and keeps sending it S2's queries. But a search to n2 and back takes about 1.3 seconds, longer than the 1 second timeout, so S2 counted as missing on almost every query, even though n1 holds a full copy of S2. The heartbeats only check that a node answers, not that it answers in time.

![n2 slowed down by 600 ms: c1 still sees it as alive and keeps sending it S2's queries](screenshots/phase2/slow_n2.png)

The retry fixes it: after 500 ms without n2's answer, the coordinator asks n1, which answers in time, so recall goes back to 1.00.

With 10% of messages lost, each shard's answer needs two messages to arrive: the query going out and the result coming back. Before the retry, about 1 in 5 shard answers never arrived (0.76). Now a lost answer gets a second chance on the other copy, so recall is 0.93. Lost writes are fixed too: when a replica sees a gap in the sequence numbers, it asks the primary for what it's missing, so every copy matches again once the loss stops.

![10% of messages lost: two searches and one result dropped on the way](screenshots/phase2/lossy_network.png)

## Writes

```bash
python -m scripts.run_writes
```

Songs can be added and deleted while others search. A write goes to the coordinator, which finds the song's shard with the same hash as the search and sends the write to that shard's primary. The primary gives the write the next sequence number, adds it to its log, applies it, and sends it to the replica. The replica applies writes in sequence order, and if one arrives early, it holds it back until the ones before it arrive. Adding a song that already exists returns "exists", and deleting a missing song returns "not_found", so if someone doesn't hear back and sends the same write again, nothing changes twice.

`tests/test_writes.py` checks that:

1) an uploaded song shows up in search, and a deleted song doesn't.
2) uploading the same song twice returns "exists", and deleting the same song twice returns "not_found".
3) the replica applies writes in order and ends up with the same songs as the primary.
4) a write to a shard whose primary is dead gets "retry_later".

When the uploader gets "ok" depends on the ack mode:

1) async: as soon as the primary has logged and applied the write. The replica gets it in the background, so it lags behind the primary.
2) sync: only after every live replica has applied it too.


![One async upload: put to the primary, ok back right away, replicate to the replica after](screenshots/phase2/async_write.png)

To see how many writes are lost when a primary crashes in the middle of uploads, the script runs the same test in both modes:

1) Upload 100 songs, one every 20 ms.
2) Crash n1, the primary of S1, at 1000 ms, while the uploads are still going.
3) Check every upload that got "ok". If no node that is still up has that song, the write is lost.
4) Repeat with 10 different seeds, so the result doesn't depend on one lucky or unlucky run.

Over 10 runs:

| Mode | ok | timeout | retry_later | Lost (acked, then gone) | Lost per run |
|---|---|---|---|---|---|
| async | 727 | 173 | 100 | 30 | 3.0 |
| sync | 590 | 309 | 101 | 0 | 0.0 |

Async loses about 3 songs per run. These are the songs n1 said "ok" to in its last 100 ms, before it had sent them to the replica. When n1 crashed, the only copy of them went down with it. When the replica was promoted, it didn't have them, so the uploader was told "ok" for a song the system no longer has.

Sync loses nothing, but more uploads time out (309 against 173). n1 is also the replica of S2, so every S2 write waits for n1's ack. Until the coordinator marks n1 dead after 2 seconds, that ack never comes, and those writes time out even though S2's primary is fine.

| | Async | Sync |
|---|---|---|
| "ok" means | the primary has it | every live copy has it |
| Good at | answering fast, even when a replica is silent | never losing a write after "ok" |
| Bad at | can lose writes when the primary crashes | writes stall until a silent replica is marked dead |

Recall what the CAP theorem says: when the network fails, a system has to choose between consistency (every "ok" is safe on every copy) and availability (every request gets an answer). It can't have both, and we can see this here. When n1 goes silent, the coordinator can't tell whether it crashed or the network is cut. Async picks availability: it keeps saying "ok", and some of those writes are gone after the crash. Sync picks consistency: it never loses an acked write, but S2's writes stop getting answers until n1 is marked dead.



## Failover and the second coordinator

```bash
python -m scripts.run_failover
```

In phase 1, a dead primary was only a problem for searches, and the replica could answer those. With writes, a shard needs a primary, so when a primary dies, the coordinator promotes the replica:

1) Every pong from a node carries, for each shard it holds, its role, its epoch, and the sequence number of its last write. The coordinator promotes the live copy with the highest one, so it loses as few writes as possible.
2) Every shard has an epoch, a number that goes up by one each time it gets a new primary (the same idea as a term in Raft). Every write carries the epoch, and a node rejects anything from an older one. That's what makes "the old primary knows it's not the primary anymore" precise, instead of depending on which message arrives first.
3) When the old primary comes back, the coordinator tells it to follow the new primary, and it asks to catch up. If its epoch is the same, it gets only the writes after its last one. If its epoch is older, its log may have writes the new primary never got, so it gets the whole log and rebuilds the shard from it. That's the moment async writes that were never replicated disappear.

![n1 dead: c1 promotes n3 to primary of S1 with epoch 2](screenshots/phase2/failover_promote.png)

![n1 comes back: told to follow n3, catches up, and becomes S1's replica at epoch 2](screenshots/phase2/failover_catch_up.png)

The first scenario uploads songs in sync mode, crashes n1 at 1000 ms, and brings it back at 4000 ms. No acked write is lost, n3 is S1's primary at epoch 2, and n1 comes back as a replica with the same 365 songs and the same last sequence number (13) as n3.

The coordinator was the last single point of failure, so there are two now. c1 is active and c2 is on standby, and c2 only pings c1. When c1 is silent for 2 seconds, c2 takes over with coordinator epoch 2. c2 doesn't trust its own shard map, since c1 may have promoted someone since, so it waits until every node has answered or is dead and rebuilds the map from what the nodes say about themselves. The storage nodes are the source of truth, so nothing is lost when c1 dies. If c1 comes back, the nodes refuse its messages because its coordinator epoch is older, and c1 becomes the standby.

![c1 dead: c2 takes over with coordinator epoch 2](screenshots/phase2/coordinator_takeover.png)

In the viewer, the list keeps showing c1's own conclusions after it crashes, marked "(cut off)". A crash cuts c1 off the network, but it keeps running, so it hears nothing and decides every node is dead. This is the case the coordinator epoch is for: if c1 comes back still believing that, the nodes refuse its messages.

The second scenario uploads a song and searches every 100 ms and crashes c1 at 2000 ms. The client sends to c1, and if it doesn't get an answer in time, it tries c2. All 60 uploads and all 60 searches succeed: 18 of each through c1 before the crash, and 42 through c2 after it.

## Searching all 89,740 songs

```bash
python -m scripts.run_ann
```

Everything above compares the query with every song in a shard. That's exact, and fine for 1,000 songs, but real systems use approximate nearest neighbor (ANN) search: an index that skips most of the songs and is faster, but can miss a true neighbor. I used [FAISS](https://github.com/facebookresearch/faiss) for the indexes and kept everything else the same as the cluster: all 89,740 songs split into the same 3 shards by song id, one index per shard, every query asks the 3 shards for their top 5, and the answers are merged into one top 5. 200 songs are held out as queries, and the answer key is exact search over all songs on one machine.

```mermaid
graph LR
    A["dataset.csv"] --> B["clean and scale"]
    B --> C["split into shards: by song id, or by k-means"]
    C --> D["one index per shard: flat, HNSW, or IVF"]
    D --> E["query asks the shards"]
    E --> F["merge into one top 5"]
    F --> G["recall@5 against exact search"]
```

| Index | Settings | recall@5 | ms per query | Build time (s) |
|---|---|---|---|---|
| flat (exact) | | 1.00 | 0.261 | 0.11 |
| HNSW | M=32 | 1.00 | 0.095 | 0.56 |
| IVF | nlist=100, nprobe=1 | 0.81 | 0.052 | 0.33 |
| IVF | nlist=100, nprobe=5 | 0.99 | 0.072 | 0.31 |
| IVF | nlist=100, nprobe=10 | 1.00 | 0.099 | 0.31 |

1) Flat compares the query with every song, like my own search. It's the baseline.
2) HNSW links every song to nearby songs in a graph, and a search walks the graph toward the query. It finds the same songs as exact search, faster, but it takes the longest to build.
3) IVF groups each shard's songs into 100 clusters and only looks in the nprobe closest ones. Looking in 1 cluster is the fastest and misses about 1 in 5 true neighbors. Looking in 10 finds all of them. The nprobe=1 number moves between runs and machines (I got 0.725 in another run), because the 100 clusters come from k-means, and small differences in how it runs change where the cluster borders fall. A song near a border can land in the next cluster, and nprobe=1 never looks there.

![Recall against time per query for each index](screenshots/phase2/ann_tradeoff.png)

The times are from one run on my laptop (the best of 3) and move a little between runs. The speed gaps are small because each song has only 5 numbers, so even exact search takes a fraction of a millisecond. At the scale of a real music service, say 100 million songs with embeddings of 768 numbers, that's about 300 GB, which doesn't fit on one machine and is too slow to check song by song. That's where sharding and ANN both stop being optional.

## Where songs live: hash vs similarity

```bash
python -m scripts.run_placement
```

The cluster places a song by hashing its id, so every shard holds a random mix of songs, and every search has to ask every shard. The other option is to put similar songs together: k-means groups the vectors into one cluster per shard, and a search only asks the 1 or 2 shards whose cluster centers are closest to the query. It's the same idea as IVF, but across machines instead of inside one index.

![4,000 songs drawn in 2D and colored by shard: hash mixes them, k-means gives each shard its own region](screenshots/phase2/placement_map.png)

The script runs both with 3, 8, and 16 shards. Every shard uses exact search, so any recall lost comes from where the songs are, not from the index.

| Shards | Placement | Shards asked | Messages per query | recall@5 | Smallest to largest shard |
|---|---|---|---|---|---|
| 3 | hash | 3 | 6 | 1.00 | 29,783 to 29,918 |
| 3 | similarity, 1 nearest | 1 | 2 | 0.98 | 25,143 to 32,835 |
| 3 | similarity, 2 nearest | 2 | 4 | 1.00 | 25,143 to 32,835 |
| 8 | hash | 8 | 16 | 1.00 | 11,093 to 11,377 |
| 8 | similarity, 1 nearest | 1 | 2 | 0.93 | 7,088 to 14,317 |
| 8 | similarity, 2 nearest | 2 | 4 | 1.00 | 7,088 to 14,317 |
| 16 | hash | 16 | 32 | 1.00 | 5,493 to 5,737 |
| 16 | similarity, 1 nearest | 1 | 2 | 0.91 | 2,958 to 7,785 |
| 16 | similarity, 2 nearest | 2 | 4 | 0.98 | 2,958 to 7,785 |

![Messages per query and recall against the number of shards](screenshots/phase2/placement_tradeoff.png)

With hash placement, every new shard is one more message per search (6, 16, then 32). With similarity placement, a search always costs 2 or 4 messages, but more shards means more borders between clusters, and a true neighbor sitting just across a border gets missed. Asking the 2 nearest shards keeps recall at 0.98 with 16 shards, using 4 messages instead of 32. The other cost is that the shards come out uneven: with 16 shards the biggest is 2.6 times the smallest, while hash shards stay within 5% of each other.



## Normalization

I scale every feature with min-max: (value - min) / (max - min), so each one goes from 0 to 1. The only reason this was needed is that four of the features are already between 0 and 1, but tempo goes up to 243. If I left it as it is, it would decide almost every distance by itself. I chose min-max for two reasons: it is linear, so it keeps the shape of the data, and I knew it from CS156 (ML course). Whichever scaling I pick, the distributed part stays correct, since the answer key uses the same scaled vectors as the nodes.

The issue is that some tracks have a tempo of 0 (silence or noise), and that stretches the range. Most real songs end up between 0.25 and 0.82 on tempo, so tempo counts a bit less than the other features.

The alternatives I want to compare next:

1) Clipped min-max: cut the extreme values first (1st to 99th percentile), then min-max.
2) Z-score: (value - mean) / std. It is standard in ML, but it isn't bounded to 0 to 1.
3) Robust scaling: (value - median) / IQR. It ignores outliers, but it isn't bounded either.
4) Sigmoid: z-score, then 1 / (1 + e^-z), the same logistic function from logistic regression in CS156. It is bounded and squashes outliers, but it is not linear, so it bends the distances, and I need to understand it better to know if it fits here.
5) Quantile: every value becomes its percentile. Outliers stop mattering, but I lose how big the differences are.

To compare them, I will use genre as a checker at the end. The search itself only uses the five audio features, and genre is only looked at after the search is done:

1) For each test query, take the 5 songs the search returns.
2) Count how many of them have the same genre as the query (from 0 to 5).
3) Average that count over all 20 queries.
4) Repeat for each normalization method. The method with the highest average finds songs that are more alike.

I didn't put genre inside the vectors because it is a label, not a number. To turn it into numbers, every genre becomes its own column, with a 1 for the song's genre and 0 for the rest, and those 1s would outweigh the small differences in the audio features, so genre would decide the matches instead of the sound. It also couldn't be a fair check anymore if the search already used it.

## Limits and future work

1) Real processes: everything runs inside the simulator. The next step is running each node as its own process talking over TCP, so a failure can be killing a real process. The nodes only use the simulator through send, call_later, and now_ms, so only that layer has to change.
2) Three coordinators: with only two there is no majority, so if the network splits them, both can think the other is dead and both act as active for a while. The coordinator epoch makes the storage nodes follow only the newer one, but the full fix is three coordinators agreeing with Raft.
3) A crash here cuts the node off but keeps its memory. A real crash loses memory, so a node would need its log on disk (a write-ahead log) to replay when it restarts.
4) The log grows forever and the catch-up for an old epoch sends all of it. Raft instead cuts the old primary's log back to where the two agree, and real systems take snapshots so the log stays small.
5) The number of shards is fixed at startup, and a song's shard is its hash mod the shard count. Changing the count would move most songs. Consistent hashing would move only about 1 in N.
6) ANN runs outside the cluster. Putting one FAISS index inside each storage node means updating it on every write, including deletes.
7) The normalization comparison above, using genre as the checker.
8) More storage nodes in the cluster itself, not only in the placement experiment.

## AI use

I used Claude to plan the phases, explain the concepts I was new to, and draft the code, which I typed in myself, read through, and tested. This README started from a draft by Claude that I then rewrote. all the docs and more details will be attached in the write up for easier checking as well. 