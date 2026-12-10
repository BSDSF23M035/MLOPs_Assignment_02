# Qdrant Sharding and Replication

The RAGOps stack uses Qdrant as the vector store. This document explains the
default single-node layout, the optional three-node cluster, and how to verify
that sharding and replication actually behave as configured.

## 1. Default: one node, two shards

`services/ingestion/app.py` creates the collection idempotently:

```python
vectors_config = VectorParams(size=dim, distance=Distance.COSINE)
shard_number = QDRANT_SHARD_NUMBER          # default 2
replication_factor = QDRANT_REPLICATION_FACTOR  # default 1
write_consistency_factor = QDRANT_WRITE_CONSISTENCY_FACTOR  # default 1
```

With a single Qdrant peer, two shards demonstrate **logical partitioning**:
points are distributed across two shard ids, but both shards are hosted by the
same peer. Replication factor 1 is the only valid value on one node. This is the
default used for the assignment demo because it keeps the Compose stack light.

Verify:

```bash
curl -s http://localhost:6333/collections/insurance_policies | python -m json.tool
```

Look for `"shard_number": 2`, `"replication_factor": 1` and
`"points_count": 97` (after ingesting the five policies).

```bash
curl -s http://localhost:6333/collections/insurance_policies/cluster | python -m json.tool
```

On a single node the response lists the local peer and both shards mapped to it.
The measured baseline collection has 97 points split 49 / 48 across shard 0 and
shard 1, confirming that logical partitioning is active even without a second
peer.

## 2. Standalone three-node demo (recommended for the live demonstration)

`infra/qdrant/cluster-demo-compose.yml` starts an isolated three-node cluster on
ports 6343–6345 with its own volumes and network. It does not restart or modify
the live main-stack Qdrant:

```bash
docker compose -f infra/qdrant/cluster-demo-compose.yml up -d
python scripts/qdrant_cluster_demo.py
```

The script waits for all three peers, creates
`insurance_policies_cluster_demo` with 2 shards and replication factor 2, embeds
12 real policy chunks through the running embedding service, upserts them, and
records per-peer shard placement and exact point counts. It then stops
`qdrant-demo-2`, verifies that node 1 and node 3 still return the full count and
answer a vector query, restarts the peer, and checks that it catches up. Results
are written to `loadtest/results/qdrant_cluster_demo_<timestamp>.json` and
`.md`; the cluster is torn down with `down -v` unless `--keep` is passed.

## 3. Optional override for the main stack

A Compose override adds two peers and points ingestion/retrieval/gateway at all
three nodes:

```bash
docker compose -f docker-compose.yml -f infra/qdrant/cluster-compose.yml up -d qdrant qdrant-2 qdrant-3
```

What the override does:

| Setting | Value |
|---|---|
| Cluster enabled | `QDRANT__CLUSTER__ENABLED=true` on all three peers |
| P2P port | `6335` on all three peers |
| First peer | starts with `--uri http://qdrant:6335` |
| Additional peers | start with `--bootstrap http://qdrant:6335` |
| Collection | `insurance_policies_cluster` (separate from the single-node demo) |
| Shards / replicas | `2` / `2` |
| Service URLs | `QDRANT_URLS=http://qdrant:6333,http://qdrant-2:6333,http://qdrant-3:6333` |

Wait for the peers to form a cluster, then ingest:

```bash
curl -s http://localhost:6333/cluster | python -m json.tool
python scripts/ingest.py --collection insurance_policies_cluster --force --timeout 1200
```

### Verify shard placement

```bash
curl -s http://localhost:6333/collections/insurance_policies_cluster/cluster | python -m json.tool
```

The response contains `peer_id`, `shard_count`, `local_shards` and
`remote_shards`. With two shards and replication factor 2 you should see each
shard appear on two different peers: one `Active` primary and one `Active`
replica.

### Verify replication survives a peer loss

1. Note the shard/peer mapping from the command above.
2. Stop one peer:

   ```bash
   docker compose -f docker-compose.yml -f infra/qdrant/cluster-compose.yml stop qdrant-2
   ```

3. Query the gateway (retrieval still round-robins across the remaining peers):

   ```bash
   curl -s http://localhost:8080/v1/query \
     -H "Content-Type: application/json" \
     -d '{"question":"What is the maximum period of cover for domestic air travel insurance?","top_k":5,"use_cache":false}' \
     | python -m json.tool
   ```

4. Restart the peer and confirm it catches up:

   ```bash
   docker compose -f docker-compose.yml -f infra/qdrant/cluster-compose.yml start qdrant-2
   curl -s http://localhost:6333/collections/insurance_policies_cluster/cluster | python -m json.tool
   ```

Qdrant replicates writes according to the collection's replication factor and
write consistency factor. With `replication_factor=2` and
`write_consistency_factor=1`, a write succeeds when the primary accepts it and
is replicated asynchronously to the replica; reads continue from the surviving
replica if the primary peer disappears.

## 4. Client-side behaviour in this project

- **Ingestion** writes through `_next_qdrant()`, which round-robins across the
  comma-separated `QDRANT_URLS`. Any peer can accept a write and forwards it to
  the shard owner.
- **Retrieval** also round-robins, so requests are spread over peers. Qdrant's
  internal routing resolves the shard owners for reads.
- **Collection creation** is attempted on the first reachable peer. Set
  `QDRANT_REPLICATION_FACTOR=2` only when at least two healthy peers exist;
  otherwise creation fails with a clear error in the ingestion job.
- **Health checks** call `collection_exists` on one peer. In a multi-node
  deployment, use the cluster endpoint above to inspect all peers.

## 5. Operational notes

- Shard count is fixed at collection creation. To change it, create a new
  collection and re-ingest (the evaluation collection is separate for this
  reason).
- Snapshots are stored in the `qdrant_snapshots` volume and exposed under
  `/collections/{name}/snapshots`.
- The three-node demo is intended for a laptop: three Qdrant processes plus the
  rest of the stack need roughly 3–4 GB of free RAM.
- For production, run Qdrant on dedicated hosts, configure TLS/API keys, and use
  at least three peers so a single failure cannot lose quorum.
