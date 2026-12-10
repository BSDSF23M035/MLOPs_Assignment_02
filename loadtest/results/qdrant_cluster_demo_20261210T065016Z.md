# Qdrant three-node cluster demo

- Timestamp: 2026-12-10T06:49:23.796468+00:00
- Cluster peers: 3
- Collection: `insurance_policies_cluster_demo` (6 vectors, 384 dims, 2 shards, replication factor 2)
- Points per peer before failover: {'node1': 6, 'node2': 6, 'node3': 6}
- Points per peer with peer 2 stopped: {'node1': 6, 'node3': 6}
- Points per peer after restart: {'node1': 6, 'node2': 6, 'node3': 6}
- Query results before failover: 3
- Query results with peer 2 stopped: 3
- Result: PASS
- Duration: 47.79 s

Shard placement before failover:

```json
{
  "node1": {
    "peer_id": 4319136764229455,
    "shard_count": 2,
    "local_shards": [
      {
        "shard_id": 0,
        "state": "Active",
        "points_count": 4
      }
    ],
    "remote_shards": 3
  },
  "node2": {
    "peer_id": 1634050798642619,
    "shard_count": 2,
    "local_shards": [
      {
        "shard_id": 1,
        "state": "Active",
        "points_count": 2
      }
    ],
    "remote_shards": 3
  },
  "node3": {
    "peer_id": 564123404482639,
    "shard_count": 2,
    "local_shards": [
      {
        "shard_id": 0,
        "state": "Active",
        "points_count": 4
      },
      {
        "shard_id": 1,
        "state": "Active",
        "points_count": 2
      }
    ],
    "remote_shards": 2
  }
}
```

Shard placement after restart:

```json
{
  "node1": {
    "peer_id": 4319136764229455,
    "shard_count": 2,
    "local_shards": [
      {
        "shard_id": 0,
        "state": "Active",
        "points_count": 4
      }
    ],
    "remote_shards": 3
  },
  "node2": {
    "peer_id": 1634050798642619,
    "shard_count": 2,
    "local_shards": [
      {
        "shard_id": 1,
        "state": "Active",
        "points_count": 2
      }
    ],
    "remote_shards": 3
  },
  "node3": {
    "peer_id": 564123404482639,
    "shard_count": 2,
    "local_shards": [
      {
        "shard_id": 0,
        "state": "Active",
        "points_count": 4
      },
      {
        "shard_id": 1,
        "state": "Active",
        "points_count": 2
      }
    ],
    "remote_shards": 2
  }
}
```
