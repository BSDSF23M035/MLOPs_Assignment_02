# Qdrant three-node cluster demo

- Timestamp: 2026-12-10T06:51:15.144854+00:00
- Cluster peers: 3
- Collection: `insurance_policies_cluster_demo` (12 vectors, 384 dims, 2 shards, replication factor 2)
- Points per peer before failover: {'node1': 12, 'node2': 12, 'node3': 12}
- Points per peer with peer 2 stopped: {'node1': 12, 'node3': 12}
- Points per peer after restart: {'node1': 12, 'node2': 12, 'node3': 12}
- Query results before failover: 3
- Query results with peer 2 stopped: 3
- Result: PASS
- Duration: 43.24 s

Shard placement before failover:

```json
{
  "node1": {
    "peer_id": 1789355748364118,
    "shard_count": 2,
    "local_shards": [
      {
        "shard_id": 0,
        "state": "Active",
        "points_count": 8
      }
    ],
    "remote_shards": 3
  },
  "node2": {
    "peer_id": 3069689890320750,
    "shard_count": 2,
    "local_shards": [
      {
        "shard_id": 1,
        "state": "Active",
        "points_count": 4
      }
    ],
    "remote_shards": 3
  },
  "node3": {
    "peer_id": 6988234921674796,
    "shard_count": 2,
    "local_shards": [
      {
        "shard_id": 0,
        "state": "Active",
        "points_count": 8
      },
      {
        "shard_id": 1,
        "state": "Active",
        "points_count": 4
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
    "peer_id": 1789355748364118,
    "shard_count": 2,
    "local_shards": [
      {
        "shard_id": 0,
        "state": "Active",
        "points_count": 8
      }
    ],
    "remote_shards": 3
  },
  "node2": {
    "peer_id": 3069689890320750,
    "shard_count": 2,
    "local_shards": [
      {
        "shard_id": 1,
        "state": "Active",
        "points_count": 4
      }
    ],
    "remote_shards": 3
  },
  "node3": {
    "peer_id": 6988234921674796,
    "shard_count": 2,
    "local_shards": [
      {
        "shard_id": 0,
        "state": "Active",
        "points_count": 8
      },
      {
        "shard_id": 1,
        "state": "Active",
        "points_count": 4
      }
    ],
    "remote_shards": 2
  }
}
```
