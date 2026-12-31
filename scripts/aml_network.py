"""Build a frozen graph from the first three days of IBM HI-Small."""

import json
import random
from pathlib import Path

import duckdb
import numpy as np
from scipy.sparse import csr_matrix

from scripts.aml_graph import RAW

OUT = Path(__file__).resolve().parents[1] / "artifacts/aml_network"
CUTOFF = "2022-09-04 00:00:00"
SEED = 42


def connect():
    return duckdb.connect(config={"threads": 1, "memory_limit": "600MB"})


def aggregate(adj, features):
    degree = np.asarray(adj.sum(axis=1)).ravel()
    return (adj @ features) / np.maximum(1, degree[:, None])


def ordered_cycles(triangles, times):
    """One earliest transfer per directed pair. Only strictly ordered loops qualify."""
    for a, b, c in triangles:
        for loop in ((a, b, c), (a, c, b)):
            ticks = [times(u, v) for u, v in zip(loop, loop[1:] + loop[:1], strict=True)]
            if not min(ticks):
                continue
            i = ticks.index(min(ticks))
            ticks = ticks[i:] + ticks[:i]
            if ticks[0] < ticks[1] < ticks[2] and ticks[2] - ticks[0] <= 86400:
                yield loop[i:] + loop[:i], ticks


def build():
    import igraph as ig

    OUT.mkdir(exist_ok=True, parents=True)
    with connect() as db:
        edges = db.execute(
            """SELECT hash(from_bank,from_account) AS src,
              hash(to_bank,to_account) AS dst, count(*)::INTEGER AS n,
              min(epoch(event_time))::BIGINT AS tick
              FROM read_parquet(?) WHERE split='train' AND event_time < ?::timestamp
              GROUP BY src,dst ORDER BY src,dst""",
            [str(RAW), CUTOFF],
        ).fetchnumpy()
    keys = np.union1d(edges["src"], edges["dst"])
    src, dst = (np.searchsorted(keys, edges[k]).astype("int32") for k in ("src", "dst"))
    n = len(keys)
    mask = src != dst
    i, j = src[mask], dst[mask]
    adjacency = csr_matrix((np.ones(len(i), dtype="float32"), (i, j)), shape=(n, n))

    def counts(ids):
        return np.bincount(ids, weights=edges["n"], minlength=n)

    base = np.log1p(
        np.column_stack(
            [
                counts(src),
                counts(dst),
                adjacency.getnnz(axis=1),
                adjacency.getnnz(axis=0),
                adjacency.multiply(adjacency.T).getnnz(axis=1),
            ]
        )
    ).astype("float32")
    x = np.column_stack([base, aggregate(adjacency, base), aggregate(adjacency.T, base)])
    print("Snapshot vertices, directed links", n, len(i), flush=True)
    graph = ig.Graph(n, edges=np.column_stack([i, j]), directed=False)
    graph.simplify()
    ig.set_random_number_generator(random.Random(SEED))
    groups = graph.community_multilevel()
    labels = np.asarray(groups.membership, dtype="int32")
    sizes = np.bincount(labels)
    print("Louvain communities", len(sizes), flush=True)
    np.savez(OUT / "snapshot.npz", keys=keys, features=x, labels=labels, sizes=sizes, cutoff=CUTOFF)
    times = csr_matrix((edges["tick"][mask], (i, j)), shape=(n, n))

    def lookup(u, v):
        left, right = times.indptr[u : u + 2]
        index = left + np.searchsorted(times.indices[left:right], v)
        return int(times.data[index]) if index < right and times.indices[index] == v else 0

    samples = []
    total = 0
    for nodes, ticks in ordered_cycles(graph.list_triangles(), lookup):
        total += 1
        if len(samples) < 60:
            samples.append(
                {
                    "nodes": [int(v) for v in nodes],
                    "times": ticks,
                    "communities": [int(labels[v]) for v in nodes],
                    "degrees": [
                        [int(adjacency.indptr[v + 1] - adjacency.indptr[v]), int(graph.degree(v))]
                        for v in nodes
                    ],
                }
            )
    summary = {
        "cutoff": CUTOFF,
        "vertices": n,
        "links": len(i),
        "events": int(edges["n"].sum()),
        "communities": int((sizes > 1).sum()),
        "isolates": int((sizes == 1).sum()),
        "modularity": groups.modularity,
        "cycles": total,
        "examples": samples,
    }
    (OUT / "network.json").write_text(json.dumps(summary, indent=2))
    print("Ordered three-account cycles", total, flush=True)


if __name__ == "__main__":
    build()
