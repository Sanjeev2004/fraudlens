import numpy as np
import pytest
from scipy.sparse import csr_matrix

pytest.importorskip("duckdb")
from scripts.aml_gnn import endpoints, forward, gradients
from scripts.aml_network import aggregate, ordered_cycles


def test_direction_and_unknown():
    graph = csr_matrix([[0, 1, 1], [0, 0, 0], [0, 1, 0]])
    x = np.array([[1], [2], [4]])
    assert aggregate(graph, x).ravel().tolist() == [3, 0, 2]
    assert aggregate(graph.T, x).ravel().tolist() == [0, 2.5, 1]
    assert endpoints(np.array([3, 7]), np.array([0, 3, 4, 7, 8])).tolist() == [2, 0, 2, 1, 2]


def test_cycles():
    edges = {(2, 0): 1, (0, 1): 3, (1, 2): 86401}

    def find():
        return list(ordered_cycles([(0, 1, 2)], lambda u, v: edges.get((u, v), 0)))

    assert find() == [((2, 0, 1), [1, 3, 86401])]
    for t in [0, 2, 3, 86402]:
        edges[1, 2] = t
        assert not find()


def test_encoder_gradient():
    rng = np.random.default_rng(12)
    nodes = rng.normal(size=(6, 4))
    batch = (np.array([0, 1, 2]), np.array([1, 2, 3]), rng.normal(size=(3, 2)))
    weights = [rng.normal(size=s) * 0.5 for s in [(4, 3), (8, 4), (4,)]]
    y = np.array([1, 0, 1])
    p, state = forward(nodes, batch, weights)
    expected = gradients(weights, state, p - y)

    def loss():
        q, _ = forward(nodes, batch, weights)
        return -(y * np.log(q) + (1 - y) * np.log1p(-q)).sum()

    for w, grad in zip(weights, expected, strict=True):
        for ix in np.ndindex(w.shape):
            old = w[ix]
            w[ix] = old + 1e-6
            upper = loss()
            w[ix] = old - 1e-6
            lower = loss()
            w[ix] = old
            assert (upper - lower) / 2e-6 == pytest.approx(grad[ix], abs=1e-6)
