# utils/graph.py

import networkx as nx
import numpy as np


def adjacency(graph, weighted=True):
    """Return the adjacency matrix of a graph.

    Keyword Arguments:
        weighted (bool): Whether the entries should be the weights of the edges,
            or only a binary value indicating the presence of an edge.
    """
    adj = np.array(nx.linalg.graphmatrix.adjacency_matrix(graph).todense())
    if weighted:
        return adj
    return (adj != 0).astype(int)
