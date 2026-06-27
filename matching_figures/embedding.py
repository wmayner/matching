# embedding.py

import matplotlib.pyplot as plt
import numpy as np
import plotly.express as px
import umap
import umap.plot
from pyphi.visualize.phi_structure.geometry import center_coords
from toolz import concat


def subset_to_vector(N, mechanism):
    """Return the index of the given subset in the list of all subsets of the larger set."""
    vector = np.zeros(N, dtype=int)
    vector[list(mechanism)] = 1
    return vector


def binary_vector_embedding(data, plot=True, labels=None, **kwargs):
    """Return the 2D embedding of the given list of binary vectors using UMAP."""
    reducer = umap.UMAP(**kwargs)
    embedding = reducer.fit_transform(data)

    if plot:
        if embedding.shape[1] == 2:
            fig, ax = plt.subplots(figsize=(7, 7))
            ax = umap.plot.points(reducer, labels=labels, ax=ax)
            fig.show()
        elif embedding.shape[1] == 3:
            fig = px.scatter_3d(embedding, x=0, y=1, z=2, color=labels)
        else:
            raise ValueError(f"unexpected data dimensions: {data.shape}")
        fig.show()

    return embedding


def embed_subsets(subsets, **kwargs):
    subsets = list(subsets)
    N = max(concat(subsets)) + 1
    vectors = np.array([subset_to_vector(N, mechanism) for mechanism in subsets])
    labels = np.array(list(map(len, subsets)))
    embedding = center_coords(binary_vector_embedding(vectors, labels=labels, **kwargs))
    return dict(zip(subsets, embedding))
