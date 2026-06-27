# visualization.py

"""Visualization functions."""

from pathlib import Path

import numpy as np
import pyphi
import seaborn as sb
from matplotlib import pyplot as plt
from pyphi.visualize import plot_distribution, all_states_str


def plot_tpm(
    tpm, figsize=(10, 12), clim=None, label_fontsize=8, show_label_threshold=64
):
    fig = plt.figure(figsize=figsize)
    ax = plt.axes()
    im = ax.imshow(tpm)
    plt.grid(False)
    cax = fig.add_axes(
        [
            ax.get_position().x1 + 0.05,
            ax.get_position().y0,
            0.05,
            ax.get_position().height,
        ]
    )
    plt.colorbar(im, cax=cax)
    if clim is not None:
        im.set_clim(*clim)
    if tpm.shape[1] <= show_label_threshold:
        ax.set_xticks(
            list(range(tpm.shape[1])),
            labels=all_states_str(int(np.log2(tpm.shape[1]))),
            rotation=90,
            fontsize=label_fontsize,
        )
    if tpm.shape[0] <= show_label_threshold:
        ax.set_yticks(
            list(range(tpm.shape[0])),
            labels=all_states_str(int(np.log2(tpm.shape[0]))),
            fontsize=label_fontsize,
        )
    return fig, ax


def plot_node_tpm(tpm, node_labels, title="Node TPM", return_flattened=False, **params):
    # Get node labels
    indices = [i for i, s in enumerate(tpm.shape) if s > 1]
    label = ",".join(node_labels.coerce_to_labels(indices))
    # Get dimensionality and size of TPM
    tpm = tpm.squeeze()
    N = tpm.ndim
    # Initialize flat distribution
    d = np.empty(tpm.size)
    # Fill with values according to little-endian convention
    states = list(pyphi.utils.all_states(N))
    for index, state in zip(map(pyphi.convert.state2le_index, states), states):
        d[index] = tpm[state]
    fig = plot_distribution(
        d,
        label=label,
        title=title,
        y_label="Pr(ON)",
        validate=False,
        **params,
    )
    if return_flattened:
        return d, fig
    return fig


def state_plot(data, x, y, hue, n, figsize=(15, 4), title="", **params):
    fig = plt.figure(figsize=figsize)
    ax = sb.pointplot(
        data=data,
        x=x,
        y=y,
        hue=hue,
        order=list(pyphi.utils.all_states(n)),
        **params,
    )

    alpha = 0.5
    plt.setp(ax.collections, alpha=alpha)
    plt.setp(ax.lines, alpha=alpha)

    plt.title(title)

    plt.xticks(rotation=90)
    plt.legend(bbox_to_anchor=(1.05, 1))

    return fig


def state_plot_separate(
    data, x, y, n, row="name", figsize=(15, 4), title="", aspect=8, height=2, **params
):
    g = sb.FacetGrid(data=data, row=row, sharex=True, sharey=False, aspect=8, height=2)
    g = g.map(sb.pointplot, x, y, order=list(pyphi.utils.all_states(n)), **params)

    for ax in g.axes.flat:
        ax.tick_params(axis="x", rotation=90)
    for ax in g.axes.flat[1:]:
        ax.set_ylabel("")

    return g


def plot_matching_df_by_probability(df, y, n, output_path, suffix="both sides"):
    # Both sides by probability
    title = ", ".join([y.replace("_", " ").capitalize() + " by probability", suffix])
    fig = sb.lmplot(
        data=df,
        x="input_state_probability",
        row="world",
        y=y,
        hue="name",
        ci=68,
        truncate=True,
        sharex=False,
        aspect=3,
        height=6,
    )
    plt.suptitle(title, y=1.05)
    fig.savefig(output_path, dpi=300)


def plot_matching_df_by_state(df, y, n, output_path, suffix="both sides"):
    title = ", ".join([y.replace("_", " ").capitalize() + " by state", suffix])
    g = state_plot_separate(
        data=df,
        x="input_state",
        y=y,
        n=n,
    )
    g.fig.suptitle(title, y=1.05)
    g.fig.savefig(output_path, dpi=300)


def plot_matching_df(df, y, n, output_dir):
    """Plot a quantity from a matching dataframe."""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    y_name = y.replace(" ", "-").replace("_", "-")
    for data, title_suffix, filename in [
        (df, "both sides", f"{y_name}___both"),
        (df.loc[df.direction == "C"], "cause side", f"{y_name}__cause"),
        (df.loc[df.direction == "E"], "effect side", f"{y_name}__effect"),
    ]:
        for func, path_suffix in [
            (plot_matching_df_by_probability, "__by-probability"),
            (plot_matching_df_by_state, "__by-state"),
        ]:
            func(data, y, n, output_dir / (filename + path_suffix), suffix=title_suffix)


def plot_domain_matching(df, output_dir, **params):
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    g = sb.FacetGrid(
        data=df.reset_index(),
        # row="world",
        sharex=True,
        sharey=True,
        aspect=2,
        height=4,
    )
    g = g.map(
        sb.barplot,
        "name",
        "matching",
        "direction",
        palette=["blue", "green"],
        hue_order=["C", "E"],
        order=df["name"].unique(),
        **params,
    )
    for ax in g.axes.flat[1:]:
        ax.set_ylabel("")
    return g
