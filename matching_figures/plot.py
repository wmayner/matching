import math
import shutil
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import plotly
import seaborn as sb
from matplotlib import patches
from matplotlib.gridspec import GridSpec
from more_itertools import one
from mpl_toolkits.axes_grid1 import make_axes_locatable
from pyphi.visualize.phi_structure import highlight_phi_fold, plot_phi_structure
from pyphi.visualize.phi_structure.theme import Theme
from toolz import compose
from tqdm.auto import tqdm

from matching.phi_fold import triggered_distinction_fold
from matching.utils.common import optional_tqdm, timer

from . import paths
from .examples import STATES_BY_FIGURE, get_all_states, get_all_states_by_system
from .load import load_state_file, tuple_to_filename_str
from .paths import get_path
from .theme import BRIGHT_COLORSCALE, DULL_COLORSCALE, get_coloraxis_theme, get_theme

SYSTEM_COLORS = {
    "B1": "teal",
    "B2": "orange",
}

ENV_COLORS = {
    "segment": SYSTEM_COLORS["B1"],
    "centered_odd": SYSTEM_COLORS["B2"],
    "noise": "grey",
}

FEATURE_COLORS = {
    "one_segment": SYSTEM_COLORS["B2"],
    "two_segment": "green",
    "three_segment": SYSTEM_COLORS["B1"],
}

# NOTE: Assumes all systems have the same indices & labels
A_SYSTEM = load_state_file(
    get_path("SYSTEM", system="B1"), get_all_states_by_system()["B1"][0]
)

NODE_INDICES = A_SYSTEM.network.node_indices
SYSTEM_INDICES = A_SYSTEM.node_indices
INPUT_INDICES = tuple(sorted(set(NODE_INDICES) - set(SYSTEM_INDICES)))
NODE_LABELS = A_SYSTEM.node_labels


# Upper limit of phi & perception values for color axis across plots
CMAX_PHI = 0
CMAX_PERCEPTION = 0
CMAX_TRIGGERING_COEFFICIENT = 0

PLOT_TYPE_TO_FILENAME_PATTERN = {
    "phi": "{system}__{state}__phi",
    "triggering": "{system}__{state}__triggering",
    "perception": "{system}__{state}__perception",
    "phi_fold": "{system}__{state}__phi_fold__{mechanism}",
}


def get_output_path(
    plot_type, system, state, mechanism=None, output_dir=None, suffix=".png"
):
    if output_dir is None:
        if plot_type == "phi_fold":
            output_dir = get_path("PHI_FOLD_PLOT_DIR", system=system)
            print("phi_fold", output_dir)
        else:
            output_dir = get_path("STRUCTURE_PLOT_DIR", system=system)

    format_kwargs = dict(
        system=system,
        state=tuple_to_filename_str(state),
    )
    if plot_type == "phi_fold":
        format_kwargs["mechanism"] = "".join(NODE_LABELS.coerce_to_labels(mechanism))
    filename = PLOT_TYPE_TO_FILENAME_PATTERN[plot_type].format(**format_kwargs)

    return (output_dir / filename).with_suffix(suffix)


def plotter(
    plot_type,
    system,
    state,
    mechanism=None,
    force=False,
    output_dir=None,
    suffix=".png",
    **kwargs,
):
    # Determine output dir and check whether to plot.
    output_path = get_output_path(
        plot_type,
        system,
        state,
        mechanism=mechanism,
        output_dir=output_dir,
        suffix=suffix,
    )
    if not force and output_path.exists():
        print("Output already exists; skipping:", output_path)
        return
    print("Creating figure:", output_path)

    # Load data
    with timer("Loading perceptual structure..."):
        perceptual_structure = load_state_file(
            get_path("PERCEPTUAL_ANALYSES", system=system), state
        ).perceptual_structure

    # Incorporate previously-computed cmax values
    overrides = Theme(
        get_coloraxis_theme(),
        **kwargs,
    )

    with timer("Making plot..."):
        fig = make_plot(
            plot_type,
            state,
            perceptual_structure,
            mechanism=mechanism,
            **overrides,
        )

    if fig is not None:
        write_fig(fig, output_path)

    return (output_path, fig)


def organize_all(force=False, dry=False, **kwargs):
    """Organize plots by figure in the manuscript."""
    for figure_num, states_by_plot_type in STATES_BY_FIGURE.items():
        for plot_type, system_to_state in states_by_plot_type.items():
            for system, states in system_to_state.items():
                for state in states:
                    organize_state_plot(
                        plot_type,
                        figure_num,
                        system,
                        state,
                        force=force,
                        dry=dry,
                        **kwargs,
                    )


def organize_state_plot(plot_type, prefix, system, state, force=False, dry=False):
    pattern = PLOT_TYPE_TO_FILENAME_PATTERN[plot_type]
    state = tuple_to_filename_str(state)
    for source in get_path("STRUCTURE_PLOT_DIR", system=system).glob(
        pattern.format(system=system, state=state, mechanism="*") + ".*"
    ):
        if source.exists():
            target = get_path("FIGURE_DIR", system=system) / f"{prefix}__{source.name}"
            if target.exists() and not force:
                print(f"Target file '{target}' already exists; skipping.")
            else:
                msg = f"Copying '{source}' to '{target}'"
                print("[DRY RUN; NO-OP] " + msg if dry else msg)
                if not dry:
                    shutil.copyfile(source, target)
        else:
            print(f"Source file '{source}' not found; skipping.")


def plot_all(
    phi_states=None,
    triggering_states=None,
    perception_states=None,
    phi_fold_states=None,
    system=None,
    progress=True,
    svg=True,
    png=True,
    **kwargs,
):
    if system is None:
        system = paths.SYSTEM
    all_states = get_all_states()
    plot_type_to_states = {
        "phi": (phi_states if phi_states is not None else all_states[system]["phi"]),
        "triggering": (
            triggering_states
            if triggering_states is not None
            else all_states[system]["triggering"]
        ),
        "perception": (
            perception_states
            if perception_states is not None
            else all_states[system]["perception"]
        ),
        "phi_fold": (
            phi_fold_states
            if phi_fold_states is not None
            else all_states[system]["phi_fold"]
        ),
    }
    states = sorted(set.union(*map(set, plot_type_to_states.values())))
    # Load structures
    structures = {
        state: load_state_file(
            get_path("PERCEPTUAL_ANALYSES", system=system), state
        ).perceptual_structure
        for state in tqdm(states, desc="Loading structures", disable=not progress)
    }
    # Incorporate previously-computed cmax values
    overrides = Theme(
        get_coloraxis_theme(),
        **kwargs,
    )
    figs = dict()
    for plot_type, states in optional_tqdm(
        plot_type_to_states.items(), desc="Plot types", progress=progress
    ):
        for state in optional_tqdm(
            states, desc=f"States ({plot_type})", progress=progress
        ):
            figs.update(
                make_plot(
                    system,
                    plot_type,
                    structures[state],
                    state,
                    svg=svg,
                    png=png,
                    **overrides,
                )
            )
    return figs


def make_plot(
    plot_type,
    state,
    perceptual_structure,
    mechanism=None,
    **kwargs,
):
    theme = get_theme(plot_type)
    if plot_type == "phi_fold":
        return plot_phi_fold(
            perceptual_structure,
            state,
            mechanism,
            **kwargs,
        )
    return plot_phi_structure(
        perceptual_structure,
        state=state,
        node_indices=NODE_INDICES,
        node_labels=NODE_LABELS,
        theme=theme,
        **kwargs,
    )


def plot_phi_fold(
    perceptual_structure,
    state,
    mechanism,
    **kwargs,
):
    try:
        distinction = one(
            filter(
                lambda d: d.mechanism == mechanism,
                perceptual_structure.distinctions,
            )
        )
    except ValueError:
        raise ValueError(
            f"Distinction not found for mechanism {mechanism}, state {state}"
        )
    return highlight_phi_fold(
        triggered_distinction_fold(perceptual_structure, distinction),
        perceptual_structure,
        state=state,
        node_indices=NODE_INDICES,
        node_labels=NODE_LABELS,
        background_theme=get_theme("background"),
        highlight_theme=get_theme("highlight"),
        **kwargs,
    )


def write_figs(path_to_figure, dir=None, **kwargs):
    if dir is None:
        dir = get_path("STRUCTURE_PLOT_DIR")
    dir = Path(dir)
    return {
        dir / path: write_fig(fig, dir / path, **kwargs)
        for path, fig in path_to_figure.items()
    }


def plot_line(df):
    plt.plot(df.index, df.values)
    plt.xlabel("state")
    plt.ylabel("perception value")
    plt.title("Line Plot")
    plt.show()


def _plain_floats(obj):
    """Recursively cast float subclasses to plain floats.

    PyPhi phi values are ``PyPhiFloat`` (a subclass of ``float``), which Plotly's
    image export (via orjson) refuses to serialize. Casting them to plain floats
    lets the figure export cleanly.
    """
    if isinstance(obj, dict):
        return {k: _plain_floats(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain_floats(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_plain_floats(v) for v in obj.tolist()] if obj.dtype == object else obj
    if isinstance(obj, (float, np.floating)):
        return float(obj)
    return obj


def write_fig(fig, path):
    import plotly.graph_objects as go

    clean = go.Figure(_plain_floats(fig.to_dict()))
    clean.write_image(Path(path))
    return path


def mechanism_to_filename_str(mechanism):
    return "".join(NODE_LABELS.coerce_to_labels(mechanism))


def plot_heatmap(
    phi_structure,
    cols=(
        "fold_phi",
        "triggering_coefficient",
        "fold_perception",
    ),
    labels=(
        "Distinction\nφ-fold Σφ",
        "Triggering\ncoefficient",
        "Distinction\nφ-fold Σp",
    ),
    cmaps=(
        BRIGHT_COLORSCALE,
        DULL_COLORSCALE,
        DULL_COLORSCALE,
    ),
    orientation=None,
):
    # Convert plotly colorscales to matplotlib colorscales if possible
    cmaps = [
        plotly_to_matplotlib_colorscale(cmap) if is_plotly_colorscale(cmap) else cmap
        for cmap in cmaps
    ]

    folds = {
        d.mechanism: triggered_distinction_fold(phi_structure, d)
        for d in tqdm(phi_structure.distinctions, desc="Computing phi-folds")
    }

    fold_df = pd.DataFrame(
        [
            {
                "mechanism": mechanism,
                "fold_phi": tdf.big_phi,
                "fold_perception": tdf.perception,
            }
            for mechanism, tdf in folds.items()
        ]
    )

    df = pd.merge(
        phi_structure.distinctions.to_pandas(),
        fold_df,
        on="mechanism",
    ).set_index("mechanism_label")

    assert math.isclose(df.fold_phi.sum(), phi_structure.big_phi)
    assert math.isclose(df.fold_perception.sum(), phi_structure.perception)

    data = [df.loc[:, [col]] for col in cols]
    if orientation == "horizontal":
        data = [_df.transpose() for _df in data]
    ratios = [len(_df) for _df in data]

    if orientation == "horizontal":
        fig, axes = plt.subplots(
            nrows=len(data),
            ncols=1,
            height_ratios=ratios,
            figsize=(24, len(data) * 0.7 + (len(data) - 1) * 0.3),
        )
    else:
        fig, axes = plt.subplots(
            nrows=1,
            ncols=len(data),
            width_ratios=ratios,
            figsize=(len(data) * 0.6 + (len(data) - 1) * 0.3, 20),
        )

    if len(data) == 1:
        axes = [axes]

    for i, _df in enumerate(data):
        # Add axis for colorbar
        divider = make_axes_locatable(axes[i])
        if orientation == "horizontal":
            cax = divider.append_axes("right", size="6%", pad=0.6)
        else:
            cax = divider.append_axes("bottom", size="5%", pad=0.2)
        cax.tick_params(labelsize=12)

        if orientation == "horizontal":
            kwargs = dict(
                xticklabels=1,
                yticklabels=[labels[i]],
            )
        else:
            kwargs = dict(
                yticklabels=1,
                xticklabels=[labels[i]],
            )
        ax = sb.heatmap(
            data=_df,
            cmap=cmaps[i],
            vmin=0,
            cbar_ax=cax,
            ax=axes[i],
            cbar_kws=dict(
                orientation=orientation,
            ),
            **kwargs,
        )

        if orientation == "horizontal":
            ax.tick_params(
                axis="y",
                which="both",
                labelsize=25,
                left=False,
                labelleft=True,
                right=False,
                labelright=False,
            )
            ax.set_xlabel("")
            ax.set_xticklabels(
                ax.get_xticklabels(),
                fontname="DejaVu Sans Mono",
                fontsize=13,
            )
            ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
            # Remove all but last x ticks & labels
            if i != len(data) - 1:
                ax.set_xticks([])
        else:
            ax.tick_params(
                axis="x",
                which="both",
                labelsize=25,
                bottom=False,
                labelbottom=False,
                top=False,
                labeltop=True,
            )
            ax.set_ylabel("")
            ax.set_yticklabels(
                ax.get_yticklabels(),
                fontname="DejaVu Sans Mono",
                fontsize=13,
                rotation=0,
            )
            # Remove all but last x ticks & labels
            if i != 0:
                ax.set_yticks([])

    if orientation == "horizontal":
        vertical_space = 0.7
        horizontal_space = 1.0
    else:
        vertical_space = 0.4
        horizontal_space = 1.0
    fig.subplots_adjust(wspace=horizontal_space, hspace=vertical_space)

    return fig, axes


def is_plotly_colorscale(colorscale):
    if colorscale.endswith("_r"):
        colorscale = colorscale.split("_r")[0]
    return colorscale in plotly.colors.named_colorscales()


def plotly_to_matplotlib_colorscale(colorscale, n=256):
    """
    Convert a named Plotly colorscale into a Matplotlib colormap.

    Arguments:
        colorscale (str): Plotly named colorscale.

    Returns:
        cmap (matplotlib.colors.LinearSegmentedColormap): Matplotlib colormap object.
    """
    # Sample colors from Plotly colorscale as RGB strings
    colors = plotly.colors.sample_colorscale(
        colorscale, np.linspace(0, 1, num=n).tolist()
    )
    # Convert colors to colortuples like (0.5, 0.1, 0.9)
    colors = list(
        map(
            compose(
                plotly.colors.unconvert_from_RGB_255,
                plotly.colors.unlabel_rgb,
            ),
            colors,
        ),
    )
    # Make colormap
    return matplotlib.colors.LinearSegmentedColormap.from_list(colorscale, colors)


def highlight_states(ax, highlight, y_extent, color="red", alpha=0.25):
    if highlight is not None:
        # Highlight the columns corresponding to True entries
        for i, state in enumerate(highlight):
            if state:
                rect = patches.Rectangle(
                    (i - 0.5, -0.5),
                    1,
                    y_extent,
                    linewidth=1,
                    edgecolor="none",
                    facecolor=color,
                    alpha=alpha,
                )
                ax.add_patch(rect)


def state_plot(states, output_path=None, ax=None, aspect=1):
    states = np.array(states)
    n = states.shape[1]

    if ax is None:
        ax = plt.gca()

    # Set the background of the axis to be transparent
    ax.patch.set_alpha(0)

    ax.imshow(
        states.T,
        cmap="gray_r",
        vmin=-0.1,
        vmax=1,
        aspect=aspect,
        interpolation="none",
        origin="lower",
    )

    ax.grid(False)
    ax.set_xticks([])  # Remove x-axis tick labels
    ax.set_yticks(range(n), [], fontsize=10, fontname="DejaVu Sans Mono")
    ax.set_ylabel("sensory\ninterface\nstate", horizontalalignment="left")
    ax.yaxis.set_label_coords(-0.020, 0.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)

    return ax


def activity_figure(
    states,
    datasets,
    colors,
    highlight=None,
    highlight_color="orange",
    ylabels=[],
    figsize=None,
):
    states = np.array(list(states))

    state_plot_aspect = 0.8
    if figsize is None:
        figsize = (0.19 * datasets, 1.5 * len(datasets) + state_plot_aspect)
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(
        1 + len(datasets), 1, height_ratios=[0.8] * len(datasets) + [state_plot_aspect]
    )
    axes = [fig.add_subplot(gs[0])]
    for i in range(1, len(datasets)):
        axes.append(fig.add_subplot(gs[i], sharey=axes[0]))
    axes.append(fig.add_subplot(gs[-1]))

    max_val = max(np.max(data) for data in datasets)
    ylim_top = max_val * 1.10

    ylabel_xcoord = -0.02

    for ax, data, color, ylabel in zip(axes[:-1], datasets, colors, ylabels):
        ax = sb.pointplot(
            x=np.arange(len(data)),
            y=data,
            ax=ax,
            color=color,
        )
        highlight_states(
            ax, highlight, y_extent=ylim_top, color=highlight_color, alpha=0.25
        )
        ax.set_ylim(bottom=0, top=ylim_top)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=1))
        ax.yaxis.label.set_ha("center")
        ax.yaxis.label.set_va("bottom")
        # ax1.yaxis.set_label_coords(ylabel_xcoord, 1.0)
        ax.legend("", frameon=False)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("")
        ax.set_xticks([])
        ax.set_xticklabels([])
        ax.patch.set_alpha(0)

    axes[-1] = state_plot(states, ax=axes[-1], aspect=state_plot_aspect)
    highlight_states(
        axes[-1], highlight, y_extent=states.shape[1], color=highlight_color, alpha=0.25
    )
    axes[-1].yaxis.label.set_ha("left")
    axes[-1].yaxis.label.set_va("bottom")
    axes[-1].yaxis.set_label_coords(ylabel_xcoord, 0.0)

    # Adjust the spacing between subplots
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.10)
    return fig, axes
