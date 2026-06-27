import numpy as np
import plotly.colors
from pyphi.visualize.phi_structure.theme import DefaultTheme, Theme
from pyphi.visualize.phi_structure.colors import standardize_colors

from .load import load_pickle
from .paths import get_path
from .utils import get_triggering_coefficient

EMBEDDING_PARAMS = dict(
    metric="dice",
    # Include all mechanisms
    n_neighbors=1e4,
    min_dist=0.8,
    n_components=2,
    random_state=19028451,
)

BRIGHT_COLORSCALE = "ice_r"
DULL_COLORSCALE = "greys"
COLORSCALES = dict(
    phi=BRIGHT_COLORSCALE,
    perception=DULL_COLORSCALE,
    mechanism=BRIGHT_COLORSCALE,
    triggering_coefficient=DULL_COLORSCALE,
    highlight=BRIGHT_COLORSCALE,
    background=DULL_COLORSCALE,
)
CMAX_PATHS = dict(
    phi=get_path("CMAX_PHI"),
    perception=get_path("CMAX_PERCEPTION"),
    triggering_coefficient=get_path("CMAX_TRIGGERING_COEFFICIENT"),
    mechanism=get_path("CMAX_PHI"),
    highlight=get_path("CMAX_PHI"),
    background=get_path("CMAX_PHI"),
)


def coloraxis_key(i):
    return "coloraxis" + (str(i) if i != 1 else "")


COLORAXES = dict(
    zip(COLORSCALES, list(map(coloraxis_key, range(1, 1 + len(COLORSCALES)))))
)


def get_coloraxis_theme():
    return Theme(
        layout={
            COLORAXES[key]: dict(
                cmin=0,
                cmax=load_pickle(path),
                colorbar_title=key,
                colorscale=COLORSCALES[key],
            )
            for key, path in CMAX_PATHS.items()
        },
    )


CAUSE_COLOR = "#EB5757"
# CAUSE_COLOR = "#8D3D00"
EFFECT_COLOR = "#219653"
# EFFECT_COLOR = "#006146"
CE_COLOR = standardize_colors(
    plotly.colors.find_intermediate_color(
        *standardize_colors([CAUSE_COLOR, EFFECT_COLOR], colortype="tuple"),
        0.5,
    ),
    colortype="rgb",
)[0]

_halfwidth = 13.8
XRANGE = YRANGE = [-_halfwidth, _halfwidth]
MARKER_SIZE = 20


def _get_default_theme():
    EMBEDDING = load_pickle(get_path("EMBEDDING"))

    for subset, coords in EMBEDDING.items():
        EMBEDDING[subset] = np.append(coords, 0.0)

    MECHANISM_MAPPING = EMBEDDING.copy()
    PURVIEW_MAPPING = EMBEDDING.copy()

    return DefaultTheme(
        pointsizerange=(30, 80),
        linewidthrange=(1, 20),
        fontsize=40,
        labels=dict(
            postprocessor=(
                lambda s: (
                    s
                    if len(s) == 1 or len(s) >= 5 or s.upper() in ["CDE", "BCD"]
                    else ""
                )
            ),
        ),
        show=dict(
            mechanism_purview_links=True,
            cause_effect_links=False,
            three_faces=False,
        ),
        geometry=dict(
            purviews=dict(
                mapping=PURVIEW_MAPPING,
                coordinate_kwargs=dict(
                    direction_offset=9,
                    subset_offset_radius=0.5,
                    state_offset_radius=0.25,
                    scale=[1.2, 1.2, 1.0],
                    translate=[0, 2, 0],
                ),
            ),
            mechanisms=dict(
                mapping=MECHANISM_MAPPING,
                coordinate_kwargs=dict(
                    scale=[1.0, 0.75, 1.0],
                    translate=[0, -6, 0],
                ),
            ),
        ),
        direction=dict(
            cause_color=CAUSE_COLOR,
            effect_color=EFFECT_COLOR,
        ),
        mechanisms=dict(
            mode="text+markers",
            marker=dict(
                opacity=1.0,
                coloraxis=COLORAXES["mechanism"],
                size=MARKER_SIZE,
                color="phi",
                line=dict(
                    width=1,
                ),
            ),
            textfont=dict(
                color=CE_COLOR,
            ),
        ),
        purviews=dict(
            marker=dict(
                size=MARKER_SIZE,
                color="phi",
                opacity=1.0,
                coloraxis=COLORAXES["phi"],
                line=dict(
                    width=1,
                ),
            ),
        ),
        mechanism_purview_links=dict(
            opacity=0.25,
            line=dict(
                width="phi",
            ),
        ),
        two_faces=dict(
            detail_threshold=0,
            opacity=1.0,
            line=dict(
                width=3,
                coloraxis=COLORAXES["phi"],
            ),
        ),
        layout=dict(
            width=2600,
            height=2200,
            font=dict(
                family="Roboto",
                size=30,
            ),
            plot_bgcolor="rgba(0, 0, 0, 0)",
            paper_bgcolor="rgba(0, 0, 0, 0)",
            scene=dict(
                camera=dict(
                    eye=dict(x=0.0, y=0.0, z=1.0),
                    up=dict(x=0.0, y=1.0, z=0.0),
                ),
                xaxis=dict(
                    range=XRANGE,
                ),
                yaxis=dict(
                    range=YRANGE,
                ),
            ),
            **{
                coloraxis: dict(
                    colorbar=dict(
                        y=0.1 * i,
                        len=0.1,
                    ),
                )
                for i, coloraxis in enumerate(COLORAXES.values())
            },
        ),
    )


def _get_triggering_base_theme():
    return Theme(
        _get_default_theme(),
        mechanisms=dict(
            marker=dict(
                opacity=1.0,
                color=get_triggering_coefficient,
                coloraxis=COLORAXES["triggering_coefficient"],
            ),
        ),
    )


def get_theme(name):
    if name == "phi":
        return _get_default_theme()
    if name == "highlight":
        HIGHLIGHT_MARKER_SIZE = 50
        HIGHLIGHT_TEXT_COLOR = "black"
        return Theme(
            _get_default_theme(),
            linewidthrange=(10, 30),
            labels=dict(
                postprocessor=None,
            ),
            show=dict(
                mechanisms=True,
                mechanism_purview_links=True,
            ),
            mechanisms=dict(
                marker=dict(
                    opacity=0.75,
                    color=CE_COLOR,
                    size=HIGHLIGHT_MARKER_SIZE,
                ),
                textfont=dict(
                    color=HIGHLIGHT_TEXT_COLOR,
                ),
            ),
            mechanism_purview_links=dict(
                opacity=1.0,
                line=dict(
                    width=30,
                ),
            ),
            purviews=dict(
                marker=dict(
                    opacity=1.0,
                    color="direction",
                    size=HIGHLIGHT_MARKER_SIZE,
                ),
                textfont=dict(
                    color=HIGHLIGHT_TEXT_COLOR,
                ),
            ),
            two_faces=dict(
                detail_threshold=200,
                opacity=1.0,
                line=dict(
                    coloraxis=COLORAXES["highlight"],
                    width="phi",
                ),
            ),
        )
    elif name == "background":
        return Theme(
            _get_default_theme(),
            show=dict(
                mechanisms=True,
                mechanism_purview_links=True,
            ),
            labels=dict(
                postprocessor=lambda x: "",
            ),
            direction=dict(
                cause_color="#000000",
                effect_color="#000000",
            ),
            purviews=dict(
                opacity=0.75,
                marker=dict(
                    coloraxis=COLORAXES["background"],
                ),
                textfont=dict(
                    color="direction",
                ),
            ),
            mechanisms=dict(
                opacity=0.75,
                marker=dict(
                    coloraxis=COLORAXES["background"],
                ),
            ),
            mechanism_purview_links=dict(
                opacity=0.1,
            ),
            two_faces=dict(
                opacity=0.75,
                line=dict(
                    coloraxis=COLORAXES["background"],
                ),
            ),
        )
    elif name == "triggering":
        return Theme(
            _get_triggering_base_theme(),
            show=dict(
                purviews=False,
                mechanisms=True,
                cause_effect_links=False,
                mechanism_purview_links=False,
                two_faces=False,
                three_faces=False,
            ),
            labels=dict(
                postprocessor=None,
            ),
            geometry=dict(
                mechanisms=dict(
                    coordinate_kwargs=dict(
                        translate=0,
                        scale=1.75,
                    ),
                ),
            ),
            mechanisms=dict(
                textfont=dict(
                    size=50,
                ),
                marker=dict(
                    size=get_triggering_coefficient,
                ),
            ),
            pointsizerange=(10, 100),
        )
    elif name == "perception":
        return Theme(
            _get_triggering_base_theme(),
            mechanisms=dict(
                marker=dict(
                    opacity=0.99,
                ),
            ),
            purviews=dict(
                marker=dict(
                    opacity=0.99,
                    size="perception",
                    color="perception",
                    coloraxis=COLORAXES["perception"],
                ),
            ),
            two_faces=dict(
                opacity=0.99,
                line=dict(
                    color="perception",
                    coloraxis=COLORAXES["perception"],
                    width=3,
                ),
            ),
        )
