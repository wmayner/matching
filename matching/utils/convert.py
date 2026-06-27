# utils/convert.py

import string

import pandas as pd
import pyphi
from toolz import concat
from tqdm.auto import tqdm


def ria_to_dict(ria):
    return {
        "direction": {
            pyphi.Direction.CAUSE: "C",
            pyphi.Direction.EFFECT: "E",
        }[ria.direction],
        "mechanism": ria.mechanism,
        "purview": ria.purview,
        "potential_state": ria.specified_state.state,
        "phi": ria.phi,
        "mip": ria.partition,
    }


def mice_to_dict(mice, skip_ties=True):
    return {
        **ria_to_dict(mice.ria),
        "is_tie": None
        if skip_ties
        else len(set(mice.purview_ties + mice.state_ties + mice.partition_ties)) > 1,
        "distinction": mice,
    }


def empty_ces_df():
    return pd.DataFrame(
        columns=[
            "direction",
            "mechanism",
            "purview",
            "potential_state",
            "phi",
            "mip",
            "is_tie",
            "distinction",
        ]
    )


def flat_ces_to_df(flat_ces, ties=True, progress=True):
    if not flat_ces:
        return empty_ces_df()

    flat_ces_iter = unfold_ties(flat_ces) if ties else flat_ces
    if progress:
        flat_ces_iter = tqdm(flat_ces_iter)

    df = pd.DataFrame(list(map(mice_to_dict, flat_ces_iter)))

    if len(df):
        df["state"] = [flat_ces.subsystem.state] * len(df)

    for col in ["mechanism", "purview"]:
        df[col] = df[col].map(flat_ces.subsystem.node_labels.coerce_to_labels)

    return df


def ces_to_df(ces, **kwargs):
    flat_ces = pyphi.models.subsystem.FlatCauseEffectStructure(ces)
    if not hasattr(flat_ces,'subsystem'):
        flat_ces.subsystem = ces.subsystem
    return flat_ces_to_df(flat_ces, **kwargs)


def relation_to_dict(relation, node_labels=None):
    dct = {
        attr: getattr(relation, attr)
        for attr in ["phi", "purview", "mechanisms", "degree", "order"]
    }
    dct["directions"] = tuple(str(mice.direction)[0] for mice in relation.relata)
    if node_labels is not None:
        dct["mechanisms"] = tuple(map(node_labels.coerce_to_labels, dct["mechanisms"]))
        dct["purview"] = node_labels.coerce_to_labels(dct["purview"])
    return dct


def relations_to_df(relations, **kwargs):
    return pd.DataFrame(
        [relation_to_dict(relation, **kwargs) for relation in relations]
    )


def phi_structure_to_df(ps, node_labels=None):
    if node_labels is None:
        node_labels = ps.distinctions.subsystem.node_labels
    return pd.concat(
        [
            ces_to_df(ps.distinctions).assign(
                type="distinction"
            ),
            relations_to_df(ps.relations, node_labels=node_labels).assign(
                type="relation"
            ),
        ]
    )


def tpm_to_df(tpm, past_labels, future_labels):
    """Convert a state-by-node TPM to a dataframe."""
    tpm = pyphi.convert.to_2d(tpm)
    if tpm.shape[0] != 2 ** len(past_labels):
        raise ValueError(
            f"2D TPM is {tpm.shape}; {len(past_labels)} past nodes implies {2**len(past_labels)} states"
        )
    if tpm.shape[1] != len(future_labels):
        raise ValueError(
            f"2D TPM is {tpm.shape}; got {len(future_labels)} future nodes"
        )
    return pd.DataFrame(
        data=tpm,
        index=pd.MultiIndex.from_tuples(
            pyphi.utils.all_states(len(past_labels)), names=past_labels
        ),
        columns=future_labels,
    )


def subsystem_tpm_to_df(subsystem):
    """Return the TPM of a subsystem as a DataFrame."""
    node_labels = subsystem.node_labels.indices2labels(subsystem.node_indices)
    return tpm_to_df(
        subsystem.tpm[..., list(subsystem.node_indices)].squeeze(),
        past_labels=[l + "_p" for l in node_labels],
        future_labels=node_labels,
    )


def sbs_tpm_to_df(tpm, past_labels, future_labels):
    """Convert a state-by-state TPM to a dataframe."""
    return pd.DataFrame(
        data=tpm,
        index=pd.MultiIndex.from_tuples(
            pyphi.utils.all_states(len(past_labels)), names=past_labels
        ),
        columns=pd.MultiIndex.from_tuples(
            pyphi.utils.all_states(len(future_labels)), names=future_labels
        ),
    )


def subsystem_tpm_to_sbs_df(subsystem):
    """Return the TPM of a subsystem as a DataFrame."""
    node_labels = subsystem.node_labels.indices2labels(subsystem.node_indices)
    tpm = pyphi.convert.sbn2sbs(
        subsystem.tpm[..., list(subsystem.node_indices)].squeeze()
    )
    return sbs_tpm_to_df(
        tpm,
        past_labels=[l + "_p" for l in node_labels],
        future_labels=node_labels,
    )


def causal_link_to_df(causal_link):
    df = pd.DataFrame(
        {
            "alpha": c.alpha,
            "actual cause purview": tuple([c.ria.node_labels[i] for i in c.purview]),
            "actual cause state": substate(c.ria.state, c.purview),
            "MIP": c.ria.partition,
            "ties": None if len(c.extended_purview) == 1 else len(c.extended_purview),
            "causal_link": c,
        }
        for c in causal_link
    )
    return df


def flat_ces(
    subsystem, mechanisms=None, purviews=None, cause_purviews=None, effect_purviews=None
):
    """
    returns all distinctions for a subsystem (constrained by the mechanisms and purviews provided)
    """
    if mechanisms is None:
        mechanisms = tuple(pyphi.utils.powerset(subsystem.node_indices, nonempty=True))
    if purviews is None:
        purviews = tuple(pyphi.utils.powerset(subsystem.node_indices, nonempty=True))

    causes = [
        subsystem.mic(mechanism, purviews=(cause_purviews or purviews))
        for mechanism in mechanisms
    ]
    effects = [
        subsystem.mie(mechanism, purviews=(effect_purviews or purviews))
        for mechanism in mechanisms
    ]

    # adding subsystem to each mice, for compatibility with later function
    for mice in causes:
        mice.subsystem = subsystem
    for mice in effects:
        mice.subsystem = subsystem

    return pyphi.models.subsystem.FlatCauseEffectStructure(
        [mice for mice in causes + effects if mice.phi > 0]
    )


def unfold_ties(flat_ces, skip_ties=True):
    if skip_ties:
        return flat_ces
    else:
        return pyphi.models.subsystem.FlatCauseEffectStructure(
            list(
                concat(
                    [
                        tuple(set(distinction.state_ties + distinction.purview_ties))
                        for distinction in flat_ces
                    ]
                )
            ),
            subsystem=flat_ces.subsystem,
        )


def i2n(mech, subsystem):
    return strp(subsystem.indices2nodes(mech))


def strip_punct(s, state=True):
    if state:
        return str(
            s.translate(
                str.maketrans({key: None for key in string.punctuation})
            ).replace(" ", "")
        )
    else:
        return str(
            s.translate(
                str.maketrans({key: None for key in string.punctuation if key != ","})
            ).replace(" ", "")
        )


def strp(x, state=True):
    return strip_punct(str(x), state)


def sepces2df(sepces, subsystem, csv_name=None):
    s = subsystem
    ces_list = [
        (
            strp(i2n(m.mechanism, s)),
            m.direction.name,
            strp(i2n(m.purview, s)),
            strp(m.specified_state),
            m.phi,
        )
        for m in sepces
    ]

    df = pd.DataFrame(
        ces_list, columns=["mechanism", "direction", "purview", "state", "phi"]
    )

    if csv_name:
        df.to_csv(csv_name)
    return df


def ces2df(ces, node_labels=None):
    node_labels = ces.subsystem.node_labels
    if node_labels:
        i2n = node_labels.coerce_to_labels
    else:
        i2n = lambda x: x

    ces_list = [
        (
            strp(i2n(d.mechanism), state=False),
            strp(d.mechanism_state),
            d.phi,
            strp(i2n(d.cause.purview), state=False),
            strp(d.cause.specified_state.state)
            if hasattr(d.cause.specified_state, "state")
            else "na",
            d.cause.phi,
            strp(i2n(d.effect.purview), state=False),
            strp(d.effect.specified_state.state)
            if hasattr(d.effect.specified_state, "state")
            else "na",
            d.effect.phi,
        )
        for d in ces
    ]

    df = pd.DataFrame(
        ces_list,
        columns=[
            "mechanism",
            "mechanism_state",
            "phi",
            "cause_purview",
            "cause_state",
            "cause_phi",
            "effect_purview",
            "effect_state",
            "effect_phi",
        ],
    )

    return df


def structures2df(structures):

    ces_list = [
        (
            strp(structure.sia.current_state),
            structure.big_phi,
            len(structure.distinctions),
            sum(structure.distinctions.phis),
            len(structure.relations),
            structure.relations.sum_phi(),
            strp(structure.sia.system_state.cause.state),
            strp(structure.sia.system_state.cause.state),
            structure.sia.phi,
        )
        for structure in structures
    ]

    df = pd.DataFrame(
        ces_list,
        columns=[
            "state",
            "big phi",
            "#distinctions",
            "phi_d",
            "#relations",
            "phi_r",
            "cause",
            "effect",
            "system_phi",
        ],
    )

    return df
