# utils/inspect.py

import itertools
import string

from .convert import ces2df


def show_ces(distinctions, strip_numbers_up_to=3):
    df = ces2df(distinctions, distinctions.subsystem)
    df["reflexive_cause"] = df["mechanism"] == df["cause"]
    df["reflexive_effect"] = df["mechanism"] == df["effect"]
    df["reflexive"] = df["reflexive_cause"] & df["reflexive_effect"]
    if strip_numbers_up_to:
        for col in ["mechanism", "cause", "effect"]:
            for i in range(strip_numbers_up_to):
                df[col] = df[col].map(lambda x: x.replace(str(i), ""))
    return df


def all_equal(iterable, key=None):
    g = itertools.groupby(iterable, key=key)
    return next(g, True) and not next(g, False)


def _roll(alphabet, elements, shift, N):
    idx = [(alphabet.index(x) + shift) % N for x in elements]
    return sorted([alphabet[i] for i in idx])


def roll_label(label, shift, N):
    label = label.lower()
    rolled = _roll(string.ascii_lowercase, label, shift, N)
    return "".join(
        x.upper() if original.isupper() else x for x, original in zip(rolled, label)
    )


def roll_nodes(nodes, shift, all_nodes):
    all_nodes = list(all_nodes)
    return tuple(_roll(all_nodes, nodes, shift, len(all_nodes)))


def roll_node_set(node_set, shift, all_nodes):
    return tuple(roll_nodes(nodes, shift, all_nodes) for nodes in node_set)
