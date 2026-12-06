"""Package defaults: the locked analysis profile and small reference tables."""

from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent
LOCKED_PROFILE = CONFIG_DIR / "locked_profile.yaml"
CELLCYCLE_GENES = CONFIG_DIR / "cellcycle_tirosh_mouse.csv"


@lru_cache(maxsize=None)
def _load(path: str) -> dict:
    # parsed once per path; callers receive deep copies (locked_profile), so the cache is never mutated
    with open(path) as fh:
        return yaml.safe_load(fh)


def locked_profile(path: str | Path | None = None) -> dict:
    """Return the locked profile as a nested dict (a copy; safe to modify)."""
    return copy.deepcopy(_load(str(path or LOCKED_PROFILE)))


def section(name: str) -> dict:
    """One top-level section of the locked profile (e.g. ``"gate1"``, ``"gate2"``), as a copy."""
    return locked_profile()[name]


def cellcycle_genes(var_names=None, column: str = "mouse") -> tuple[list[str], list[str]]:
    """Tirosh et al. S and G2/M genes (mouse orthologues: 43 S, 54 G2/M).

    ``column``: ``"mouse"`` (current MGI symbols) or ``"mouse_wot_release"`` (symbols as named in the
    WOT tutorial release). If ``var_names`` is given, genes absent from it are dropped.
    """
    import pandas as pd

    t = pd.read_csv(CELLCYCLE_GENES)
    s = t.loc[t["phase"] == "S", column].astype(str).tolist()
    g = t.loc[t["phase"] == "G2M", column].astype(str).tolist()
    if var_names is not None:
        present = set(map(str, var_names))
        s = [x for x in s if x in present]
        g = [x for x in g if x in present]
    return s, g
