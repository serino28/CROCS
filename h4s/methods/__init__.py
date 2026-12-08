"""Method registry: name -> class, plus a state-dispatching loader."""

from __future__ import annotations

from .base import Method, FitData
from .vanilla import Vanilla
from .arditi import Arditi
from .concat import Concat
from .signature import Signature
from .circuit import Circuit

REGISTRY: dict[str, type[Method]] = {
    Vanilla.name: Vanilla,
    Arditi.name: Arditi,
    Concat.name: Concat,
    Signature.name: Signature,
    Circuit.name: Circuit,
}


def make_method(name: str) -> Method:
    if name not in REGISTRY:
        raise ValueError(f"unknown method '{name}' (known: {list(REGISTRY)})")
    return REGISTRY[name]()


def method_from_state(state: dict) -> Method:
    return REGISTRY[state["name"]].from_state(state)


__all__ = ["Method", "FitData", "REGISTRY", "make_method", "method_from_state",
           "Vanilla", "Arditi", "Concat", "Signature", "Circuit"]
