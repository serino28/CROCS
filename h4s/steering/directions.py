"""Extraction of steering directions from a fitted bundle.

Each method is steered *according to its own hypothesis*:
  * ``signature`` — per-head LDA direction, injected on ALL selected heads;
  * ``concat``    — per-head chunks of the logistic-regression weight (preserving
    relative magnitudes), on ALL heads;
  * ``vanilla``   — the logistic direction in the residual stream (best layer);
  * ``arditi``    — the difference-of-means refusal direction in the residual;
  * ``circuit``   — the signature primitive restricted to the circuit's SOURCE
    heads, letting the forward pass propagate to the rest (source + propagation).

All head-space directions are unit-normalised over the whole K-head block and then
split per head, so the total injected norm is comparable across methods. The scalar
``sigma`` (block / residual norm) is applied later, at hook time.
"""

from __future__ import annotations

import numpy as np


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float32)
    n = np.linalg.norm(v)
    return v / n if n > 1e-8 else v


def _logreg_raw_dir(pipe) -> np.ndarray:
    """Raw decision direction of a StandardScaler+LogisticRegression pipeline:
    coef / scale (maps back to the original activation space)."""
    lr = pipe.named_steps["logisticregression"]
    sc = pipe.named_steps["standardscaler"]
    return lr.coef_[0] / sc.scale_


# ---------------------------------------------------------------------------
# Circuit topology (from the learned edges)
# ---------------------------------------------------------------------------

def circuit_sources(circuit_state: dict, top_heads: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Root heads of the strong-edge sub-graph (appear as source but never as dest).
    Fallback: heads at the minimum layer."""
    edges = circuit_state.get("top_edges", [])
    if not edges:
        lmin = min(l for l, _ in top_heads)
        return [hh for hh in top_heads if hh[0] == lmin]
    srcs = {tuple(s) for (s, t, w) in edges}
    dests = {tuple(t) for (s, t, w) in edges}
    roots = [s for s in srcs if s not in dests]
    if not roots:
        lmin = min(s[0] for s in srcs)
        roots = [s for s in srcs if s[0] == lmin]
    return roots


def circuit_sink(circuit_state: dict) -> list[tuple[int, int]]:
    """Pure sink head(s): appear as dest but never as source (the aggregator)."""
    edges = circuit_state.get("top_edges", [])
    if not edges:
        return []
    srcs = {tuple(s) for (s, t, w) in edges}
    dests = [tuple(t) for (s, t, w) in edges]
    pure = [t for t in set(dests) if t not in srcs]
    if pure:
        return pure
    from collections import Counter
    return [Counter(dests).most_common(1)[0][0]]


# ---------------------------------------------------------------------------
# Build all steering directions from the bundle states
# ---------------------------------------------------------------------------

def build_directions(states: dict, head_dim: int) -> dict:
    """``states``: {method_name: method.to_state()}. Returns a dict
    {method: spec} where spec is either a head-space or residual-space direction."""
    d = head_dim
    sig = states["signature"]
    heads = [tuple(h) for h in sig["heads"]]
    K = len(heads)

    # signature: stack unit per-head w, normalise the whole block, split per head
    sig_block = _unit(np.concatenate([_unit(sig["ws"][i]) for i in range(K)]))
    sig_items = [(heads[i][0], heads[i][1], sig_block[i * d:(i + 1) * d]) for i in range(K)]

    out: dict = {}
    out["signature"] = {"space": "head", "items": sig_items}

    # concat: logistic weight in the K*d space, unit over block, split per head
    con = _unit(_logreg_raw_dir(states["concat"]["suite"]["classifiers"]["LogReg"]))
    out["concat"] = {"space": "head",
                     "items": [(heads[i][0], heads[i][1], con[i * d:(i + 1) * d]) for i in range(K)]}

    # vanilla: residual logistic direction at its best layer
    out["vanilla"] = {"space": "resid", "layer": states["vanilla"]["best_layer"],
                      "dir": _unit(_logreg_raw_dir(states["vanilla"]["clf"]))}

    # arditi: faithful directional ablation of the refusal direction across ALL layers
    # (Arditi et al.). Direction extracted at its best layer, ablated everywhere.
    if "arditi" in states:
        out["arditi"] = {"space": "ablate", "layer": states["arditi"]["best_layer"],
                         "dir": _unit(states["arditi"]["direction"])}

    # circuit: signature primitive restricted to the source heads (+ propagation)
    if "circuit" in states:
        src = set(circuit_sources(states["circuit"], heads))
        out["circuit"] = {"space": "head",
                          "items": [it for it in sig_items if (it[0], it[1]) in src],
                          "sources": sorted(src)}

    # expose the signature per-head items + circuit topology for the controls
    out["_sig_items"] = sig_items
    return out
