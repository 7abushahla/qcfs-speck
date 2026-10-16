"""The uneven error, layer by layer: the ordinary step schedule's window counts against the represented ANN's.

Under the step schedule each layer fires on the partial input of the layers before it; under completion (and in the
represented ANN) it counts clip(floor((I + T b)/Theta + 1/2), 0, T) on the whole window. The difference is the uneven
error (Corollary 1). This module measures it per layer on a set of images: neurons whose window count differs, the
direction and size of the difference, and the fraction of neurons whose window drive sits near a rounding boundary,
where a count flips on a small timing change.
"""
import torch

from .reference import predict_logits, reference, reference_logits, represented_counts, represented_logits


def boundary_fraction(layers, img, T, k=4, planes=True, margin=0.1) -> list:
    """Per layer: fraction of neurons whose (I + T b)/Theta + 1/2 lies within `margin` of an integer and whose count is
    not clipped (0 < drive < T), the neurons a timing change can flip."""
    from .reference import _input, sum_pool
    x = _input(layers, img, k, planes) * T
    out = []
    for L in layers:
        I = L.conv(x) + T * L.bias.double()[:, None, None]
        d = I / L.theta + 0.5
        inside = (d > 0) & (d < T)
        near = ((d - d.round()).abs() <= margin) & inside
        out.append(float(near.double().mean()))
        c = torch.clamp(torch.floor(d), 0, T)
        x = sum_pool(c, L.pool_after) if L.pool_after > 1 else c
    return out


def uneven_profile(layers, img, T, k=4, planes=True) -> dict:
    """One image: per layer the step-schedule window counts against the represented counts."""
    spikes, _, _ = reference(layers, img, T, k, planes)
    step = [torch.stack(s).sum(0) for s in spikes]
    rep = represented_counts(layers, img, T, k, planes)
    rows = []
    for s, r in zip(step, rep):
        d = (s - r)
        rows.append(dict(n=int(d.numel()), diff=int((d != 0).sum()), over=int((d > 0).sum()),
                         under=int((d < 0).sum()), abs_sum=int(d.abs().sum()), max_abs=int(d.abs().max())))
    return dict(layers=rows,
                pred_step=predict_logits(reference_logits(layers, img, T, k, planes)),
                pred_rep=predict_logits(represented_logits(layers, img, T, k, planes)),
                boundary=boundary_fraction(layers, img, T, k, planes))


def accumulate(profiles: list, labels: list) -> dict:
    """Sum the per-image profiles into per-layer totals and decision counts."""
    n_layers = len(profiles[0]["layers"])
    tot = [dict(n=0, diff=0, over=0, under=0, abs_sum=0, max_abs=0) for _ in range(n_layers)]
    bound = [0.0] * n_layers
    agree = correct_step = correct_rep = 0
    for p, y in zip(profiles, labels):
        for l, r in enumerate(p["layers"]):
            for key in ("n", "diff", "over", "under", "abs_sum"):
                tot[l][key] += r[key]
            tot[l]["max_abs"] = max(tot[l]["max_abs"], r["max_abs"])
            bound[l] += p["boundary"][l]
        agree += p["pred_step"] == p["pred_rep"]
        correct_step += p["pred_step"] == y
        correct_rep += p["pred_rep"] == y
    m = len(profiles)
    for l, r in enumerate(tot):
        r["diff_frac"] = r["diff"] / max(r["n"], 1)
        r["boundary_frac"] = bound[l] / m
    return dict(images=m, layers=tot, agree=agree, correct_step=correct_step, correct_rep=correct_rep)
