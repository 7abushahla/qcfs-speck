"""Token offsets per layer from the integer reference, and the budget rule for the integer threshold.

For every layer the arm-and-check offset must exceed v(t-1) + P(t) - Theta on every neuron and step, P being the
positive-only contributions of the step (docs/arm-and-check-tokens.pdf). B_cal is that maximum over the calibration
images plus one, B adds the margin max(2, ceil(0.1 B_cal)), and the synaptic regime needs B <= 127. B_static is the
weight-only bound of the lemma, with the per-feature integer bias in it: P_max is the largest positive drive of a
feature, amp times its positive kernel sum plus max(b_f, 0), and N_min the most negative, amp times its negative kernel
sum plus min(b_f, 0). The per-step drive is linear in Theta, so the threshold a layer can afford follows from one
reference run: that is theta_from_budget.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .layers import Layer, bias_frames
from .reference import reference

FLOOR, CEIL, SYNAPTIC = -32768, 32767, 127


def _amp_in(layers, l):
    """Largest input count per step: 1 for bit planes and plain spikes, 4 after a 2 by 2 sum pool."""
    return 1 if l == 0 or layers[l - 1].pool_after == 1 else layers[l - 1].pool_after ** 2


def _trace_extremes(layers, images, T, k, planes, device=None, batch=25):
    """The calibration's per-layer trace statistics, (worst, vmin, vmax), from the integer reference run on batches of
    images on `device` (float64 on the GPU is exact for these integers, the chip-faithful rule unchanged): worst[l] is
    (max over images and steps of v(t-1) + pos(t) - theta, (image, step)) and vmin[l], vmax[l] the state extremes."""
    from .encoding import planes_from_image
    from .reference import sum_pool
    n = len(layers)
    dev = torch.device(device) if device is not None else torch.device("cpu")
    Ls = [L.to(dev) for L in layers]
    worst = [(-math.inf, None)] * n
    vmin = [math.inf] * n
    vmax = [-math.inf] * n
    for start in range(0, len(images), batch):
        imgs = images[start:start + batch]
        x0 = torch.stack([planes_from_image(im, k) if planes else torch.as_tensor(im) for im in imgs]).double().to(dev)
        v = [torch.full((len(imgs),) + L.shape, float(L.v0), dtype=torch.float64, device=dev) for L in Ls]
        for t in range(T):
            x = x0
            for l, L in enumerate(Ls):
                I = L.drive_batch(x)
                pos = L.drive_pos_batch(x)
                val = (v[l] + pos - L.theta).flatten(1).max(dim=1).values   # per image, before this step's update
                m, i = val.max(dim=0)
                if float(m) > worst[l][0]:
                    worst[l] = (float(m), (start + int(i), t))
                m = v[l] + I
                s = (m >= L.theta).double()
                v[l] = m - s * L.theta
                vmin[l] = min(vmin[l], float(v[l].min()))
                vmax[l] = max(vmax[l], float(v[l].max()))
                x = F.avg_pool2d(s, L.pool_after) * (L.pool_after ** 2) if L.pool_after > 1 else s
    return worst, vmin, vmax


def _trace_extremes_sequential(layers, images, T, k, planes):
    """The same statistics image by image through `reference` (the original path, kept for the equality test)."""
    from .reference import reference
    n = len(layers)
    worst = [(-math.inf, None)] * n
    vmin = [math.inf] * n
    vmax = [-math.inf] * n
    for i, img in enumerate(images):
        spikes, states, pos = reference(layers, img, T, k, planes)
        for l, L in enumerate(layers):
            for t in range(T):
                vprev = states[l][t - 1].double() if t else torch.full(L.shape, float(L.v0), dtype=torch.float64)
                val = float((vprev + pos[l][t] - L.theta).max())
                if val > worst[l][0]:
                    worst[l] = (val, (i, t))
                vmin[l] = min(vmin[l], float(states[l][t].min()))
                vmax[l] = max(vmax[l], float(states[l][t].max()))
    return worst, vmin, vmax


def calibrate(layers, images, T, k=4, planes=True, margin_frac=0.1, margin_min=2, device=None, batch=25,
              sequential=False):
    """Per layer: B_cal, B, B_static, state extremes, used weight range, bias extremes and frames, feasibility under
    B <= 127. The trace runs on `device` in batches (None: the CPU); sequential=True takes the image-by-image path."""
    if sequential:
        worst, vmin, vmax = _trace_extremes_sequential(layers, images, T, k, planes)
    else:
        worst, vmin, vmax = _trace_extremes(layers, images, T, k, planes, device, batch)
    out = []
    for l, L in enumerate(layers):
        amp = _amp_in(layers, l)
        wpos = L.w.clamp(min=0).double().sum(dim=(1, 2, 3))
        wneg = L.w.clamp(max=0).double().sum(dim=(1, 2, 3))
        b = L.bias.double()
        P_max = float((amp * wpos + b.clamp(min=0)).max())      # per feature, the kernel's positive sum plus max(b, 0)
        N_min = float((amp * wneg + b.clamp(max=0)).min())      # per feature, the kernel's negative sum plus min(b, 0)
        V_max, V_min = float(L.v0), float(L.v0)
        for _ in range(1, T):
            V_max = max(L.theta - 1, V_max + P_max - L.theta)
            V_min = min(0.0, V_min + N_min)
        B_cal = int(math.floor(worst[l][0])) + 1
        B = B_cal + max(margin_min, math.ceil(margin_frac * B_cal))
        B_static = int(V_max + P_max - L.theta + 1)
        out.append(dict(
            layer=L.name, theta=L.theta, v0=L.v0, cin=L.cin, cout=L.cout, k=L.k, pool_after=L.pool_after,
            used_w_min=int(L.w.min()), used_w_max=int(L.w.max()),
            bias_max=int(L.bias.abs().max()) if L.bias.numel() else 0,   # largest |b_f|
            bias_min=int(L.bias.min()) if L.bias.numel() else 0,         # the most negative b_f
            bias_frames=bias_frames(L.bias),                             # int8 bias frames per step
            bound_cal=worst[l][0], at_image_step=worst[l][1], B_cal=B_cal, B=B,
            P_max=P_max, N_min=N_min, V_max=V_max, V_min=V_min, B_static=B_static,
            state_min=int(vmin[l]), state_max=int(vmax[l]),
            floor_margin=int(vmin[l] - B - FLOOR),            # armed state u = v - B must stay above the floor
            sat_margin=int(CEIL - (vmax[l] + P_max)),         # checked state plus one step's drive within int16
            feasible_cal=B <= SYNAPTIC, feasible_static=B_static <= SYNAPTIC,
            n_images=len(images), T=T))
    return out


def theta_from_budget(model, images, T, k=None, margin_frac=0.1, margin_min=2, budget=SYNAPTIC, passes=3,
                      start_quantile=1.0, device=None):
    """Choose each layer's even integer threshold as the largest that keeps its calibrated offset within the budget.

    Starts from the no-clipping threshold (choose_theta_ints at quantile 1.0, the weights fill int8 without clipping),
    measures B per layer on the calibration images, scales each theta by (budget - margin) / B since the drive is
    linear in theta, rounds down to an even integer, and repeats to absorb the rounding of the integer weights.
    Writes the thresholds into the model and returns (thetas, calibration report at the chosen thetas).
    """
    from Models.speck import choose_theta_ints, freeze_theta_ints
    from .layers import layers_from_model
    k = int(model.pixel_bits) if k is None else k
    thetas = choose_theta_ints(model, q=start_quantile, adapt=False)
    report = None
    for _ in range(passes):
        layers = layers_from_model(model)
        report = calibrate(layers, images, T, k, True, margin_frac, margin_min, device=device)
        changed = False
        for conv_spec, r in zip(_convs(model), report):
            if r["B"] > budget:
                target = budget - max(margin_min, math.ceil(margin_frac * budget))
                new = int(max(2, (r["theta"] * target / max(r["B_cal"], 1)) // 2 * 2))
                if new < r["theta"]:
                    conv_spec.theta_int = new
                    changed = True
        if not changed:
            break
    thetas = freeze_theta_ints(model)
    layers = layers_from_model(model)
    report = calibrate(layers, images, T, k, True, margin_frac, margin_min, device=device)
    return thetas, report


def _convs(model):
    from Models.speck import TiedQATConv2d
    return [m for m in model.body if isinstance(m, TiedQATConv2d)]


def ladder_step(thetas, report):
    """The plan's fallback: halve the threshold of every infeasible layer (even, at least 2)."""
    return [max(2, (t // 2) // 2 * 2) if not r["feasible_cal"] else t for t, r in zip(thetas, report)]


def theta_from_range(model, images, T, k=None, margin_frac=0.1, margin_min=2, ceil=CEIL, floor=FLOOR, passes=3,
                     start_quantile=1.0, device=None):
    """Under threshold scheduling the one numerical condition is the membrane range: on the calibration images every
    accumulated state must stay below the raised threshold (a state that reaches 32767 fires) and above the floor.
    Start from the weight-range thresholds (quantile 1.0, integers filling int8), run the integer reference, and where
    a layer's largest state plus one step's positive drive exceeds the ceiling (or its smallest state plus one step's
    negative drive goes below the floor) scale that layer's theta down by the ratio, with margin, rounding to an even
    integer; the states are linear in theta, so one pass nearly lands and two more absorb the rounding (with
    start_quantile=None the thresholds the model carries are the starting point, the re-cap after a fine-tune). The layers
    that are capped lose weight resolution in that ratio; the rest keep int8. Returns (thetas, report, capped) with
    capped the per-layer scale factor applied (1.0 where the weight-range theta fits)."""
    from Models.speck import choose_theta_ints, freeze_theta_ints
    from .layers import layers_from_model
    k = int(model.pixel_bits) if k is None else k
    if start_quantile is not None:          # None: cap from the thresholds the model already carries (a re-cap)
        choose_theta_ints(model, q=start_quantile, adapt=False)
    convs = _convs(model)
    theta0 = [c.theta_int for c in convs]
    report = None
    for _ in range(passes):
        layers = layers_from_model(model)
        report = calibrate(layers, images, T, k, True, margin_frac, margin_min, device=device)
        changed = False
        for conv, r in zip(convs, report):
            top = r["state_max"] + r["P_max"]                      # the largest value a state can reach next step
            bottom = r["state_min"] + r["N_min"]                    # the smallest
            lim_top = ceil - max(margin_min, math.ceil(margin_frac * ceil))
            lim_bottom = floor + max(margin_min, math.ceil(margin_frac * -floor))
            f = 1.0
            if top > lim_top:
                f = min(f, lim_top / top)
            if bottom < lim_bottom:
                f = min(f, lim_bottom / bottom)
            if f < 1.0:
                new = int(max(2, (r["theta"] * f) // 2 * 2))
                if new < r["theta"]:
                    conv.theta_int = new
                    changed = True
        if not changed:
            break
    thetas = freeze_theta_ints(model)
    layers = layers_from_model(model)
    report = calibrate(layers, images, T, k, True, margin_frac, margin_min, device=device)
    capped = [t / t0 for t, t0 in zip(thetas, theta0)]
    return thetas, report, capped


def range_ok(report, ceil=CEIL, floor=FLOOR) -> bool:
    """Every layer's calibrated states plus one step's drive stay within the membrane range."""
    return all(r["state_max"] + r["P_max"] < ceil and r["state_min"] + r["N_min"] > floor for r in report)
