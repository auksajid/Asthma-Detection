"""Exact Shapley values over modalities, plus Grad-CAM on the spectrogram."""
from itertools import combinations
from math import factorial

import torch

from .engine import INPUTS

MODALITIES = ("mel", "hand", "physio", "env")


def modality_shapley(risk_fn, item):
    """Contribution of each modality to the risk score. Baseline = training mean (zero)."""
    n, cache = len(MODALITIES), {}

    def value(keep):
        if keep not in cache:
            x = {k: (item[k] if k in keep or k == "mask" else torch.zeros_like(item[k]))
                 for k in INPUTS}
            cache[keep] = risk_fn(x)
        return cache[keep]

    phi = {}
    for m in MODALITIES:
        others = [o for o in MODALITIES if o != m]
        phi[m] = sum(
            factorial(r) * factorial(n - r - 1) / factorial(n)
            * (value(frozenset(s) | {m}) - value(frozenset(s)))
            for r in range(n) for s in combinations(others, r))
    return phi


def grad_cam(model, item, target, device):
    """Heatmaps (T,128,128) for the SOFTMAX head (the SVM is not differentiable here)."""
    store = {}
    layer = model.cnn.net[4]  # last conv block
    hook = layer.register_forward_hook(lambda m, i, o: store.update(a=o))
    model.eval()
    try:
        with torch.backends.cudnn.flags(enabled=False), torch.enable_grad():
            inputs = [item[k][None].to(device) for k in INPUTS]
            inputs[0] = inputs[0].clone().requires_grad_(True)
            logits, _, _ = model(*inputs)
            grad = torch.autograd.grad(logits[0, target], store["a"])[0]
    finally:
        hook.remove()
    cam = torch.relu((grad.mean((2, 3), keepdim=True) * store["a"]).sum(1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=item["mel"].shape[1:], mode="bilinear",
                                          align_corners=False)[:, 0]
    return (cam / (cam.amax((1, 2), keepdim=True) + 1e-8)).detach().cpu()
