"""Numerical intervention ablation on synthetic residuals, no task labels."""

import sys

import torch

from revis import Gate, MADRSteeringHook_visual_only

torch.manual_seed(42)
torch.set_num_threads(2)
vectors = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
v = vectors[13]["visual"].float()
print("vector entries", len(vectors), "width", v.numel())
u = v / v.norm()
noise = torch.randn(1001, len(v))
noise -= (noise @ u)[:, None] * u
cos = torch.linspace(-0.999, 0.999, 1001)[:, None]
h = (cos * u + (1 - cos**2).sqrt() * torch.nn.functional.normalize(noise))[None]
ref = MADRSteeringHook_visual_only({"visual": v}, 12, 2.5, 0.2, 1.0)
for mode in ("always", "fixed", "adaptive"):
    g = Gate(v, 12, 0.2, mode)
    y = g.hook_fn(None, None, h)
    if mode == "fixed":
        torch.testing.assert_close(y, ref.hook_fn(None, None, h))
    print(
        mode,
        g.counts[0],
        "mean relative change",
        round(float((y - h).norm(dim=-1).mean() / v.norm()), 6),
    )
