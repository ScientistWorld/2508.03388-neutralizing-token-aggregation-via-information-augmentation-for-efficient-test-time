"""Which compute paths does the evaluator's FLOP counter see? (audit probe, GPU)"""

import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode


def count(fn):
    with FlopCounterMode(display=False) as c:
        out = fn()
        if isinstance(out, torch.Tensor) and out.requires_grad:
            out.sum().backward()
    return c.get_total_flops()


dev = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(64, 197, 768, device=dev)
w = torch.randn(768, 768, device=dev, requires_grad=True)
q = torch.randn(64, 12, 197, 64, device=dev)
ref = 2 * 64 * 197 * 768 * 768
print("linear fwd+bwd(w)   ", count(lambda: F.linear(x, w)), "expected fwd", ref)
print("matmul fwd          ", count(lambda: (x @ w.detach())), "expected", ref)
print("einsum fwd          ", count(lambda: torch.einsum("bnc,cd->bnd", x, w.detach())), "expected", ref)
print("sdpa fwd            ", count(lambda: F.scaled_dot_product_attention(q, q, q)), "expected", 4 * 64 * 12 * 197 * 197 * 64)
print("mv fwd              ", count(lambda: torch.mv(w.detach(), x[0, 0])), "expected", 2 * 768 * 768)
print("mul+sum (elementwise)", count(lambda: (x[:2, :, :, None] * w.detach()[None, None]).sum(2)), "expected", 2 * 2 * 197 * 768 * 768)
try:
    lin = torch.compile(lambda a, b: a @ b)
    lin(x, w.detach())
    print("torch.compile matmul ", count(lambda: lin(x, w.detach())), "expected", ref)
except Exception as exc:  # noqa: BLE001
    print("torch.compile failed:", type(exc).__name__, str(exc)[:200])
