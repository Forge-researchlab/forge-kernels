"""ForgeRoPEv3 supports even, non-power-of-two head_dim values.

The Triton kernel pads its half-head block to the next power of two and masks
loads/stores, so widths such as 80 and 96 work.
"""

import pytest
import torch

from kernels.rope.forge_rope_v3 import apply_rope


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _reference(q, k, cos, sin):
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (
        q * cos + _rotate_half(q) * sin,
        k * cos + _rotate_half(k) * sin,
    )


def _inputs(head_dim, dtype):
    torch.manual_seed(0)
    q = torch.randn(2, 4, 16, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(2, 2, 16, head_dim, device="cuda", dtype=dtype)
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, head_dim, 2, device="cuda").float() / head_dim)
    )
    freqs = torch.arange(16, device="cuda").float()[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return q, k, emb.cos()[None], emb.sin()[None]


@pytest.mark.parametrize("head_dim", [80, 96])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_rope_non_power_of_two_head_dim(head_dim, dtype):
    q, k, cos, sin = _inputs(head_dim, dtype)
    q_out, k_out = apply_rope(q, k, cos, sin)
    q_ref, k_ref = _reference(q.float(), k.float(), cos.float(), sin.float())
    if dtype == torch.float32:
        atol = rtol = 1e-5
    else:
        atol = rtol = 5e-2
    torch.testing.assert_close(q_out.float(), q_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(k_out.float(), k_ref, atol=atol, rtol=rtol)

    q_in = q.detach().clone().requires_grad_(True)
    k_in = k.detach().clone().requires_grad_(True)
    q_out, k_out = apply_rope(q_in, k_in, cos, sin)
    ((q_out * 0.5).sum() + (k_out * 0.25).sum()).backward()

    q_ref = q.detach().float().requires_grad_(True)
    k_ref = k.detach().float().requires_grad_(True)
    q_r, k_r = _reference(q_ref, k_ref, cos.float(), sin.float())
    ((q_r * 0.5).sum() + (k_r * 0.25).sum()).backward()
    torch.testing.assert_close(q_in.grad.float(), q_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(k_in.grad.float(), k_ref.grad, atol=atol, rtol=rtol)
