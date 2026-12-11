"""Masked scaled dot-product attention in plain PyTorch (no torch attention helper is used)."""
import math

import torch


def sdpa(q, k, v, causal=False, key_padding_mask=None):
    """q: (B,H,Sq,D); k, v: (B,H,Sk,D); key_padding_mask: (B,Sk) bool, True = ignore that key.
    causal=True: query i sees keys 0..i only (the assignment assumes Sq == Sk). Returns (B,H,Sq,D) in q.dtype.
    Rows with no visible key return zeros (finite), not NaN."""
    acc = torch.promote_types(q.dtype, torch.float32)  # softmax/accumulate in >= fp32, cast back at the end
    s = torch.matmul(q.to(acc), k.to(acc).transpose(-2, -1)) / math.sqrt(q.size(-1))  # (B,H,Sq,Sk)
    masked = torch.zeros(1, 1, *s.shape[-2:], dtype=torch.bool, device=s.device)
    if causal:  # True above the diagonal: key j > query i is hidden
        masked = masked | torch.triu(torch.ones(s.shape[-2:], dtype=torch.bool, device=s.device), diagonal=1)
    if key_padding_mask is not None:  # (B,Sk) -> (B,1,1,Sk), broadcast over heads and queries
        masked = masked | key_padding_mask.to(torch.bool)[:, None, None, :]
    s = s.masked_fill(masked, float("-inf"))
    m = s.amax(-1, keepdim=True).detach()  # row max for a stable softmax; 0 where a whole row is masked (-inf)
    e = torch.exp(s - torch.where(torch.isinf(m), torch.zeros_like(m), m))  # exp(-inf) = 0 exactly
    d = e.sum(-1, keepdim=True)
    w = e / torch.where(d == 0, torch.ones_like(d), d)  # all-masked row: 0 / 1 = 0 (finite value and gradient)
    return torch.matmul(w, v.to(acc)).to(q.dtype)
