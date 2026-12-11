"""scratch.sdpa: hand-computed values, masks, rectangular attention, dtypes, gradients, and a comparison with PyTorch's
reference SDPA (allowed in tests only; its boolean attn_mask has the OPPOSITE meaning: True = may attend)."""
import inspect
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scratch import sdpa  # noqa: E402


def ref(q, k, v, causal=False, kpm=None):
    """Reference via torch SDPA; a boolean mask must be 'True = keep'. Rows with no visible key give NaN there -> zeros here."""
    keep = torch.ones(q.size(0), 1, q.size(2), k.size(2), dtype=torch.bool)
    if causal:
        keep = keep & torch.tril(torch.ones(q.size(2), k.size(2), dtype=torch.bool))
    if kpm is not None:
        keep = keep & ~kpm[:, None, None, :]
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
    return torch.nan_to_num(out, nan=0.0), keep


def rnd(*shape, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=dtype)


def test_signature_and_physical_line_limit():
    sig = inspect.signature(sdpa)
    assert list(sig.parameters) == ["q", "k", "v", "causal", "key_padding_mask"]
    assert sig.parameters["causal"].default is False and sig.parameters["key_padding_mask"].default is None
    src = (ROOT / "scratch.py").read_text(encoding="utf-8")
    assert len(src.splitlines()) <= 50
    assert "scaled_dot_product_attention" not in src and "MultiheadAttention" not in src


def test_hand_computed_unmasked():
    q = torch.tensor([[[[1.0, 0.0]]]])
    k = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    v = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    a = math.exp(1 / math.sqrt(2))
    w0 = a / (a + 1)
    exp = torch.tensor([[[[w0 * 1 + (1 - w0) * 3, w0 * 2 + (1 - w0) * 4]]]])
    assert torch.allclose(sdpa(q, k, v), exp, atol=1e-6)
    assert w0 == pytest.approx(0.669761, abs=1e-5)


def test_hand_computed_causal_and_padding():
    q = k = torch.tensor([[[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]]])
    v = torch.tensor([[[[1.0, 0.0], [0.0, 1.0], [5.0, 5.0]]]])
    out = sdpa(q, k, v, causal=True)
    assert torch.allclose(out[0, 0, 0], v[0, 0, 0])  # first query sees only key 0
    a = math.exp(1 / math.sqrt(2))
    assert torch.allclose(out[0, 0, 1], (v[0, 0, 1] * a + v[0, 0, 0] * 1) / (a + 1), atol=1e-6)  # q1.k0 = 0 -> e^0; q1.k1 = 1/sqrt2
    pad = torch.tensor([[False, True, False]])  # ignore key 1
    o2 = sdpa(q, k, v, key_padding_mask=pad)
    assert torch.allclose(o2[0, 0, 0], (v[0, 0, 0] * a + v[0, 0, 2] * math.exp(1 / math.sqrt(2))) / (a + math.exp(1 / math.sqrt(2))), atol=1e-6)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("use_pad", [False, True])
def test_matches_torch_reference_multi_batch_heads(causal, use_pad):
    q, k, v = rnd(3, 4, 7, 16, seed=1), rnd(3, 4, 7, 16, seed=2), rnd(3, 4, 7, 16, seed=3)
    kpm = torch.zeros(3, 7, dtype=torch.bool)
    kpm[0, 5:] = True
    kpm[1, 2] = True  # (batch 2 has no padding)
    kpm = kpm if use_pad else None
    out = sdpa(q, k, v, causal=causal, key_padding_mask=kpm)
    r, keep = ref(q, k, v, causal, kpm)
    assert out.shape == (3, 4, 7, 16)
    live = keep.any(-1, keepdim=True).expand_as(out)
    assert torch.allclose(out[live], r[live], atol=1e-5, rtol=1e-5)


def test_rectangular_non_causal_matches_reference():
    q, k, v = rnd(2, 3, 5, 8, seed=4), rnd(2, 3, 11, 8, seed=5), rnd(2, 3, 11, 8, seed=6)
    kpm = torch.zeros(2, 11, dtype=torch.bool)
    kpm[1, 7:] = True
    out = sdpa(q, k, v, key_padding_mask=kpm)
    assert out.shape == (2, 3, 5, 8)
    assert torch.allclose(out, ref(q, k, v, False, kpm)[0], atol=1e-5)
    assert torch.allclose(sdpa(q, k, v), F.scaled_dot_product_attention(q, k, v), atol=1e-5)


def test_fully_masked_rows_are_finite_zero_and_have_finite_grads():
    q, k, v = (rnd(2, 2, 4, 8, seed=s).requires_grad_() for s in (7, 8, 9))
    kpm = torch.zeros(2, 4, dtype=torch.bool)
    kpm[0, :] = True  # batch 0: every key ignored -> every row fully masked
    kpm[1, 0] = True  # batch 1 + causal: query 0 sees only key 0, which is ignored -> row 0 fully masked
    out = sdpa(q, k, v, causal=True, key_padding_mask=kpm)
    assert torch.isfinite(out).all()
    assert (out[0] == 0).all() and (out[1, :, 0] == 0).all() and (out[1, :, 1:] != 0).any()
    out.sum().backward()
    for t in (q, k, v):
        assert torch.isfinite(t.grad).all()
    assert (q.grad[0] == 0).all() and (v.grad[0] == 0).all()  # nothing flows through a fully masked batch element


def test_masked_keys_have_no_influence():
    q, k, v = rnd(1, 2, 3, 8, seed=10), rnd(1, 2, 6, 8, seed=11), rnd(1, 2, 6, 8, seed=12)
    kpm = torch.tensor([[False, False, False, True, True, False]])
    a = sdpa(q, k, v, key_padding_mask=kpm)
    k2, v2 = k.clone(), v.clone()
    k2[..., 3:5, :] = 1e4
    v2[..., 3:5, :] = -1e4
    assert torch.allclose(a, sdpa(q, k2, v2, key_padding_mask=kpm))


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.float64, 1e-10)])
def test_dtype_preserved_and_accurate(dtype, tol):
    q, k, v = (rnd(2, 2, 6, 8, dtype=dtype, seed=s) for s in (20, 21, 22))
    out = sdpa(q, k, v, causal=True)
    assert out.dtype == dtype and out.device == q.device
    assert torch.allclose(out, ref(q, k, v, True)[0], atol=tol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_preserved_and_close_to_fp32(dtype):
    q, k, v = (rnd(2, 2, 6, 8, seed=s) for s in (30, 31, 32))
    try:
        out = sdpa(q.to(dtype), k.to(dtype), v.to(dtype), causal=True)
    except RuntimeError as e:  # pragma: no cover - backend without half support
        pytest.skip(f"{dtype} not supported on this backend: {e}")
    assert out.dtype == dtype
    assert torch.allclose(out.float(), sdpa(q, k, v, causal=True), atol=3e-2)


def test_large_logits_are_stable():
    q, k, v = rnd(1, 1, 4, 8, seed=40) * 300, rnd(1, 1, 4, 8, seed=41) * 300, rnd(1, 1, 4, 8, seed=42)
    out = sdpa(q, k, v, causal=True)
    assert torch.isfinite(out).all() and torch.allclose(out, ref(q, k, v, True)[0], atol=1e-4)


def test_gradients_match_autograd_reference_and_gradcheck():
    q, k, v = (rnd(2, 2, 5, 4, dtype=torch.float64, seed=s).requires_grad_() for s in (50, 51, 52))
    kpm = torch.tensor([[False] * 5, [False, False, False, True, True]])
    assert torch.autograd.gradcheck(lambda a, b, c: sdpa(a, b, c, True, kpm), (q, k, v), eps=1e-6, atol=1e-5)
    g = rnd(2, 2, 5, 4, dtype=torch.float64, seed=53)
    sdpa(q, k, v, True, kpm).backward(g)
    mine = [t.grad.clone() for t in (q, k, v)]
    for t in (q, k, v):
        t.grad = None
    ref(q, k, v, True, kpm)[0].backward(g)
    for a, b in zip(mine, (q.grad, k.grad, v.grad)):
        assert torch.allclose(a, b, atol=1e-9)


def test_key_padding_mask_accepts_bool_only_semantics_true_means_ignore():
    q, k, v = rnd(1, 1, 2, 4, seed=60), rnd(1, 1, 3, 4, seed=61), rnd(1, 1, 3, 4, seed=62)
    only_first = sdpa(q, k, v, key_padding_mask=torch.tensor([[False, True, True]]))
    assert torch.allclose(only_first, v[:, :, :1, :].expand(1, 1, 2, 4), atol=1e-6)
