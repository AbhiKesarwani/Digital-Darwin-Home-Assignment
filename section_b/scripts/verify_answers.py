"""Phase 10: independent numerical verification of the derivations in answers.md. CPU, seconds.

  python scripts/verify_answers.py          # prints every check; exit 1 if any fails

Q1 counts LoRA parameters three ways: closed form, PEFT on a meta-device Qwen3 with the real dimensions, and the number
recorded by the real training run (artifacts/.../trainable_parameters.json when present). Q2 from PEFT's own scaling,
Q3 by Monte Carlo, Q4 by autograd on a PEFT LoRA layer and an actual merge_and_unload().
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
H, L, NQ, NKV, HD, FF, R, ALPHA = 2048, 28, 16, 8, 128, 6144, 16, 32
DIMS = {"q": (H, NQ * HD), "k": (H, NKV * HD), "v": (H, NKV * HD), "o": (NQ * HD, H),
        "gate": (H, FF), "up": (H, FF), "down": (FF, H)}


def q1() -> dict:
    per_proj = {n: R * (i + o) for n, (i, o) in DIMS.items()}  # A: r x in, B: out x r
    per_layer = sum(per_proj.values())
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.for_model("qwen3", vocab_size=151936, hidden_size=H, intermediate_size=FF, num_hidden_layers=L,
                               num_attention_heads=NQ, num_key_value_heads=NKV, head_dim=HD, tie_word_embeddings=True)
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(cfg)
    pm = get_peft_model(m, LoraConfig(r=R, lora_alpha=ALPHA, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                                                              "up_proj", "down_proj"], bias="none", task_type="CAUSAL_LM"))
    peft_total = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    peft_q = sum(p.numel() for n, p in pm.named_parameters() if p.requires_grad and ".layers.0.self_attn.q_proj." in n)
    run = next(iter((ROOT / "artifacts").glob("kaggle/training_run_*/run/trainable_parameters.json")), None)
    recorded = json.loads(run.read_text(encoding="utf-8"))["trainable_params"] if run else None
    return {"per_projection": per_proj, "per_layer": per_layer, "total": per_layer * L, "peft_total": peft_total,
            "peft_layer0_q": peft_q, "training_run_recorded": recorded,
            "ok": per_proj == {"q": 65536, "k": 49152, "v": 49152, "o": 65536, "gate": 131072, "up": 131072, "down": 131072}
            and per_layer == 622592 and per_layer * L == 17432576 == peft_total and peft_q == per_proj["q"]
            and recorded in (None, 17432576)}


def q2() -> dict:
    from peft import LoraConfig
    std = LoraConfig(r=R, lora_alpha=ALPHA)
    rs = LoraConfig(r=R, lora_alpha=ALPHA, use_rslora=True)
    peft_std = std.lora_alpha / std.r
    peft_rs = rs.lora_alpha / math.sqrt(rs.r)
    from peft.tuners.lora import LoraLayer  # confirm the layer applies the same formula
    lin = torch.nn.Linear(8, 8)
    from peft import get_peft_model
    s1 = get_peft_model(torch.nn.Sequential(lin), LoraConfig(r=R, lora_alpha=ALPHA, target_modules=["0"]))
    s2 = get_peft_model(torch.nn.Sequential(torch.nn.Linear(8, 8)), LoraConfig(r=R, lora_alpha=ALPHA, use_rslora=True, target_modules=["0"]))
    l1, l2 = s1.base_model.model[0], s2.base_model.model[0]
    assert isinstance(l1, LoraLayer)
    return {"alpha_over_r": ALPHA / R, "alpha_over_sqrt_r": ALPHA / math.sqrt(R), "peft_layer_scaling": l1.scaling["default"],
            "peft_rslora_layer_scaling": l2.scaling["default"],
            "ok": ALPHA / R == 2 == peft_std == l1.scaling["default"] and ALPHA / math.sqrt(R) == 8 == peft_rs == l2.scaling["default"]}


def q3(n: int = 200_000, d: int = 128) -> dict:
    g = torch.Generator().manual_seed(0)
    q, k = torch.randn(n, d, generator=g, dtype=torch.float64), torch.randn(n, d, generator=g, dtype=torch.float64)
    dot = (q * k).sum(-1)
    var, scaled = dot.var().item(), (dot / math.sqrt(d)).var().item()
    # softmax saturation: max weight over 64 keys with logits of std sqrt(d) vs 1
    w_un = torch.softmax(torch.randn(2000, 64, generator=g, dtype=torch.float64) * math.sqrt(d), -1).max(-1).values.mean().item()
    w_sc = torch.softmax(torch.randn(2000, 64, generator=g, dtype=torch.float64), -1).max(-1).values.mean().item()
    # gradient flowing through the softmax: Jacobian diag(p) - p p^T of one 64-key row; saturated rows (max p > 0.99) pass ~none
    def stats(scale, trials=400):
        rows = []
        for _ in range(trials):
            z = torch.randn(64, generator=g, dtype=torch.float64) * scale
            jn = torch.autograd.functional.jacobian(lambda x: torch.softmax(x, 0), z).norm().item()
            rows.append((torch.softmax(z, 0).max().item(), jn))
        sat = [jn for mx, jn in rows if mx > 0.99]
        return len(sat) / trials, (sum(sat) / len(sat) if sat else None), sum(jn for _, jn in rows) / trials
    f_un, j_sat, j_un = stats(math.sqrt(d))
    f_sc, _, j_sc = stats(1.0)
    return {"exact_variance": d, "exact_std": math.sqrt(d), "empirical_var_unscaled": var, "empirical_var_scaled": scaled,
            "mean_max_softmax_weight_unscaled_64keys": w_un, "mean_max_softmax_weight_scaled_64keys": w_sc,
            "saturated_row_fraction_unscaled": f_un, "saturated_row_fraction_scaled": f_sc, "mean_jacobian_norm_of_saturated_rows": j_sat,
            "mean_jacobian_norm_scaled_rows": j_sc,
            "ok": abs(var / d - 1) < 0.02 and abs(scaled - 1) < 0.02 and abs(math.sqrt(d) - 11.3137) < 1e-4 and w_un > 0.8 > w_sc and f_un > 0.2 and f_sc == 0 and j_sat is not None and j_sat < 0.02 < j_sc}


def q4() -> dict:
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    base = torch.nn.Sequential(torch.nn.Linear(32, 24, bias=False))
    w0 = base[0].weight.detach().clone()
    pm = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["0"]))
    layer = pm.base_model.model[0]
    A, B = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    b_zero = bool(B.detach().abs().sum() == 0)
    x = torch.randn(5, 32)
    y_base = torch.nn.functional.linear(x, w0)
    out0 = pm(x)
    same0 = torch.equal(out0, y_base)
    (out0 ** 2).sum().backward()
    gB0, gA0 = B.grad.abs().max().item(), A.grad.abs().max().item()
    with torch.no_grad():  # one SGD step on B only, then A gets a gradient too
        B -= 0.1 * B.grad
    pm.zero_grad()
    (pm(x) ** 2).sum().backward()
    gA1 = A.grad.abs().max().item()
    s = layer.scaling["default"]
    delta = s * (B @ A)
    out1 = pm(x).detach()
    merged = pm.merge_and_unload()
    merged_ok = (not hasattr(merged[0], "lora_A")) and torch.allclose(merged[0].weight, w0 + delta, atol=1e-6) \
        and torch.allclose(merged(x), out1, atol=1e-5)
    # fp16 merge rounding: a small delta added to fp16 weights is partly lost
    w16 = w0.half()
    d_small = (1e-4 * torch.randn_like(w0)).half()
    lost = ((w16 + d_small).float() - (w16.float() + d_small.float())).abs().max().item()
    return {"A_init_nonzero": bool(A.abs().sum() > 0), "B_init_zero": b_zero,
            "initial_output_equals_base": same0, "grad_B_initial_max": gB0, "grad_A_initial_max": gA0, "grad_A_after_B_update_max": gA1,
            "scaling": s, "merge_replaces_lora_layers_and_matches_W_plus_sBA": merged_ok, "fp16_merge_rounding_error_example": lost,
            "ok": b_zero and same0 and gB0 > 0 and gA0 == 0 and gA1 > 0 and merged_ok}


def main() -> int:
    res = {"Q1": q1(), "Q2": q2(), "Q3": q3(), "Q4": q4()}
    print(json.dumps(res, indent=1, default=str))
    return 0 if all(v["ok"] for v in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
