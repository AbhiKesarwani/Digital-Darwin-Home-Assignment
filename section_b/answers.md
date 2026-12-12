# Section B — Written answers

Setting for Q1–Q2 (Qwen3-1.7B dimensions): hidden size `d = 2048`, `L = 28` layers, 16 query heads, 8 key/value heads,
head dimension 128, MLP width `d_ff = 6144`, LoRA rank `r = 16`, `alpha = 32`, adapters on `q, k, v, o, gate, up, down`, no biases.
Every number below is re-derived by `python scripts/verify_answers.py` (closed form, PEFT on a meta-device model with these
dimensions, Monte-Carlo / autograd checks); the real training run also recorded 17,432,576 trainable parameters.

## Q1. Trainable LoRA parameters

A LoRA adapter on a linear layer `W ∈ R^{out×in}` adds `A ∈ R^{r×in}` and `B ∈ R^{out×r}`, so it has `r·(in + out)` parameters
(the frozen `W` has none counted). Grouped-query attention matters only for `k` and `v`: queries keep all 16 heads
(`16·128 = 2048` outputs), but keys and values use 8 heads (`8·128 = 1024` outputs), shared by pairs of query heads — their
projections are `2048 → 1024`, which also shrinks their `B` matrices. `o_proj` maps the 16 concatenated heads back, `2048 → 2048`.

| Projection | W shape (out × in) | A (r × in) | B (out × r) | r·(in+out) |
|---|---|---|---|---|
| q | 2048 × 2048 | 16 × 2048 | 2048 × 16 | 16·4096 = **65,536** |
| k | 1024 × 2048 | 16 × 2048 | 1024 × 16 | 16·3072 = **49,152** |
| v | 1024 × 2048 | 16 × 2048 | 1024 × 16 | 16·3072 = **49,152** |
| o | 2048 × 2048 | 16 × 2048 | 2048 × 16 | 16·4096 = **65,536** |
| gate | 6144 × 2048 | 16 × 2048 | 6144 × 16 | 16·8192 = **131,072** |
| up | 6144 × 2048 | 16 × 2048 | 6144 × 16 | 16·8192 = **131,072** |
| down | 2048 × 6144 | 16 × 6144 | 2048 × 16 | 16·8192 = **131,072** |

Per layer: `65,536·2 + 49,152·2 + 131,072·3 = 131,072 + 98,304 + 393,216 = ` **622,592**.
Whole model: `28 · 622,592 = ` **17,432,576** trainable parameters (196 adapted linear layers; about 1.0 % of the 1.74 B total).
If k and v were not grouped (16 heads, 2048 outputs) each would cost 65,536 and the layer would have 655,360 parameters.

## Q2. LoRA scaling

The adapted layer computes `h = W x + s · B A x`.
* **Standard LoRA:** `s = alpha / r = 32 / 16 =` **2**. The original LoRA paper's motivation for dividing by `r` is that it reduces the
  need to retune hyper-parameters (such as the learning rate) when the rank is changed.
* **rsLoRA (rank-stabilized):** `s = alpha / √r = 32 / 4 =` **8**. The rsLoRA paper argues that at higher ranks `1/r` scales the update
  down too much, so learning is suppressed, and that `1/√r` keeps its scale stable across ranks. Here it is 4× larger than the standard factor.

This project uses the standard factor (`use_rslora=False`), i.e. `s = 2`.

## Q3. Why scale attention logits by 1/√d_k

For one query `q` and key `k` with `d_k = 128` components, assume all components independent, zero-mean, unit-variance.
Then `q·k = Σ_i q_i k_i`, and for each term `E[q_i k_i] = 0` and `Var(q_i k_i) = E[q_i²]E[k_i²] = 1`. Terms are independent, so
variances add:

`Var(q·k) = d_k = 128`, standard deviation `√128 ≈ 11.31`.

Dividing by `√d_k` gives `Var(q·k/√d_k) = d_k / d_k = 1`, independent of the head size.

Why it matters: softmax is applied to the logits. With standard deviation ≈ 11 the largest logit usually exceeds the rest by many
units, so the softmax is nearly one-hot (saturated). The Jacobian of softmax, `diag(p) − p pᵀ`, is ≈ 0 for one-hot `p`, so almost no
gradient reaches the queries and keys and learning stalls; the output also becomes an almost hard selection of one value vector.
With unit-variance logits the weights stay soft and gradients are non-negligible. Numerical check (200k random q·k samples for the variance; 64-key softmax rows for the rest): unscaled variance 127.5 vs scaled 0.996;
the top softmax weight averages 0.85 unscaled vs 0.11 scaled, and 30 % of the unscaled rows are saturated (max weight > 0.99, Jacobian norm ≈ 0.003) against none of the scaled rows (≈ 0.19).

## Q4. LoRA initialisation and merging

**Why `B = 0`.** The adapted weight is `W' = W + s·B A`. With `B = 0` the update `ΔW = s·B A = 0`, so at step 0 the fine-tuned model is
*exactly* the pre-trained model (checked: outputs are bit-identical). Training starts from a known-good point rather than a randomly
perturbed one, and no early noise is added to the base model's behaviour.

**Why `A ≠ 0`.** Let `h = Wx + s·B A x` and `g = ∂L/∂h`. Then
`∂L/∂B = s · g (A x)ᵀ` and `∂L/∂A = s · Bᵀ g xᵀ`.
At initialisation `A` is random (PEFT uses Kaiming-uniform), so `∂L/∂B` is generally non-zero (it vanishes only in degenerate cases such as
`g = 0` or `A x = 0`) and `B` moves on the first step; `∂L/∂A = 0` because `B = 0`
(measured: max |grad B| = 10.3, max |grad A| = 0.0). After the first update `B ≠ 0`, and `A` receives gradients too (measured 192.7).
If both were zero, both gradients would vanish and training would never start (a saddle point); if `A` were zero and `B` random, the roles
swap but the symmetry argument is the same. Only one factor needs to be zero to keep `ΔW = 0`, and the random one breaks symmetry.

**`merge_and_unload()`.** It folds each adapter into its base layer, `W_merged = W + (alpha/r)·B A` (here `W + 2·B A`), replaces every
LoRA wrapper by the plain `nn.Linear` carrying `W_merged`, and returns the underlying base model with no PEFT modules left
(verified: weights equal `W + s·B A` and outputs match the adapter model). Consequences:
* **Inference cost:** no extra matmuls — the merged model is as fast as the base model and loadable without PEFT.
* **Precision:** `ΔW` is small relative to `W`; adding it in float16 rounds away low-order bits (the merge is lossy in fp16, and worse
  for a 4-/8-bit-quantised base, where the merge needs dequantisation or is unsupported/lossy). To minimise rounding error, merge in
  float32 and cast afterwards. bfloat16 has a greater dynamic range than float16 but lower significand precision, so it does not help here.
  Re-evaluate the merged model rather than assuming it equals the adapter model.
* **Adapter management:** after `merge_and_unload()` the adapter cannot be removed or swapped (use `merge_adapter()`/`unmerge_adapter()`
  to keep that option), a merged checkpoint is full-model size (~3.4 GB in fp16) instead of ~70 MB, and a single base can no longer serve
  several task adapters. That is why this project ships the small adapter on top of the pinned base revision.
