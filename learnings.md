# Day 55 — Learnings

## Key concepts

**Parameters without compute.** Each expert is a full copy of the FFN. 8 experts = 8× the
parameters; top-2 = each token uses 2 of them, so 2× the compute of the dense FFN. Memory is
not saved: all 8 experts must be loaded, because different tokens choose different ones.

**Routing is per token.** Every token picks its own experts, after shared attention has mixed
in context.

**Why collapse happens.** An expert that isn't chosen gets zero gradient from that token. A
slight early lead → more tokens → more training → chosen even more. Top-1 is most exposed: a
losing expert can receive nothing. Top-2 gives every token's gradient to a second expert.

**Why balancing needs fᵢ and Pᵢ.** fᵢ (counts) identifies the overloaded expert but has no
gradient; Pᵢ (softmax probabilities) is smooth and carries it.

**Experts are not topics.** Don't label them as "the X expert"; the splits are not
human-readable.

## Results — single seed each

### Top-2

| | alpha 0 | alpha 0.01 | alpha 1.0 |
|---|---|---|---|
| Routing entropy, epoch 10 | 2.91 bits | 2.96 | 3.00 |
| Quietest / busiest expert, epoch 10 | 6.7% / 18.1% | 6.9% / 16.8% | 12.3% / 12.7% |
| Best val loss (epoch) | 4.248 (4) | 4.226 (4) | 4.252 (3) |

No collapse even without balancing: alpha 0 started lopsided (two experts under 3.2% in
epoch 1) and drifted **toward** balance.

### Top-1 (after fixing the gradient path)

| | alpha 0 | alpha 0.01 | alpha 1.0 |
|---|---|---|---|
| Busiest expert, epoch 10 | **99.7%** | 71.1% | 12.9% |
| Experts above 5% | **1** | 2 | 8 |
| Routing entropy, epoch 10 | 0.03 bits | 1.26 | 3.00 |
| Aux loss, epoch 10 | 7.73 | 4.14 | 1.01 |
| Best val loss (epoch) | 4.232 (5) | 4.228 (5) | 4.299 (5) |

- **Collapse is fast:** alpha 0 sent 100% of tokens to one expert by epoch 2; validation
  routing had already collapsed after epoch 1.
- **alpha 0.01 is not enough for top-1 here:** it slowed the collapse but ended with two
  experts holding 92%.
- **The aux loss reads the collapse directly:** fully collapsed, f = 1 for one expert, so
  loss = 8 · P. A value of 7.73 means the router gave that expert ~97% probability on average.
- **Collapse barely changed validation loss.** A collapsed layer is effectively one FFN, and on
  41k tokens the model is short of data, not capacity (Day 54). The 0.07 gap for alpha 1.0 is
  one seed and not a reliable difference.

### Router gradients (top-2, alpha 0.01)

At step 0 the LM gradient on the router is small (0.040) and the weighted aux gradient (0.010)
is ~26% of it. Later epochs: LM ~0.3, weighted aux ~0.002 — under 1%. The balancing term
matters most at the start, when routing is most fragile.

## Bugs and how they were found

1. **Wrong architecture first:** each expert was a whole MiniGPT, and the router chose once per
   sequence from token 0's embedding. Found by counting routing decisions: 2 per batch of
   2 × 4 tokens instead of 8.
2. **`loss.backward()` and `optimizer.step()` at epoch level:** one update per epoch; loss never
   moved from ~ln V. Train utilization came in multiples of 1/12 — 6 sequences × top-2 —
   which pointed to the last batch only.
3. **Diagnostic loops over the whole `train_loader` inside the training loop**, overwriting `x`
   and `y`.
4. **`evaluate()` inside the batch loop:** validation ran every batch, and `self.eval()` stayed
   on for the rest of the epoch.
5. **Trailing commas** (`self.use_moe = use_moe,`) turned flags into tuples.
6. **All six blocks were MoE:** every block received `use_moe=True`. Caught by the assertion
   that exactly one block is MoE.
7. **`NLLLoss` on raw logits:** fine for the old class that returned log-probabilities, wrong
   for `MiniGPT`'s logits. Silent.
8. **`total_tokens` incremented twice per batch:** every train loss halved. Silent.
9. **Top-1 renormalization:** w ÷ w = 1, so the router's LM gradient was ~2 × 10⁻⁸. Routing still
   looked reasonable — with alpha 0 the router was frozen and routing only shifted because its
   inputs changed. Found because the router's LM gradient was logged separately.
10. **A `top_k=8` training config:** every token used every expert, so no routing at all.

## Predictions

Predictions were asked for before the runs (experts above 5% for each alpha, and the step-0 loss).
**[fill in honestly: what was predicted, or that predictions were not written beforehand]**

## Tool-assisted

- Reviewing and debugging the MoE implementation
- Identifying architecture and training-loop errors
- Explaining routing collapse and balancing loss
- Identifying the top-1 gradient problem
- Checking tensor shapes and gradient flow with synthetic inputs

## Open items

- Plot: expert share per epoch, six runs (top-2 and top-1 × three alphas)
- Tests: one MoE block; `indices` shape `(B·T, k)`; aux loss ≈ 1.0 at init; router LM gradient
  non-zero for top-1 (the engineered test that catches bug 9)
- Delete the old `MOE` class
- Three seeds for the top-1 alpha 0 vs 1.0 comparison before claiming anything about loss