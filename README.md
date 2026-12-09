# Day 55 — Mixture of Experts

One transformer block's FFN replaced by 8 expert FFNs and a per-token router, with a
Switch-style load-balancing loss. Trained on Alice in Wonderland to watch routing collapse —
and to watch the balancing loss prevent it.

## The idea

| | Dense FFN | MoE, 8 experts, top-2 |
|---|---|---|
| Parameters (hidden 256) | 525,568 | ~4.2M (8×) |
| Used per token | 525,568 | ~1.05M (2×) |

```
loss_balance = N · Σᵢ fᵢ · Pᵢ      (1.0 when even, → N when collapsed)
```

## Results — single seed, 10 epochs

| | Top-1, alpha 0 | Top-1, alpha 0.01 | Top-1, alpha 1.0 | Top-2, alpha 0 |
|---|---|---|---|---|
| Busiest expert | **99.7%** | 71.1% | 12.9% | 18.1% |
| Experts above 5% | **1** | 2 | 8 | 8 |
| Routing entropy (max 3 bits) | 0.03 | 1.26 | 3.00 | 2.91 |
| Best val loss | 4.232 | 4.228 | 4.299 | 4.248 |

- **Top-1 without balancing collapses completely** — one expert takes every token by epoch 2.
- **Top-2 did not collapse even without balancing** in this setup: a losing expert still
  receives gradient from every token's second choice.
- **alpha 0.01 was not enough for top-1 here;** alpha 1.0 kept routing even.
- Validation loss barely differs: on 41k tokens the model is data-limited, not capacity-limited.

## Key insight

Routing is learned by the same gradient descent it is meant to organize, so it reinforces its
own early accidents. And a design detail can silently cut it off: renormalizing a single top-1
weight makes it exactly 1, and the router stops learning from the language-modelling loss
altogether.