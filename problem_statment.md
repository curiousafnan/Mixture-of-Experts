# Day 55 — Mixture of Experts: Problem Statement

## The problem

A bigger feed-forward layer holds more knowledge, but every token pays for every parameter
in it (≈ 2 operations per parameter per token, Day 54). Can a model have many more
parameters without each token paying for all of them?

## Why the obvious approach fails

Making the FFN 8× wider makes every token's compute 8× larger. Parameters and compute are
tied together in a dense layer.

## The shape of the fix

Replace the FFN in one transformer block with **8 expert FFNs and a router**. Attention stays
shared and runs first, so each token already carries its context. For each token, the router
scores the 8 experts and sends the token to the top k (2, or 1). The chosen experts' outputs
are mixed by the router's weights and added back through the residual.

| | Dense FFN | MoE layer (8 experts, top-2) |
|---|---|---|
| Parameters (hidden 256) | 525,568 | ~4.2M (8×) |
| Used per token | 525,568 | ~1.05M (2×) |

**The risk:** the router is trained by gradient descent. An expert that gets slightly more
tokens trains more, gets chosen more, and the others — which receive zero gradient when not
chosen — never catch up. Routing **collapses** onto one or two experts.

**The guard:** a load-balancing loss (Switch Transformer form), added with weight alpha:

```
loss_balance = N · Σᵢ fᵢ · Pᵢ
fᵢ = fraction of token assignments to expert i    (counts: no gradient)
Pᵢ = mean router probability for expert i         (smooth: carries the gradient)
```

It equals 1.0 for perfectly even routing and approaches N for full collapse.

## How we will know it worked

Train with alpha = 0, 0.01 and 1.0, same seed and data. Plot each expert's share of tokens
per epoch. Without balancing, routing should collapse; with strong balancing, it should stay
near 12.5% per expert.

## Setup and compute (Rule 17)

- MiniGPT: 6 blocks, hidden 256, 8 heads; **one** MoE block at index **[fill in]**
- Experts: 8 × (256 → 1024 → 256); router: Linear(256, 8)
- Data: Alice in Wonderland, own BPE (vocab 1,000), 41,152 training / 10,923 validation tokens,
  32-token windows with stride 32, split before tokenizing
- Training: Adam, lr 0.001, batch 32, 10 epochs, seed 42, CPU
- Parameters: **[fill in measured count]**