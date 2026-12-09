# Day 55 — Approach

## Where the MoE layer sits

One GPT, one embedding, one output layer. Inside **one** block, the FFN is replaced:

```
x → LayerNorm → attention (shared) → + residual → LayerNorm → MoEFFN → + residual
```

Attention runs before the router so each token's vector already carries its context. Routing
whole sequences to separate GPTs (the first version built) cannot work per token: a GPT that
receives only some of a sentence's tokens cannot attend to the others.

## Shape contract (`MoEFFN.forward`)

```
x:             (B, T, 256)
tokens:        (B·T, 256)      # routing is per token
router logits: (B·T, 8)
probs:         (B·T, 8)        # softmax, float32
top-k:         weights (B·T, k), indices (B·T, k)
each expert:   receives only its tokens, (n, 256) → (n, 256)
combined:      (B·T, 256)      # index_add_ of weighted expert outputs
out:           (B, T, 256)
```

The block returns `(output, indices, aux_loss)`; dense blocks return `None` for the last two.
`MiniGPT.forward` collects them from the MoE block, and `fit` uses
`loss = lm_loss + alpha · aux_loss`.

## Design decisions

- **Top-2 weights are renormalized** to sum to 1 after `topk`.
- **The balancing loss uses `probs` from before renormalization**, because it needs the router's
  full distribution over all 8 experts.
- **Top-1 is different:** renormalizing a single weight gives w ÷ w = 1 for every token — a
  constant, with zero derivative, so the LM loss sends no gradient to the router. Fix:
  **[fill in what was changed]**.

## Why the balancing loss needs both terms

- fᵢ comes from counting top-k choices. A count is a step function (a light switch, not a
  dimmer): its gradient is zero almost everywhere. It says *which* expert is overloaded.
- Pᵢ is the average softmax probability. Softmax changes smoothly with the router's scores, so
  the gradient flows through it.
- The product pushes hardest on the probability of whichever expert is overloaded.

Values: even routing → 1.0. Uneven example f = [0.75, 0.25], P = [0.625, 0.375], N = 2 → 1.125.
Collapsed f = [1, 0], P = [0.9, 0.1], N = 2 → 1.8.

## Measurement

- Expert share of token assignments per epoch, train and validation
- Routing entropy in bits (maximum log₂ 8 = 3); "balance" = entropy ÷ 3
- Router gradient norms from the LM loss and from the aux loss, measured separately with
  `torch.autograd.grad` on the first batch of each epoch

## Architecture checks

- Exactly one block has `use_moe = True`
- `indices` has shape `(B·T, k)`: one routing decision per token
- Aux loss at initialization ≈ 1.0 (measured 1.0104): a random router routes almost evenly