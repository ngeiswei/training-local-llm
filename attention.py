# attention.py — build self-attention up from nothing, with numbers printed.
#
# No training here. The goal is to see the mechanism.
#   step 1-2: a fixed average  (context with zero parameters)
#   step 3:   data-dependent weights
#   step 4:   softmax normalisation
#   step 5:   causal mask
#   step 6:   Q, K, V projections  (the learnable version)
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1337)
torch.set_printoptions(precision=2, sci_mode=False, linewidth=160)


def header(s):
    print("\n" + "=" * 74)
    print(s)
    print("=" * 74)


B, T, C = 1, 8, 4          # one sequence, 8 tokens, 4-dim vectors

header("0. THE SETUP")
x = torch.randn(B, T, C)
print(f"x: {tuple(x.shape)}  =  (batch, time, channels)")
print("8 tokens, each a 4-dimensional vector:")
print(x[0])
print("\nThe question: can we make position 2 depend on positions 0 and 1?")


header("1. A FIXED AVERAGE — context with zero parameters")
# tril[i,j] = 1 if j <= i. Row i says: which past positions may i see?
torch.set_printoptions(precision=4, sci_mode=False)
tril = torch.tril(torch.ones(T, T))
print("tril (1 = may look, 0 = forbidden):")
print(tril)

# normalise each row so it sums to 1 -> a weighted average
weights = tril / tril.sum(dim=1, keepdim=True)
print("\nrow-normalised weights (each row sums to 1):")
print(weights)

xbow = weights @ x          # (T,T) @ (B,T,C) -> (B,T,C)
print(xbow)
print("\nafter averaging, position 3's vector is the mean of positions 0..3:")
print("  xbow[0,3]     =", xbow[0, 3])
print("  x[0,:4].mean() =", x[0, :4].mean(dim=0))
print("  equal?         ", torch.allclose(xbow[0, 3], x[0, :4].mean(dim=0)))

header("2. THAT AVERAGE IS JUST A MATMUL")
print("`weights @ x` is doing, for each position i:")
print("    new_vector[i] = sum over j<=i of  weights[i,j] * x[j]")
print("\nEvery position now carries information from its history.")
print("But the weights are FIXED (uniform). Can the model choose them?")


header("3. DATA-DEPENDENT WEIGHTS — let the tokens decide")
# Affinity: how relevant is token j to token i? Measured with a dot product.
affinity = x @ x.transpose(-2, -1)      # (B,T,C) @ (B,C,T) -> (B,T,T)
print("x:")
print(x)
print("x.transpose(-2, -1):")
print(x.transpose(-2, -1))
print("affinity[i,j] = dot(x[i], x[j])   ->  (B,T,T):")
print(affinity[0])
print("\nRow i is 'how much every token relates to token i'.")
print("Note: rows are now DIFFERENT per token, and the matrix is symmetric.")
print("But the values are arbitrary magnitudes, not shares of 1.")


header("4. SOFTMAX — turn affinities into shares")
# Softmax over the last axis: each row becomes a probability distribution.
attn = F.softmax(affinity, dim=-1)
torch.set_printoptions(precision=6, sci_mode=False)
print("softmax(affinity):")
print(attn[0])
print("\nrow sums:", attn[0].sum(dim=-1))
print("Now each row is a distribution: 'allocate 100% of my attention'.")
print("Problem: position 0 is attending to position 7 — the future!")


header("5. CAUSAL MASK — no peeking at the future")
# -inf before softmax -> exp(-inf) = 0 -> zero weight after normalisation.
torch.set_printoptions(precision=4, sci_mode=False)
masked = affinity.masked_fill(tril == 0, float("-inf"))
print("affinity with the upper triangle set to -inf:")
print(masked[0])

attn = F.softmax(masked, dim=-1)
print("\nafter softmax (future positions are exactly 0):")
print(attn[0])
print("\nrow sums:", attn[0].sum(dim=-1))

xattn = attn @ x
print("\noutput — position 3 is now a WEIGHTED mix of 0..3,")
print("with weights chosen by the data, not fixed:")
print("xattn:")
print(xattn[0])
print(xattn[0, 3])


header("6. Q, K, V — make it learnable")
# So far q, k, v were all the same x. In a real model they are three
# separate linear projections, so the model learns three different
# "questions" to ask of the same token.
head_size = 4
key = nn.Linear(C, head_size, bias=False)
query = nn.Linear(C, head_size, bias=False)
value = nn.Linear(C, head_size, bias=False)
print("key:")
print(key.weight)
print("query:")
print(query.weight)
print("value:")
print(value.weight)

k = key(x)                              # (B,T,head_size)
q = query(x)
v = value(x)
print("shapes:", tuple(q.shape), tuple(k.shape), tuple(v.shape))
print("k:")
print(k)
print("q:")
print(q)
print("v:")
print(v)

# Scale by 1/sqrt(head_size): keeps the variance of the dot product ~1,
# otherwise softmax saturates and gradients vanish.
wei = q @ k.transpose(-2, -1) * head_size ** -0.5
print("\nq@k^T * 1/sqrt(head_size):")
print(wei[0])
print("wei:")
print(wei)

wei = wei.masked_fill(tril == 0, float("-inf"))
wei = F.softmax(wei, dim=-1)
out = wei @ v                           # (B,T,T) @ (B,T,head) -> (B,T,head)
print("\nattention weights:")
print(wei[0])
print("\noutput:", tuple(out.shape))

params = sum(p.numel() for module in (query, key, value) for p in module.parameters())
print(f"\nparameters introduced here: {params}  (3 projections x {C}x{head_size})")


header("SUMMARY")
print("""Attention, in one line:

    out = softmax( Q K^T / sqrt(d) + mask ) V

  Q, K, V   three learned projections of the input
  Q K^T     every token scores every other token  -> (T, T)
  / sqrt(d) keeps softmax out of saturation
  mask      -inf above the diagonal: the future is invisible
  softmax   rows become distributions
  ... V     each token collects its weighted mix of VALUES

What changed versus the bigram model:
  before: position t's output depended only on token t
  after:  position t's output depends on tokens 0..t, with learned weights

What is still missing (next checkpoints):
  - an output projection back to n_embd
  - multiple heads in parallel        (checkpoint 3)
  - feed-forward, residual, LayerNorm (checkpoint 4)
  - stacking blocks, positional info  (checkpoint 5)
""")

header("TO PLAY WITH")
print("""  - set query/key/value to nn.Identity() and confirm you recover
    the plain dot-product version from step 5.
  - print wei[0] before the mask and find the cells that the mask kills.
  - change C and T and watch the shapes follow.""")
