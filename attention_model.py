# attention_model.py — v1: the bigram, plus causal self-attention.
#
# What changed relative to bigram.py:
#   1. embedding dim (n_embd) is now DECOUPLED from vocab_size
#   2. positional embeddings, so the model knows the order of tokens
#   3. one causal self-attention head, so position t can read positions 0..t
#   4. a linear head projecting n_embd -> vocab_size to produce logits
#
# What is NOT here yet (added in later stages):
#   multiple heads, feed-forward, residual connections, LayerNorm, stacking.
#
# All the non-architecture machinery (data, batching, training, sampling,
# parameter printing) lives in common.py.
import torch
import torch.nn as nn
from torch.nn import functional as F

import common
from common import block_size, vocab_size, device

# --------------------------------------------------------------------------
# architecture hyperparameters
# --------------------------------------------------------------------------
n_embd = 64          # width of the representation (was vocab_size in the bigram)
n_head = 1           # single head for now; head_size = n_embd


# --------------------------------------------------------------------------
# one causal self-attention head
# --------------------------------------------------------------------------
class Head(nn.Module):
    """Single head of self-attention, with a causal mask."""

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # registered as a buffer: it is not a parameter, but it moves with .to(device)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)                              # (B, T, head_size)
        q = self.query(x)                            # (B, T, head_size)
        # affinity: how much does each token care about each other token
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5     # (B, T, T)
        # causal mask: -inf above the diagonal -> exp(-inf) = 0 after softmax
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        return wei @ self.value(x)                   # (B, T, head_size)


# --------------------------------------------------------------------------
# the model
# --------------------------------------------------------------------------
class AttentionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.head = Head(n_embd)                     # head_size == n_embd for one head
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok = self.token_embedding(idx)                          # (B, T, n_embd)
        pos = self.position_embedding(torch.arange(T, device=idx.device))  # (T, n_embd)
        x = tok + pos                                            # broadcast over batch
        x = self.head(x)                                         # (B, T, n_embd)
        logits = self.lm_head(x)                                 # (B, T, vocab_size)

        if targets is None:
            return logits, None
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss


# --------------------------------------------------------------------------
# run it
# --------------------------------------------------------------------------
if __name__ == "__main__":
    model = AttentionModel().to(device)
    common.print_setup(n_embd=n_embd, n_head=n_head)
    common.print_parameters(model, show_values=common.values_from_argv())
    print()

    common.train(model)

    print("\n--- sample (temperature 1.0) ---")
    print(common.generate(model, "ROMEO: ", 300))
    print("\n--- sample (temperature 0.5) ---")
    print(common.generate(model, "ROMEO: ", 300, temperature=0.5))
