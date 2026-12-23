# affine_model.py — no attention at all. What is left, and what does n_embd buy?
#
# The model is exactly:
#
#       token idx --> embedding(n_embd) --> [+ position] --> lm_head --> softmax
#
# There is no attention, so positions never mix. Each prediction depends only
# on (this token, this position). With block_size = 1 the position part is
# constant, so the model is a pure lookup:  token --> next token.
#
# Why it is still not the bigram
# ------------------------------
# The bigram stores a full (V x V) table. Here the same table must be produced
# as a product of two thin matrices:
#
#       logits[i][j] = (E[i] + P[0]) . W[j]
#
# so the (V x V) logit matrix has rank at most  n_embd + 1  (the +1 comes from
# the position vector, one extra direction shared by every row). Setting
# n_embd = V recovers the bigram exactly.
#
# A tempting but WRONG inference: "a k-periodic pattern needs a centred
# k-cycle, rank k-1, so n_embd >= k-2." Measured with --sweep-alphabet:
# every period up to 6 is learned with n_embd = 1 (rank 2). The reason is that
# softmax plus argmax throws away everything except the ORDERING of the logits.
# With n_embd = 1 the embedding is a scalar s_i, so
#
#       logits[i][j] = a_j * s_i + b_j
#
# i.e. row i is a point on a LINE through logit space, parameterised by s_i.
# As s_i varies, the argmax walks the upper envelope of V lines, which visits
# up to V distinct tokens. A rank-2 matrix can therefore encode ANY permutation
# of predictions. Low rank limits how well the distribution is CALIBRATED, not
# which token wins.
#
# What n_embd=1 genuinely cannot do is XOR, and not for a rank reason: this
# model never mixes positions, so with block_size=1 the verdict is simply not
# in the input. It sits exactly AT the information floor (see the report).
# That is what attention adds: the ability to look at more than one token.
#
# Note --block-size > 1 does NOT help here, because positions never mix either.
#
#   python affine_model.py --segments learnable --alphabet 3 --n-embd 1
#   python affine_model.py --segments learnable --alphabet 6 --n-embd 1
#   python affine_model.py --sweep-alphabet          # k = 1..6, same n_embd
#   python affine_model.py --segments xor
#   python affine_model.py --no-position             # removes the +1 rank
#   python affine_model.py -v                        # dump weights
import argparse

import torch
import torch.nn as nn
from torch.nn import functional as F

import common
import synthetic
from synthetic import ALL_SEGMENTS

SEED = 1337


# --------------------------------------------------------------------------
# the model: embedding -> affine -> logits. Nothing else.
# --------------------------------------------------------------------------
class AffineModel(nn.Module):
    def __init__(self, vocab_size, n_embd, block_size=1, use_position=True):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.use_position = use_position
        if use_position:
            self.position_embedding = nn.Embedding(block_size, n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        # print("idx:")
        # print(idx)
        B, T = idx.shape
        x = self.token_embedding(idx)                    # (B, T, n_embd)
        # print("x:")
        # print(x)
        if self.use_position:
            pos = self.position_embedding(torch.arange(T, device=idx.device))
            # print("pos:")
            # print(pos)
            x = x + pos                                  # (T, n_embd) broadcasts
            # print("x:")
            # print(x)
        logits = self.lm_head(x)                         # (B, T, vocab_size)
        # print("logits:")
        # print(logits)

        if targets is None:
            return logits, None
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss


# --------------------------------------------------------------------------
# token sequence generation
# --------------------------------------------------------------------------
# Generation slides a window of `block_size` tokens and samples from the LAST
# position. For this model that means only the final token matters: positions
# never mix, and after the first few steps the last token always sits at the
# same slot, so its position embedding is effectively constant. Generation is
# therefore a Markov walk on the learned transition table -- which is exactly
# why it locks onto a periodic pattern and never leaves it (until temperature
# high enough to make it jump).
def count_cycle_breaks(s, alphabet_size):
    """How many consecutive pairs violate the intended cycle."""
    pattern = synthetic.LEARNABLE_POOL[:alphabet_size]
    bad = 0
    for a, b in zip(s, s[1:]):
        if a in pattern:
            nxt = pattern[(pattern.index(a) + 1) % len(pattern)]
            if b != nxt:
                bad += 1
    return bad


def generation_phase(model, ds, cfg, prompt, n_tokens, segments, alphabet_size):
    print()
    print(f"--- generation (prompt={prompt!r}, {n_tokens} tokens) ---")
    # The learned logits are very sharp (spread ~30 nats), so ordinary
    # temperatures do nothing: even T=1 leaves probabilities at 0.9997.
    # You need T ~ 5+ before sampling can jump off the cycle.
    for temp in (0.2, 1.0, 15.0):
        out = common.generate(model, ds, cfg, prompt, n_tokens, temperature=temp)
        print(f"  T={temp:<4} {out!r}")
        if "learnable" in segments:
            breaks = count_cycle_breaks(out, alphabet_size)
            total = max(1, len(out) - 1)
            verdict = "perfect cycle" if breaks == 0 else f"{breaks}/{total} breaks"
            print(f"          {verdict}")
    print("  (T=temperature: divides the logits before softmax.")
    print("   Below T~5 the rule is always followed; above it, sampling escapes.)")


# --------------------------------------------------------------------------
# one experiment
# --------------------------------------------------------------------------
def run(segments, alphabet_size, n_embd, block_size, use_position,
        max_steps, verbose, gen_tokens=60, prompt=None):
    text, segs, masks = synthetic.build_corpus(segments, alphabet_size, seed=SEED)
    ds = common.CharDataset(text, name="affine:" + "+".join(segments))
    cfg = common.Config(
        block_size=block_size,
        batch_size=64,
        max_steps=max_steps,
        lr=1e-2,
        eval_interval=max(1, max_steps // 4),
    )

    common.set_seed(SEED)
    model = AffineModel(ds.vocab_size, n_embd, block_size, use_position).to(common.device)

    if verbose:
        common.print_setup(ds, cfg, n_embd=n_embd,
                           alphabet=alphabet_size, position=use_position)
        print(f"parameters : {sum(p.numel() for p in model.parameters())}")
        print(f"alphabet   : {''.join(ds.chars)!r}")
        print()

    common.train(model, ds, cfg, verbose=verbose)

    got, counts = synthetic.loss_by_segment(model, ds, cfg, segs, masks)
    floor = synthetic.window_entropy_floor(ds, segs, masks, cfg.block_size)

    if verbose:
        synthetic.print_report(got, floor, counts, segments)

        mat = synthetic.logit_matrix(model, ds, block_size)
        rank = torch.linalg.matrix_rank(mat).item()
        print(f"\nlogit matrix: {tuple(mat.shape)}, "
              f"rank {rank} / {ds.vocab_size}  "
              f"(n_embd={n_embd}, +1 for position={use_position})")

        if "learnable" in segments:
            k = alphabet_size
            first = synthetic.LEARNABLE_POOL[0]
            synthetic.print_transition(
                model, ds, block_size,
                target=lambda i, k=k, first=first: (
                    ds.stoi[first] if ds.itos[i] == synthetic.LEARNABLE_POOL[k - 1]
                    else ds.stoi[synthetic.LEARNABLE_POOL[
                        (synthetic.LEARNABLE_POOL.index(ds.itos[i]) + 1) % k]]
                    if ds.itos[i] in synthetic.LEARNABLE_POOL[:k] else i
                ),
            )
        if "xor" in segments and {"y", "n"} <= set(ds.stoi):
            synthetic.xor_diagnostic(model, ds, cfg, segs, masks)

        if gen_tokens > 0:
            start = prompt
            if start is None:
                start = (synthetic.LEARNABLE_POOL[:alphabet_size]
                         if "learnable" in segments else synthetic.XOR_PAYLOAD)
            generation_phase(model, ds, cfg, start, gen_tokens,
                             segments, alphabet_size)

    return got, floor, model, ds


# --------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="No-attention affine model.")
    ap.add_argument("--segments", default="learnable",
                    help=f"comma-separated subset of {ALL_SEGMENTS}")
    ap.add_argument("--alphabet", type=int, default=3,
                    help="period of the learnable pattern: 1=aaaa, 2=abab, 3=abcabc, ...")
    ap.add_argument("--n-embd", type=int, default=1, help="embedding width")
    ap.add_argument("--block-size", type=int, default=1)
    ap.add_argument("--no-position", action="store_true",
                    help="drop the position embedding (removes one rank)")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--sweep-alphabet", action="store_true",
                    help="rerun for alphabet 1..6 and print the threshold table")
    ap.add_argument("--generate", type=int, default=60,
                    help="tokens to generate after training (0 disables)")
    ap.add_argument("--prompt", default=None,
                    help="generation prompt (default: the learnable pattern)")
    ap.add_argument("-v", "--values", action="store_true")
    args = ap.parse_args()

    segments = tuple(x.strip() for x in args.segments.split(",") if x.strip())
    if set(segments) - set(ALL_SEGMENTS) or not segments:
        ap.error(f"segments must be a subset of {ALL_SEGMENTS}")

    if args.sweep_alphabet:
        print(f"sweeping learnable alphabet size, n_embd={args.n_embd}, "
              f"position={not args.no_position}, steps={args.steps}\n")
        print(f"{'period k':>9} {'pattern':<10} {'vocab':>6} {'params':>7} "
              f"{'rank':>5} {'loss':>8} {'floor':>8}  verdict")
        print("─" * 78)
        for k in range(1, len(synthetic.LEARNABLE_POOL) + 1):
            got, floor, model, ds = run(
                ("learnable",), k, args.n_embd, args.block_size,
                not args.no_position, args.steps, verbose=False,
            )
            loss = got["learnable"]
            fl = floor.get("learnable", float("nan"))
            mat = synthetic.logit_matrix(model, ds, args.block_size)
            rank = torch.linalg.matrix_rank(mat).item()
            pat = synthetic.LEARNABLE_POOL[:k]
            good = "learned" if loss < 0.05 else ("partial" if loss < fl + 0.5 else "FAILED")
            print(f"{k:>9} {pat:<10} {ds.vocab_size:>6} "
                  f"{sum(p.numel() for p in model.parameters()):>7} "
                  f"{rank:>5} {loss:>8.4f} {fl:>8.4f}  {good}")
        print()
        print("rank is that of the learned (vocab x vocab) logit matrix.")
        print("Every period is learned with n_embd=1 (rank 2): softmax+argmax only")
        print("care about the ORDER of the logits, and a rank-2 family traces a line")
        print("through logit space whose argmax visits up to vocab tokens.")
        print("Low rank limits CALIBRATION, not which token wins.")
    else:
        _, _, model, ds = run(
            segments, args.alphabet, args.n_embd, args.block_size,
            not args.no_position, args.steps, verbose=True,
            gen_tokens=args.generate, prompt=args.prompt,
        )
        # Dump the TRAINED weights. An earlier version rebuilt a fresh model
        # here, so `-v` showed the random initialisation and disagreed with
        # every value seen during training.
        if args.values:
            common.print_parameters(model, show_values=True, rows=64, cols=64)
