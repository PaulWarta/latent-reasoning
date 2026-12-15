"""
Small GPT-2 (from scratch, like Zhu et al.: 2 layers, 8 heads, 768 dims) with three variants (edge-list versions v2-v5):

  coconut : C continuous thoughts. The last hidden state is fed back as the next input embedding
            (as in Coconut). C+2 forward passes; thanks to the KV cache the thought passes compute only
            1 position each.
  pause   : C fixed <pause> tokens instead of thoughts. Same number of positions, but no feedback ->
            everything in one forward pass, in parallel.
  ohne    : no thoughts, [A] directly after the question ("ohne" = without).

The prefix has the same length in all examples (fixed maze size), so we need no padding and the thought loop
is much simpler than in the Coconut repo.

Data v5: ids has shape (B, L, 2); an edge {a, b} is embedded as E[a] + E[b] + E[[K]] (see embed).
For (B, L) ids (v2-v4) everything behaves as before.
"""
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from daten import TOK, VOCAB


def build_model(n_layer=2, n_head=8, n_embd=768, n_positions=512):
    cfg = GPT2Config(
        vocab_size=VOCAB,
        n_positions=n_positions,
        n_embd=n_embd,
        n_layer=n_layer,
        n_head=n_head,
        bos_token_id=TOK["<bos>"],
        eos_token_id=TOK["<bos>"],
    )
    return GPT2LMHeadModel(cfg)  # input embeddings and output layer share their weights (tied)


def embed(model, ids):
    """ids (B, L) -> wte(ids). ids (B, L, 2) (v5): column 1 >= 0 marks an edge, embedded as
    E[a] + E[b] + E[[K]]; otherwise only E[a]. Same embedding matrix as for single tokens (tied with the output)."""
    wte = model.transformer.wte
    if ids.dim() == 2:
        return wte(ids)

    a, b = ids[..., 0], ids[..., 1]
    is_edge = (b >= 0).unsqueeze(-1).to(wte.weight.dtype)
    second = wte(b.clamp(min=0)) + wte.weight[TOK["[K]"]]
    return wte(a) + is_edge * second


def forward_pass(model, ids, mode, C, perturb=None, offset=0, with_answer_token=True):
    """
    ids:      (B, L) prefix, ends with the start cell; v5: (B, L, 2), see embed
    mode:     "coconut" | "pause" | "ohne"
    C:        number of thoughts or pause tokens
    perturb:  optional function (i, h) -> h, changes thought i before it is fed back (perturbation experiments)
    offset:   position shift (v4): the sequence starts at position `offset` instead of 0. Random during training,
              so that all position embeddings get trained and the circuit is not tied to fixed positions.
    with_answer_token:
              True = append the token [A] and read the answer there (up to v5).
              False = read the answer at the last existing position: ohne -> start cell, pause -> last pause,
              coconut -> output after the last thought. Reason: [A] has the same input in every example, so it
              does not know where S is; the model would need two chained heads (fetch S, then find the edge) that
              are useless on their own. At the start cell one head suffices (query E[S] finds the edges with S).

    Returns: logits (B, VOCAB) for the answer token, thoughts (B, C, D) or None
    """
    B, L, device = ids.shape[0], ids.shape[1], ids.device
    answer_tok = torch.full((B, 1), TOK["[A]"], dtype=torch.long, device=device)
    wte = model.transformer.wte
    x = embed(model, ids)                         # (B, L, D)

    def positions(start, length):
        return torch.arange(offset + start, offset + start + length, device=device).unsqueeze(0).expand(B, -1)

    if mode == "ohne" or C == 0:
        if not with_answer_token:
            return model(inputs_embeds=x, position_ids=positions(0, L)).logits[:, -1], None
        out = model(inputs_embeds=torch.cat([x, wte(answer_tok)], dim=1), position_ids=positions(0, L + 1))
        return out.logits[:, -1], None

    if mode == "pause":
        pause_tok = torch.full((B, C), TOK["<pause>"], dtype=torch.long, device=device)
        if not with_answer_token:
            out = model(inputs_embeds=torch.cat([x, wte(pause_tok)], dim=1), position_ids=positions(0, L + C))
            return out.logits[:, -1], None
        out = model(inputs_embeds=torch.cat([x, wte(pause_tok), wte(answer_tok)], dim=1),
                    position_ids=positions(0, L + C + 1))
        return out.logits[:, -1], None

    assert mode == "coconut", mode

    # 1st pass: the whole prefix, keep the KV cache
    out = model.transformer(inputs_embeds=x, position_ids=positions(0, L), use_cache=True)
    cache = out.past_key_values
    h = out.last_hidden_state[:, -1:, :]          # (B, 1, D) last hidden state (after ln_f) = thought 1

    thoughts = []
    for i in range(C):
        if perturb is not None:
            h = perturb(i, h)
        thoughts.append(h)

        # Feed thought i as input embedding at position L+i
        out = model.transformer(inputs_embeds=h, past_key_values=cache, position_ids=positions(L + i, 1),
                                use_cache=True)
        cache = out.past_key_values
        h = out.last_hidden_state[:, -1:, :]      # becomes the next thought

    if not with_answer_token:                     # output after the last thought (position L+C-1) = answer
        return model.lm_head(h[:, -1]), torch.cat(thoughts, dim=1)

    # Last pass: token [A]; its output predicts the target
    out = model.transformer(inputs_embeds=wte(answer_tok), past_key_values=cache, position_ids=positions(L + C, 1),
                            use_cache=True)
    logits = model.lm_head(out.last_hidden_state[:, -1])
    return logits, torch.cat(thoughts, dim=1)
