"""
v6 model: small transformer (like GPT-2: pre-LN, GELU, 2 layers, 8 heads, 768 dims), own implementation,
because attention needs a special mask:

  sequence = [n*n grid cells] [Q] [x_1 .. x_C]
  - Grid cells see each other (bidirectional), but never Q or the thoughts.
  - Q and the thoughts see the whole grid and all earlier thoughts (causal).
  Because the grid never sees the thoughts, recomputing per thought is identical to a KV cache.

Input embedding of a cell: F[cell] + Row[r] + Col[c] + Wall[4 bits] (+ start marker on the start cell).
  F[cell] is the 2D position (cell id row*8+col, i.e. the same across maze sizes).
Position k after the grid additionally gets Step[k] (k = 0 is Q).

Modes:
  coconut: x_k = output (after ln_f) at position k-1  -> continuous thoughts
  pause:   x_k = fixed pause vector
  ohne:    C = 0, only Q ("ohne" = without thoughts)
  cot:     explicit reasoning: x_k = discrete token "cells reached so far" (set, 0/1 per cell), embedded as the
           sum of the cell embeddings / sqrt(size). Training with teacher forcing (gold sets = BFS layers),
           inference autoregressive: set = cells with score > 0 at the previous position. No feedback except the set.
Readout ("tied" as in GPT-2): Score(cell) = h . F[cell] + b; > 0 means "reachable".
Every position after the grid yields such a prediction -> for coconut this is directly the heatmap of a thought.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from generator import N_MAX

# Parameter names of checkpoints written before the code was translated -> current names
LEGACY_NAMES = {
    "feld.weight": "cell_emb.weight", "zeile.weight": "row_emb.weight", "spalte.weight": "col_emb.weight",
    "wand.weight": "wall_emb.weight", "schritt.weight": "step_emb.weight",
    "start": "start_mark", "q": "query", "ziel": "target_mark", "uhr": "clock",
    "bias": "readout_bias", "g_skala": "thought_scale",
}


def load_grid_model(ckpt_path):
    """Model of a training run with its weights (on the CPU). Returns (model, checkpoint dict, config)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    model = GridModel(cfg["n_layer"], cfg["n_head"], cfg["n_embd"], n_max=cfg.get("n_max", 8))
    model.load_state_dict(ckpt["model"], strict=False)   # strict=False: older checkpoints without some parameters
    return model, ckpt, cfg


class Block(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.n_head = n_head
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask, cache=None):
        """cache: None or a list [K, V] of earlier positions of this layer; extended by the new positions."""
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.n_head, D // self.n_head).permute(2, 0, 3, 1, 4)

        if cache is not None:
            if cache:
                k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
            cache[:] = [k, v]

        attention = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(attention.transpose(1, 2).reshape(B, L, D))
        return x + self.mlp(self.ln2(x))


class GridModel(nn.Module):
    def __init__(self, n_layer=2, n_head=8, d=768, k_max=32, n_max=N_MAX):
        super().__init__()
        # The order of the parameters below fixes the random initialization: do not reorder.
        self.n_max = n_max   # largest grid (default 8); determines cell, row and column embeddings
        self.cell_emb = nn.Embedding(n_max * n_max, d)
        self.row_emb, self.col_emb = nn.Embedding(n_max, d), nn.Embedding(n_max, d)
        self.wall_emb = nn.Embedding(16, d)
        self.step_emb = nn.Embedding(k_max + 1, d)
        self.start_mark, self.query, self.pause = (nn.Parameter(torch.randn(d) * 0.02) for _ in range(3))

        # v6z (goal-directed): marker for both target candidates Z and X (same vector for both, so the model only
        # sees "here is a candidate", not which one is reachable). Zero init uses no random numbers -> the
        # initialization of older configs stays bit-identical.
        self.target_mark = nn.Parameter(torch.zeros(d))

        # Ponder (the model chooses the number of thoughts itself): halting probability after every position,
        # lambda_k = sigmoid(h_k . halt_w + halt_b). Initialized without random numbers (see above).
        self.halt_w = nn.Parameter(torch.zeros(d))
        self.halt_b = nn.Parameter(torch.tensor(-2.0))

        # clock=False: all thoughts get the same step embedding (step_emb[1]) -> the model cannot count.
        # Buffer in the state_dict -> loaded with the checkpoint; old checkpoints: default True.
        self.register_buffer("clock", torch.tensor(True))

        self.blocks = nn.ModuleList(Block(d, n_head) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d)
        self.readout_bias = nn.Parameter(torch.zeros(1))

        # Thoughts come back after ln_f with norm ~sqrt(D), input embeddings have ~1 -> learnable factor that starts
        # so that a thought is as large as a normal input (without it, training collapsed).
        self.thought_scale = nn.Parameter(torch.tensor(1.0 / math.sqrt(d)))

        self.apply(self._init)
        for block in self.blocks:   # GPT-2: smaller init for the residual projections
            nn.init.normal_(block.proj.weight, std=0.02 / math.sqrt(2 * n_layer))
            nn.init.normal_(block.mlp[2].weight, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Also accepts checkpoints with the old (German) parameter names."""
        state_dict = {LEGACY_NAMES.get(k, k): v for k, v in state_dict.items()}
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def cell_ids(self, n, device):
        rows, cols = torch.meshgrid(torch.arange(n, device=device), torch.arange(n, device=device), indexing="ij")
        return (rows * self.n_max + cols).reshape(-1), rows.reshape(-1), cols.reshape(-1)

    def embed_grid(self, walls, start, n, targets=None):
        """targets: None or (B, 2) local cell indices of Z and X -> both get the target marker."""
        ids, rows, cols = self.cell_ids(n, walls.device)
        x = self.cell_emb(ids) + self.row_emb(rows) + self.col_emb(cols)       # (n*n, D)
        x = x.unsqueeze(0) + self.wall_emb(walls)                               # (B, n*n, D)

        is_start = F.one_hot(start, n * n).unsqueeze(-1).to(x.dtype)
        x = x + is_start * self.start_mark

        if targets is not None:
            x = x + F.one_hot(targets, n * n).sum(1).unsqueeze(-1).to(x.dtype) * self.target_mark
        return x

    def run_full(self, x, grid_len):
        """Whole sequence in one pass with the special mask (reference without cache)."""
        L = x.shape[1]
        i = torch.arange(L, device=x.device)
        mask = torch.where(i[:, None] < grid_len, i[None, :] < grid_len, i[None, :] <= i[:, None])
        for block in self.blocks:
            x = block(x, mask)
        return self.ln_f(x)

    def read_out(self, h, n):
        ids, _, _ = self.cell_ids(n, h.device)
        return h @ self.cell_emb(ids).T + self.readout_bias                     # (B, K, n*n)

    def extend(self, x_new, caches, n_cached):
        """New positions (B, m, D) after n_cached cached positions: they see everything cached and each other causally."""
        m = x_new.shape[1]
        i = torch.arange(m, device=x_new.device)
        j = torch.arange(n_cached + m, device=x_new.device)
        mask = (j[None, :] < n_cached) | (j[None, :] - n_cached <= i[:, None])

        for block, cache in zip(self.blocks, caches):
            x_new = block(x_new, mask, cache)
        return self.ln_f(x_new)

    def embed_set(self, cell_set, n):
        """cell_set: (B, K, n*n) with 0/1 -> input vector of a CoT token (B, K, D)"""
        ids, _, _ = self.cell_ids(n, cell_set.device)
        return (cell_set @ self.cell_emb(ids)) / cell_set.sum(-1, keepdim=True).clamp(min=1).sqrt()

    def forward(self, walls, start, n, mode, C, perturb=None, targets=None, gold_sets=None):
        """Returns logits (B, C+1, n*n) for position Q, x_1 .. x_C, and thoughts (B, C, D) or None.
        The grid is computed once (KV cache), afterwards only the new positions; identical to run_full()."""
        grid_len = n * n
        x = self.embed_grid(walls, start, n, targets)

        caches = [[] for _ in self.blocks]
        for block, cache in zip(self.blocks, caches):     # grid: bidirectional
            x = block(x, None, cache)

        query = (self.query + self.step_emb.weight[0]).expand(x.shape[0], 1, -1)

        if mode == "ohne" or C == 0:
            return self.read_out(self.extend(query, caches, grid_len), n), None

        if mode == "pause":
            pauses = (self.pause + self.step_emb.weight[1:C + 1]).expand(x.shape[0], -1, -1)
            return self.read_out(self.extend(torch.cat([query, pauses], 1), caches, grid_len), n), None

        if mode == "cot":
            if gold_sets is not None:    # teacher forcing: gold sets (B, C, n*n) as input, all in parallel
                cot_tokens = self.embed_set(gold_sets, n) + self.step_emb.weight[1:C + 1]
                return self.read_out(self.extend(torch.cat([query, cot_tokens], 1), caches, grid_len), n), None

            h, outputs = self.extend(query, caches, grid_len), []
            for k in range(C):           # autoregressive: the own discrete set becomes the next token
                outputs.append(h)
                own_set = (self.read_out(h, n) > 0).to(h.dtype)
                next_input = self.embed_set(own_set, n) + self.step_emb.weight[k + 1]
                h = self.extend(next_input, caches, grid_len + 1 + k)
            outputs.append(h)
            return self.read_out(torch.cat(outputs, 1), n), None

        assert mode == "coconut", mode
        h, outputs, thoughts = self.extend(query, caches, grid_len), [], []
        for k in range(C):
            outputs.append(h)
            if perturb is not None:
                h = perturb(k, h)
            thoughts.append(h)

            step = self.step_emb.weight[k + 1] if self.clock else self.step_emb.weight[1]
            h = self.extend(h * self.thought_scale + step, caches, grid_len + 1 + k)
        outputs.append(h)

        self.last_outputs = torch.cat(outputs, 1)          # (B, C+1, D) for the halting head (ponder)
        return self.read_out(torch.cat(outputs, 1), n), torch.cat(thoughts, 1)

    def halt(self, H):
        """Halting logits (B, K) from the outputs H (B, K, D) at Q, G1..GC"""
        return H @ self.halt_w + self.halt_b

    def forward_full(self, walls, start, n, mode, C):
        """Reference without cache (whole sequence recomputed per thought), only for testing."""
        grid_len = n * n
        x = self.embed_grid(walls, start, n)
        query = (self.query + self.step_emb.weight[0]).expand(x.shape[0], 1, -1)

        if mode == "ohne" or C == 0:
            return self.read_out(self.run_full(torch.cat([x, query], 1), grid_len)[:, grid_len:], n)

        if mode == "pause":
            pauses = (self.pause + self.step_emb.weight[1:C + 1]).expand(x.shape[0], -1, -1)
            return self.read_out(self.run_full(torch.cat([x, query, pauses], 1), grid_len)[:, grid_len:], n)

        sequence, outputs = torch.cat([x, query], 1), []
        for k in range(C):
            h = self.run_full(sequence, grid_len)[:, -1:]
            outputs.append(h)
            step = self.step_emb.weight[k + 1] if self.clock else self.step_emb.weight[1]
            sequence = torch.cat([sequence, h * self.thought_scale + step], 1)
        outputs.append(self.run_full(sequence, grid_len)[:, -1:])
        return self.read_out(torch.cat(outputs, 1), n)
