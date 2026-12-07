"""Static configuration of the MAGI-2 giga kernel and the per-rank runtime tables (host side, numpy only)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VIDEO, AUDIO, TEXT, PAD = 0, 1, 2, 3


@dataclass(frozen=True)
class Magi2GigaCfg:
    """Static shapes of one SPMD NEFF. The defaults are MAGI-2 preview at 540p on 32 LNC2 ranks."""

    S: int = 3712                       # rows per rank (branch padded to cp * S)
    H: int = 3072                       # hidden size (one mHC stream)
    n_streams: int = 4
    heads: int = 24
    head_dim: int = 128
    n_layers: int = 40
    dense_layers: tuple = (0, 1, 38, 39)
    ffn_dense: int = 8192
    ranks: int = 32
    cp: int = 16
    video_ch: int = 48
    audio_ch: int = 64
    text_ch: int = 5120
    tok_ch: int = 64                    # x_tok channels (max of video/audio)
    lnc: int = 2
    eps: float = 1e-6
    sinkhorn_iters: int = 20
    sinkhorn_eps: float = 1e-12
    swiglu_alpha: float = 1.702
    swiglu_limit: float = 7.0
    text_max: int = 1792                # text rows a branch may hold (540p: cp * S - video - audio = 1798)

    @property
    def W(self) -> int:
        """Residual width (all streams)."""
        return self.n_streams * self.H

    @property
    def n_coef(self) -> int:
        """mHC logits per token: pre (n) + post (n) + res (n*n)."""
        return 2 * self.n_streams + self.n_streams ** 2

    @property
    def mhc_scale(self) -> float:
        return 1.0 / float(np.sqrt(float(self.W)))

    @property
    def n_dense(self) -> int:
        return len(self.dense_layers)

    @property
    def n_moe(self) -> int:
        return self.n_layers - self.n_dense

    @property
    def n_attn_slots(self) -> int:
        return 3 * self.n_dense + self.n_moe

    @property
    def n_slots(self) -> int:
        """Attention weight slots (the attn block's name)."""
        return self.n_attn_slots

    @property
    def txt_cols(self) -> int:
        """Columns of the text embedding each rank of a CP group computes (x0g's width)."""
        assert self.W % self.cp == 0
        return self.W // self.cp

    @property
    def emb_chunk(self) -> int:
        """Column chunk of the embed stage: <= 512 fp32 (one PSUM bank) and dividing txt_cols."""
        for c in (512, 384, 256, 128):
            if self.txt_cols % c == 0:
                return c
        raise ValueError(self.txt_cols)

    def cp_groups(self) -> list[list[int]]:
        return [list(range(b * self.cp, (b + 1) * self.cp)) for b in range(self.ranks // self.cp)]

    def program_rows(self, pid: int, npg: int) -> tuple[int, int]:
        """Rows [lo, hi) of program ``pid`` of ``npg`` (glue's row split)."""
        per = self.S // npg
        assert per * npg == self.S
        return pid * per, (pid + 1) * per

    def program_tiles(self, pid: int, npg: int, p: int = 128) -> list[tuple[int, int]]:
        """(row0, nrows) tiles of program ``pid``: full 128-row tiles and one shorter tail."""
        lo, hi = self.program_rows(pid, npg)
        return [(r, min(p, hi - r)) for r in range(lo, hi, p)]


# --- the layer table (runtime int32 input, constant) -----------------------------------------------

LTAB_COLS = 12
(LT_L, LT_IS_MOE, LT_DENSE_IDX, LT_MOE_IDX, LT_ATTN_V, LT_ATTN_A, LT_ATTN_T, LT_MLP_V, LT_MLP_A,
 LT_MLP_T) = range(10)


def dense_index(cfg: Magi2GigaCfg, layer: int) -> int:
    return cfg.dense_layers.index(layer)


def attn_slot(cfg: Magi2GigaCfg, layer: int, modality: int) -> int:
    """Attention weight slot of (layer, modality): 3d + m for dense layers, 3*n_dense + moe_idx otherwise."""
    if layer in cfg.dense_layers:
        return 3 * dense_index(cfg, layer) + modality
    return 3 * cfg.n_dense + moe_index(cfg, layer)


def moe_index(cfg: Magi2GigaCfg, layer: int) -> int:
    return [l for l in range(cfg.n_layers) if l not in cfg.dense_layers].index(layer)


def layer_table(cfg: Magi2GigaCfg) -> np.ndarray:
    """ltab [n_layers, 12] int32: l, is_moe, dense_idx, moe_idx, attn_slot v/a/t, mlp_slot v/a/t, 0, 0."""
    tab = np.zeros((cfg.n_layers, LTAB_COLS), np.int32)
    for l in range(cfg.n_layers):
        dense = l in cfg.dense_layers
        tab[l, LT_L] = l
        tab[l, LT_IS_MOE] = 0 if dense else 1
        tab[l, LT_DENSE_IDX] = dense_index(cfg, l) if dense else 0
        tab[l, LT_MOE_IDX] = 0 if dense else moe_index(cfg, l)
        for m in range(3):
            tab[l, LT_ATTN_V + m] = attn_slot(cfg, l, m)
            tab[l, LT_MLP_V + m] = 3 * dense_index(cfg, l) + m if dense else 0
    return tab


# --- per-rank row tables (runtime inputs, constant per request) --------------------------------------

@dataclass(frozen=True)
class BranchLayout:
    """Token counts of one CFG branch in the reference's packed order [video | audio | text]."""

    video: int
    audio: int
    text: int

    @property
    def valid(self) -> int:
        return self.video + self.audio + self.text


def rank_tables(cfg: Magi2GigaCfg, rank: int, branch: BranchLayout) -> dict[str, np.ndarray]:
    """seg [1,4], row_mod [S,1], txt_idx [S,1], rank_info [1,4] of ``rank`` (cfg index = rank // cp, cp index =
    rank % cp). txt_idx = the row's index in the branch's text embedding (text rows), 0 elsewhere."""
    assert branch.valid <= cfg.cp * cfg.S, (branch, cfg.cp * cfg.S)
    assert 1 <= branch.text <= cfg.text_max, (branch.text, cfg.text_max)
    c = rank % cfg.cp
    base = c * cfg.S
    bounds = np.cumsum([branch.video, branch.audio, branch.text])
    local = np.clip(bounds - base, 0, cfg.S).astype(np.int32)
    g = base + np.arange(cfg.S)
    row_mod = np.full(cfg.S, PAD, np.int32)
    row_mod[g < bounds[2]] = TEXT
    row_mod[g < bounds[1]] = AUDIO
    row_mod[g < bounds[0]] = VIDEO
    txt_idx = np.where(row_mod == TEXT, g - bounds[1], 0).astype(np.int32)
    return {
        "seg": np.array([[local[0], local[1], local[2], branch.valid]], np.int32),
        "row_mod": row_mod.reshape(cfg.S, 1),
        "txt_idx": txt_idx.reshape(cfg.S, 1),
        "rank_info": np.array([[rank, rank // cfg.cp, c, 0]], np.int32),
    }


def text_info(cfg: Magi2GigaCfg, n_text: int) -> np.ndarray:
    """tinfo [1, 4] int32 of the text-rows kernel: (n_text, 128-row tiles, 0, 0)."""
    assert 1 <= n_text <= cfg.text_max, (n_text, cfg.text_max)
    return np.array([[n_text, -(-n_text // 128), 0, 0]], np.int32)
