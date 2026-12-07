"""Glue pieces of the giga kernel on the NKI simulator vs the vllm-omni reference math, one at a time.

embed -> X0; enter(attn, layer 0) -> xn, coef; leave(attn) with a random yo -> X1; head(X1) -> v.
Real checkpoint weights (layer 0 = multimodal), one rank, S = 384, branch (256 video, 40 audio, 70 text).

  NEURON_LOGICAL_NC_CONFIG=2 NEURON_PLATFORM_TARGET_OVERRIDE=trn2 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    PYTHONPATH=.:$MAGI2_VLLM_OMNI_SHIM python scripts/magi2/golden/glue_unit.py
  (GLUE_EXACT=0: one rounding in mhc_leave instead of the reference's three)
"""
from __future__ import annotations

import os
import sys
from functools import partial
from pathlib import Path

import ml_dtypes
import numpy as np
import torch

sys.path.insert(0, os.environ.get("MAGI2_VLLM_OMNI_SHIM", ""))  # vllm-omni model code, importable without vllm
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nki  # noqa: E402
import nki.language as nl  # noqa: E402
import nki.lnc  # noqa: E402

from make_golden import CKPT, Ckpt as RefCkpt, build  # noqa: E402
from vllm_omni.diffusion.models.magi2.common_layers import ModalityDispatcher  # noqa: E402
from vllm_omni.diffusion.models.magi2.configuration_magi2 import Magi2PreviewConfig  # noqa: E402
from vllm_omni.diffusion.models.magi2.layers.native.mhc import MHCHandler  # noqa: E402
from vllm_omni.diffusion.models.magi2.layers.native.normalization import MultiModalityRMSNorm  # noqa: E402
from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2PostAdapter, Magi2PreAdapter  # noqa: E402

from difflet.backends.neuron.ops_impl.magi2 import giga_cfg as gc  # noqa: E402
from difflet.backends.neuron.ops_impl.magi2.glue import COEF_COLS, HEAD_COLS, boundary, embed  # noqa: E402
from difflet.backends.neuron.ops_impl.magi2.pack import Ckpt, pack_glue, text_embed_rows  # noqa: E402


def np_bf16(t: torch.Tensor) -> np.ndarray:
    return t.contiguous().view(torch.int16).numpy().view(ml_dtypes.bfloat16)


def np_f32(t: torch.Tensor) -> np.ndarray:
    return t.float().contiguous().numpy()

EXACT = os.environ.get("GLUE_EXACT", "1") == "1"   # mhc_leave rounding: reference-exact or one rounding
CFG = gc.Magi2GigaCfg(S=384, n_layers=1, dense_layers=(0,), ranks=1, cp=1, text_max=128)


@nki.jit
def glue_kernel(x_tok, temb4, x0g, txt_idx, row_mod, emb_v, emb_vb, emb_a, emb_ab, mhc_phi, mhc_coef, attn_gain,
                head_w, yo_in):
    cfg = CFG
    S, W, H = cfg.S, cfg.W, cfg.H
    npg = nl.num_programs(0)
    pid = nl.program_id(0) if npg > 1 else 0
    tiles = cfg.program_tiles(pid, npg)
    X0 = nl.ndarray((S, W), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="X0")
    X = nl.ndarray((S, W), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="X")
    xn = nl.ndarray((S, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="xn")
    coef = nl.ndarray((S, COEF_COLS), dtype=nl.float32, buffer=nl.shared_hbm, name="coef")
    v = nl.ndarray((S, HEAD_COLS), dtype=nl.float32, buffer=nl.shared_hbm, name="v")
    gstage = nl.ndarray((4, H), dtype=nl.float32, buffer=nl.private_hbm, name="gstage")
    kw = dict(X=X, yo=yo_in, coef=coef, xn=xn, v=v, row_mod=row_mod, tiles=tiles, gstage=gstage,
              mhc_phi=mhc_phi, mhc_coef=mhc_coef, head_w=head_w)
    embed(cfg, X0, x_tok, x0g, txt_idx, temb4, row_mod, emb_v, emb_vb, emb_a, emb_ab, tiles)
    embed(cfg, X, x_tok, x0g, txt_idx, temb4, row_mod, emb_v, emb_vb, emb_a, emb_ab, tiles)
    boundary(cfg, leave=False, enter="attn", layer=0, gain=attn_gain, **kw)
    xn_copy = nl.ndarray((S, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="xn_copy")
    coef_copy = nl.ndarray((S, COEF_COLS), dtype=nl.float32, buffer=nl.shared_hbm, name="coef_copy")
    import nki.isa as nisa
    for (r0, n) in tiles:
        t = nl.ndarray((n, H), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=xn[r0:r0 + n, :])
        nisa.dma_copy(dst=xn_copy[r0:r0 + n, :], src=t)
        c = nl.ndarray((n, COEF_COLS), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=c, src=coef[r0:r0 + n, :])
        nisa.dma_copy(dst=coef_copy[r0:r0 + n, :], src=c)
    boundary(cfg, leave=True, enter="head", exact_leave=EXACT, **kw)
    if npg > 1:
        nki.lnc.core_barrier(v, (0, 1))
    return X0, xn_copy, coef_copy, X, v


def stats(name, a, b, n):
    a = a[:n].float()
    b = b[:n].float()
    d = (a - b).abs()
    ulp = (d > 0).float().mean().item()
    rel = (d.norm() / b.norm().clamp_min(1e-30)).item()
    print(f"{name:10s} max abs {d.max().item():.3e}  rel {rel:.3e}  frac differing {ulp:.4f}  |ref| max "
          f"{b.abs().max().item():.3e}")


def main():
    cfg = CFG
    br = gc.BranchLayout(256, 40, 70)
    N, S, H = br.valid, cfg.S, cfg.H
    ck = Ckpt(CKPT)
    glue = pack_glue(cfg, ck, [0])
    g = torch.Generator().manual_seed(1)
    modality = torch.tensor([0] * br.video + [1] * br.audio + [2] * br.text, dtype=torch.int32)
    x = torch.zeros(N, cfg.text_ch)
    x[:br.video, :cfg.video_ch] = torch.randn(br.video, cfg.video_ch, generator=g)
    x[br.video:br.video + br.audio, :cfg.audio_ch] = torch.randn(br.audio, cfg.audio_ch, generator=g)
    txt = torch.randn(br.text, cfg.text_ch, generator=g).bfloat16()
    x[br.video + br.audio:, :] = txt.float()
    temb4 = torch.randn(4, 64, generator=g).bfloat16()
    temb4[3] = 0
    temb = temb4[modality.long()]
    yo = torch.zeros(S, H, dtype=torch.bfloat16)
    yo[:N] = torch.randn(N, H, generator=g).bfloat16()

    # reference
    config = Magi2PreviewConfig()
    md = ModalityDispatcher(modality, 3)
    vi, ai, ti = (torch.nonzero(modality == m).flatten() for m in range(3))
    refck = RefCkpt(CKPT)
    pre = build(Magi2PreAdapter, config)
    refck.load_into(pre, "pre_adapter.")
    post = build(Magi2PostAdapter, config)
    refck.load_into(post, "post_adapter.")
    p = "block.layers.0."
    with torch.no_grad():
        h0 = pre(x, vi, ai, ti)
        h0[:, :64] = temb
        handler = MHCHandler(4, H)
        mhc_norm = MultiModalityRMSNorm(4 * H, num_modality=3, out_dtype=torch.float32)
        mhc_norm.weight.copy_(ck.get(p + "mhc_norm.weight"))
        attn_pre = MultiModalityRMSNorm(H, num_modality=3)
        attn_pre.weight.copy_(ck.get(p + "attention.pre_norm.weight"))
        gg = lambda k: ck.get(p + k).float()  # noqa: E731
        streams = h0.reshape(N, 4, H)
        lg = handler.compute_logits(handler.flatten(streams), partial(mhc_norm, modality_dispatcher=md),
                                    gg("mhc_phi_fused_attn"))
        xin = handler.apply_pre(streams, (gg("mhc_alpha_pre_attn"), gg("mhc_bias_pre_attn"), lg[0]), out_dtype=torch.bfloat16)
        xn_ref = attn_pre(xin, md)
        post_c, res = handler.compute_post_residual(
            (gg("mhc_alpha_post_attn"), gg("mhc_bias_post_attn"), lg[1]),
            (gg("mhc_alpha_res_attn"), gg("mhc_bias_res_attn"), lg[2]), out_dtype=torch.bfloat16)
        h1 = handler.hyper_connect(streams, yo[:N], post_c, res).reshape(N, -1)
        v_ref = post(h1, vi, ai)

    tabs = gc.rank_tables(cfg, 0, br)
    x_tok = torch.zeros(S, cfg.tok_ch)
    x_tok[:br.video + br.audio] = x[:br.video + br.audio, :cfg.tok_ch]
    x0g = torch.zeros(cfg.text_max, cfg.W, dtype=torch.bfloat16)
    x0g[:br.text] = text_embed_rows(ck, txt)
    outs = nki.simulate(glue_kernel)(
        np_f32(x_tok), np_bf16(temb4), np_bf16(x0g), tabs["txt_idx"], tabs["row_mod"],
        np_bf16(glue["emb_v"]), np_bf16(glue["emb_vb"]), np_bf16(glue["emb_a"]), np_bf16(glue["emb_ab"]),
        np_bf16(glue["mhc_phi"]), np_f32(glue["mhc_coef"]), np_f32(glue["attn_gain"]), np_bf16(glue["head_w"]),
        np_bf16(yo))
    X0, xn, coef, X1, v = (torch.from_numpy(np.asarray(o, dtype=np.float32)) for o in outs)
    stats("X0", X0, h0, N)
    print("X0 pad rows max", X0[N:].abs().max().item())
    stats("xn", xn, xn_ref, N)
    print("xn pad rows max", xn[N:].abs().max().item())
    stats("post", coef[:, 0:4], post_c, N)
    stats("res", coef[:, 4:20], res.reshape(N, 16), N)
    stats("X1", X1, h1, N)
    stats("v", v, v_ref, N)


if __name__ == "__main__":
    main()
