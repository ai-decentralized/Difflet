"""Single-rank device run + profile of magi2_giga_step at 540p row shape (S = 3712, 40 layers, LNC2, cp = 1):
real checkpoint glue / attention / dense-MLP weights. The MoE block needs 32 ranks (EP): here the MoE layers are
skipped (--skip moe, or mlp) and the moe_* inputs are [1, 1] dummies.

The rank holds one branch slice (video 3 x 32 x 31 = 2976 rows, audio 250, text 429, pad 57): every modality
and the pad path run. Attention is local (cp = 1: 3712 keys instead of 59,392), so this measures the glue,
the per-rank projections and the MLP stand-ins, not the CP attention.

  NEURON_PLATFORM_TARGET_OVERRIDE=trn2 TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=. python \
    scripts/magi2/    dev_single.py [--layers 40] [--profile]
"""
from __future__ import annotations

import os
import argparse
import json
import sys
import time
from pathlib import Path

import ml_dtypes
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from neffrun import capture, compile_neff, load_outputs, summary, write_inputs  # noqa: E402

from difflet.backends.neuron.ops_impl.magi2 import giga_cfg as gc  # noqa: E402
from difflet.backends.neuron.ops_impl.magi2 import tables  # noqa: E402
from difflet.backends.neuron.magi2.mlp.dense_kernels import pack_dense_mlp  # noqa: E402
from difflet.backends.neuron.ops_impl.magi2.pack import Ckpt, pack_glue, text_embed_rows  # noqa: E402
from difflet.backends.neuron.ops_impl.magi2_attn_pack import pack_attn  # noqa: E402


def np_bf16(t: torch.Tensor) -> np.ndarray:
    return t.contiguous().view(torch.int16).numpy().view(ml_dtypes.bfloat16)


def np_f32(t: torch.Tensor) -> np.ndarray:
    return t.float().contiguous().numpy()

CKPT = os.path.join(os.environ.get("MAGI2_CHECKPOINT", "MAGI-2-preview"), "preview")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--tag", default="single_540p")
    ap.add_argument("--time", action="store_true", help="per-exec device time from two unprofiled captures")
    ap.add_argument("--reuse", action="store_true", help="reuse the tag's NEFF and inputs")
    ap.add_argument("--skip", default="", help='comma list of attn / mlp / moe; "attn,mlp" = glue only')
    ap.add_argument("--cores", default="0", help="logical core (one half trn2.48xlarge: 0-31)")
    ap.add_argument("--fused-leave", action="store_true", help="mhc_leave with one rounding (glue.EXACT_LEAVE=False)")
    ap.add_argument("--glue-mod", default="", help="A/B test: take boundary() from this sibling module of glue")
    args = ap.parse_args()
    import inspect

    from difflet.backends.neuron.ops_impl.magi2 import glue
    glue.EXACT_LEAVE = not args.fused_leave

    from difflet.backends.neuron.ops_impl.magi2.giga import magi2_giga_step, register_cfg
    if args.glue_mod:
        import importlib
        from difflet.backends.neuron.ops_impl.magi2 import giga as giga_mod
        alt = importlib.import_module(f"difflet.backends.neuron.ops_impl.magi2.{args.glue_mod}")
        alt.EXACT_LEAVE = glue.EXACT_LEAVE
        giga_mod.boundary = alt.boundary

    L = args.layers
    full = gc.Magi2GigaCfg()
    dense_ck = [l for l in full.dense_layers]
    if L == 40:
        layers = list(range(40))
    else:  # first and last dense pair plus MoE layers in between
        layers = [0, 1] + list(range(2, 2 + L - 4)) + [38, 39]
    dense = tuple(i for i, l in enumerate(layers) if l in dense_ck)
    cfg = gc.Magi2GigaCfg(n_layers=L, dense_layers=dense, ranks=1, cp=1)
    register_cfg("dev1", cfg)
    S, W, H = cfg.S, cfg.W, cfg.H
    vthw, na, nt = (3, 32, 31), 250, 429
    br = tables.layout_of(vthw, na, nt)

    ck = Ckpt(CKPT)
    t0 = time.time()
    glue = pack_glue(cfg, ck, layers)
    attn_all = pack_attn(ck.get, None, 0)
    slots = []
    for l in layers:
        slots += [3 * full.dense_layers.index(l) + m for m in range(3)] if l in dense_ck else \
                 [3 * full.n_dense + gc.moe_index(full, l)]
    attn = {k: (v[slots] if k not in ("attn_sink", "attn_shift") else v[layers]) for k, v in attn_all.items()}
    dmlp = pack_dense_mlp(cfg, ck, [l for l in layers if l in dense_ck])
    print(f"packed in {time.time() - t0:.0f}s", flush=True)
    g = torch.Generator().manual_seed(0)
    if cfg.n_moe and not {"mlp", "moe"} & set(args.skip.split(",")):
        raise SystemExit("MoE layers need 32 ranks (EP): use --skip moe / mlp here, dit32.py for the MoE block")
    from difflet.backends.neuron.ops_impl.magi2_moe_fast import FAST_WEIGHTS
    moe_dummy = {k: (np.zeros((1, 1), np.int32) if k == "moe_rinfo" else
                     np_f32(torch.zeros(1, 1)) if k == "moe_bias" else np_bf16(torch.zeros(1, 1))) for k in FAST_WEIGHTS}

    x_tok = torch.zeros(S, 64)
    x_tok[:br.video, :48] = torch.randn(br.video, 48, generator=g)
    x_tok[br.video:br.video + na] = torch.randn(na, 64, generator=g)
    ctx = (torch.randn(nt, 5120, generator=g)).bfloat16()
    x0g = torch.zeros(cfg.text_max, W, dtype=torch.bfloat16)
    x0g[:nt] = text_embed_rows(ck, ctx)
    temb4 = tables.time_table(torch.tensor([0.75]))[0]
    rope = tables.rank_rope(cfg, tables.fourier_rope(tables.branch_coords(vthw, na, nt),
                                                     ck.get("pre_adapter.rope.bands")), 0)
    tabs = gc.rank_tables(cfg, 0, br)
    inputs = dict(
        x_tok=np_f32(x_tok), temb4=np_bf16(temb4), x0g=np_bf16(x0g), txt_idx=tabs["txt_idx"], rope=np_f32(rope),
        seg=tabs["seg"], row_mod=tabs["row_mod"], ltab=gc.layer_table(cfg),
        emb_v=np_bf16(glue["emb_v"]), emb_vb=np_bf16(glue["emb_vb"]), emb_a=np_bf16(glue["emb_a"]),
        emb_ab=np_bf16(glue["emb_ab"]), mhc_phi=np_bf16(glue["mhc_phi"]), mhc_coef=np_f32(glue["mhc_coef"]),
        attn_gain=np_f32(glue["attn_gain"]), mlp_gain=np_f32(glue["mlp_gain"]), head_w=np_bf16(glue["head_w"]),
        attn_wqkv=np_bf16(attn["attn_wqkv"]), attn_wg=np_bf16(attn["attn_wg"]), attn_wo=np_bf16(attn["attn_wo"]),
        attn_qgain=np_f32(attn["attn_qgain"]), attn_kgain=np_f32(attn["attn_kgain"]),
        attn_sink=np_f32(attn["attn_sink"]), attn_shift=np_f32(attn["attn_shift"]),
        dmlp_wug=np_bf16(dmlp["dmlp_wug"]), dmlp_wd=np_bf16(dmlp["dmlp_wd"]), **moe_dummy)
    names = list(inspect.signature(magi2_giga_step.func).parameters)
    assert set(inputs) <= set(names), set(inputs) - set(names)
    root = HERE / "runs" / args.tag
    if args.reuse and (root / "neff" / "neff.json").exists():
        meta = json.load(open(root / "neff" / "neff.json"))
        neff, ins, outs = str(root / "neff" / "file.neff"), meta["inputs"], meta["outputs"]
        ifm = [sum([[n, str(root / "inputs" / f"{n}.npy")] for n in ins], [])]
    else:
        neff, ins, outs, meta = compile_neff(magi2_giga_step, dict(inputs, cfg_name="dev1", rolled=True,
                                                                   skip=args.skip), root / "neff")
        ifm = write_inputs([{n: inputs[n] for n in ins}], ins, root / "inputs")
    print("NEFF", json.dumps(meta), flush=True)
    if args.time:
        from neffrun import time_exec
        print("TIME", json.dumps(time_exec(neff, ifm, root / "time", cores=args.cores)), flush=True)
    nexec = 3
    res = capture(neff, ifm, root / "run", cores=args.cores, num_exec=nexec, profile_nth=nexec if args.profile else 0)
    print(f"capture rc {res['rc']} wall {res['wall_s']}s", flush=True)
    if res["rc"] != 0:
        print(res["tail"])
        return 1
    run = root / "run"
    v = np.asarray(load_outputs(run, meta, 0, 1, nexec)[0], dtype=np.float32)
    np.save(root / "v.npy", v)
    n = br.valid
    print(f"v: finite {np.isfinite(v[:n]).all()}  |v| max {np.abs(v[:n]).max():.3e}  pad max "
          f"{np.abs(v[n:]).max():.1e}  video cols 48.. max {np.abs(v[:br.video, 48:]).max():.1e}", flush=True)
    if args.profile:
        ntffs = sorted(run.glob("*.ntff"))
        print("ntff", [p.name for p in ntffs])
        sm = summary(neff, str(ntffs[-1])) if ntffs else None
        if sm:
            json.dump(sm, open(root / "summary.json", "w"), indent=1)
            keys = [k for k in sm if any(s in k for s in ("total_time", "active_time_percent", "engine_active_time",
                                                           "hbm_read", "hbm_write", "mfu", "pe_", "instruction_count"))]
            print(json.dumps({k: sm[k] for k in sorted(keys)}, indent=0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
