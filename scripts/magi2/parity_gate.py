"""Golden parity of the full giga kernel on 32 ranks (the real path: host wrapper Magi2GigaDiT, attention block,
MoE block with EP over 32 ranks, dense stand-in, glue) vs the reference goldens (make_golden.py: 272p-class case,
latent 4 x 16 x 28 = 1792 video + 32 audio + 40 / 29 text rows, t = 992).

32 ranks = cfg 2 x cp 16, S = 128 rows per rank (2048 per branch). ``--layers L`` runs checkpoint layers 0..L-1
(L = 40: the whole model) and compares the residual X after layer L-1 with golden/{bf16,fp32}/layers/{L-1}.pt;
with L = 40 also v with golden output["output"]. Host-table checks first (rope and time embedding vs the golden's).

  scripts/magi2/run32.sh LOG scripts/magi2/parity_gate.py --layers 3
"""
from __future__ import annotations

import os
import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

WORK = Path(os.environ.get("MAGI2_WORK", "magi2_work"))  # goldens, runs, logs (MAGI2_WORK)
GOLD = WORK / "golden" / "bf16"
GOLD32 = WORK / "golden" / "fp32"
OUT = WORK / "runs" / "parity_gate"


@dataclass(frozen=True)
class Layout:
    video: int
    audio: int
    text: int
    rows: int = 128
    cp: int = 16


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--checkpoint", default=os.environ.get("MAGI2_CHECKPOINT", "MAGI-2-preview"))
    args = ap.parse_args()
    L = args.layers

    from difflet.backends.neuron.ops_impl import parallel_mesh
    from difflet.backends.neuron.ops_impl.magi2 import giga_cfg as gc
    from difflet.backends.neuron.ops_impl.magi2 import tables
    from difflet.backends.neuron.ops_impl.magi2.dit import FULL_DENSE, Magi2GigaDiT
    from difflet.backends.neuron.ops_impl.magi2.giga import register_cfg
    from difflet.backends.registry import get_backend
    from difflet.pipeline.parallel_config import DiffletParallelConfig

    parallel = DiffletParallelConfig(cp_degree=16, cfg_parallel_enabled=True)
    get_backend("neuron").prepare_runtime(parallel)
    parallel_mesh.init_parallel_mesh(parallel.mesh_spec)
    import torch.distributed as dist

    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 32, world
    b, c = rank // 16, rank % 16
    device = torch.device("neuron")

    layers = list(range(L))
    cfg = gc.Magi2GigaCfg(S=128, n_layers=L, dense_layers=tuple(i for i, l in enumerate(layers) if l in FULL_DENSE),
                          ranks=32, cp=16, text_max=128)
    name = f"gold32_L{L}"
    register_cfg(name, cfg)

    inp = torch.load(GOLD / "inputs.pt")
    pre = torch.load(GOLD / "pre.pt")
    a = inp["args"]
    vthw = (a["frames"], a["height"] // 16, a["width"] // 16)
    nv, na = vthw[0] * vthw[1] * vthw[2], a["audio"]
    ntext = (a["txt_cond"], a["txt_uncond"])[b]
    cu = inp["cu_seqlens"].tolist()
    br = gc.BranchLayout(nv, na, ntext)
    assert cu[b + 1] - cu[b] == br.valid
    t_norm = torch.tensor([float(inp["t"]) / 1000.0], dtype=torch.float32)
    S, off = cfg.S, cu[b]
    lo, hi = c * S, min((c + 1) * S, br.valid)
    n = max(hi - lo, 0)
    gidx = torch.arange(lo, lo + S)

    # host-table checks (this rank's rows)
    checks = {}
    from difflet.backends.neuron.ops_impl.magi2.pack import Ckpt
    ck = Ckpt(str(Path(args.checkpoint) / "preview"))
    rope_all = tables.fourier_rope(tables.branch_coords(vthw, na, ntext), ck.get("pre_adapter.rope.bands").float())
    if n:
        checks["rope_maxabs"] = float((rope_all[lo:hi] - pre["rope"][off + lo:off + hi]).abs().max())
        temb = tables.time_table(t_norm)[0].float()                        # [4, 64]: video, audio, text, pad
        mod = torch.where(gidx[:n] < nv, 0, torch.where(gidx[:n] < nv + na, 1, 2))
        checks["temb_maxabs"] = float((temb[mod] - inp["time_token_sequence"][off + lo:off + hi].bfloat16().float())
                                      .abs().max())

    t0 = time.perf_counter()
    dit = Magi2GigaDiT(args.checkpoint, cfg_name=name, device="neuron", video_thw=vthw, n_audio=na,
                       timesteps=t_norm, layers=layers, debug_x=True)
    dit.load(rank)
    torch.neuron.synchronize()
    t_load = time.perf_counter() - t0
    ctx = (inp["txt_feat"] if b == 0 else inp["null_txt_feat"]).to(torch.bfloat16)
    dit.prepare(ctx.to(device), Layout(video=nv, audio=na, text=ntext), rank)
    x = torch.zeros(S, 64)
    if n:
        xs = inp["token_sequence"][off + lo:off + hi, :64].float()
        x[:n] = torch.where(gidx[:n, None] < nv + na, xs, torch.zeros(()))
    t0 = time.perf_counter()
    with torch.no_grad():
        v, X = dit(x.to(device), torch.tensor(t_norm[0].item(), device=device), 0)
        torch.neuron.synchronize()
    t_first = time.perf_counter() - t0
    with torch.no_grad():
        t0 = time.perf_counter()
        v, X = dit(x.to(device), torch.tensor(t_norm[0].item(), device=device), 0)
        torch.neuron.synchronize()
        t_step = time.perf_counter() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"L{L}_r{rank}.npz", v=v.cpu().float().numpy(), X=X.cpu().float().numpy(), n=n, lo=lo, b=b)
    json.dump(checks, open(OUT / f"L{L}_r{rank}.json", "w"))
    dist.barrier()
    if rank != 0:
        return 0

    gold = torch.load(GOLD / "layers" / f"{L - 1:02d}.pt").float()
    gold32 = torch.load(GOLD32 / "layers" / f"{L - 1:02d}.pt").float()
    out_g = torch.load(GOLD / "output.pt")["output"].float() if L == 40 else None
    out_g32 = torch.load(GOLD32 / "output.pt")["output"].float() if L == 40 else None
    Xk = torch.zeros_like(gold)
    vk = torch.zeros(gold.shape[0], 64)
    pad_max = 0.0
    hchk = {"rope_maxabs": 0.0, "temb_maxabs": 0.0}
    for r in range(32):
        d = np.load(OUT / f"L{L}_r{r}.npz")
        rr, nn, lo_r, b_r = r, int(d["n"]), int(d["lo"]), int(d["b"])
        if nn:
            Xk[cu[b_r] + lo_r:cu[b_r] + lo_r + nn] = torch.from_numpy(d["X"][:nn])
            vk[cu[b_r] + lo_r:cu[b_r] + lo_r + nn] = torch.from_numpy(d["v"][:nn])
        pad_max = max(pad_max, float(np.abs(d["X"][nn:]).max()) if nn < 128 else 0.0)
        for k2, v2 in json.load(open(OUT / f"L{L}_r{r}.json")).items():
            hchk[k2] = max(hchk[k2], v2)
    mm = inp["modality_mapping"]
    res = {"layers": L, "load_s": round(t_load, 1), "first_call_s": round(t_first, 1), "step_s": round(t_step, 4),
           **{k2: float(f"{v2:.3e}") for k2, v2 in hchk.items()},
           "X_rel_vs_bf16_golden": rel(Xk, gold), "X_rel_vs_fp32_golden": rel(Xk, gold32),
           "bf16_golden_rel_vs_fp32": rel(gold, gold32), "X_pad_rows_max": pad_max}
    for m, nm in enumerate(("video", "audio", "text")):
        sel = mm == m
        if sel.any():
            res[f"X_{nm}_kernel_vs_fp32"] = rel(Xk[sel], gold32[sel])
            res[f"X_{nm}_bf16golden_vs_fp32"] = rel(gold[sel], gold32[sel])
    if out_g is not None:
        for m, nm, cols in ((0, "video", 48), (1, "audio", 64)):
            sel = mm == m
            res[f"v_{nm}_kernel_vs_fp32"] = rel(vk[sel, :cols], out_g32[sel, :cols])
            res[f"v_{nm}_bf16golden_vs_fp32"] = rel(out_g[sel, :cols], out_g32[sel, :cols])
            res[f"v_{nm}_kernel_vs_bf16golden"] = rel(vk[sel, :cols], out_g[sel, :cols])
    print("GOLD32 " + json.dumps({k2: (round(v2, 6) if isinstance(v2, float) else v2) for k2, v2 in res.items()}),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
