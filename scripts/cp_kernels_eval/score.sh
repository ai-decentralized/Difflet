#!/usr/bin/env bash
# CP-kernel eval 2026-12-05: score one cell's request 2 against the CPU fp32 reference, the way
# the 11-18 / 11-22 evaluations did (their scores/A_vs_fp32.json and scripts/fp32_ref/score.py):
# main's scripts/compare_difflet_runs.py on
#   decoded output  <ref>/out.png | out.mp4   vs  request 2's png | mp4 (mp4 against mp4: lossy on
#                   both sides, not comparable with a lossless-frames number)
#   final latents   <ref>/latents.pt          vs  <W>/work*/worker_0/latents_req0001.pt
# <ref> = REFS/<model>/<shape>/; env REFS, default /mnt/nvme/difflet-sage-bench/refs (the S3
# cpu-fp32-ref copies); env PY as cellx.sh.
# Request 2's output is line 2 of <W>/requests.jsonl (without it <W>/warm_2.<ext>).
#
# usage: score.sh <W> <model>     model: qwen_image flux wan21 wan22 hunyuan_video hunyuan_video_15
# Writes <W>/quality.json: psnr (frame mean), psnr_worst (worst frame; null for an image), ssim,
# latent_rel_l2, latent_cosine, the scorer's full result under "compare", and "problems" (the
# request's prompt / seed / steps differing from the reference's run.json). Exit 1 on a problem,
# 2 on bad arguments, 3 on a missing input. LPIPS is null: this venv has no lpips package.
# CPU only (minutes for a video); wrap in taskset to keep it off the lanes' CPU slices.
set -u
[ $# -eq 2 ] || { echo "usage: score.sh <W> <model>" >&2; exit 2; }
W=$1 MODEL=$2 EXT=mp4
REPO=$(realpath -- "$(dirname "$(realpath -- "${BASH_SOURCE[0]}")")/../..")  # the checkout this script is in
PY=${PY:-/opt/aws_neuronx_venv_torch_neuronx_2_14_0/bin/python}
case $MODEL in
  qwen_image) REF=qwen_image/1024x1024_50step_seed42 EXT=png ;;
  flux) REF=flux/1024x1024_50step_seed42 EXT=png ;;
  wan21) REF=wan21/480x832_81f_50step_seed42_long ;;
  wan22) REF=wan22/480x832_81f_40step_seed42_long ;;
  hunyuan_video) REF=hunyuan_video/544x960_129f_50step_seed42_cat_long ;;
  hunyuan_video_15) REF=hunyuan_video_15/480x848_121f_50step_seed42_long ;;
  *) echo "score.sh: unknown model $MODEL" >&2; exit 2 ;;
esac
REF=${REFS:-/mnt/nvme/difflet-sage-bench/refs}/$REF
LAT=("$W"/work*/worker_0/latents_req0001.pt)
[ ${#LAT[@]} -eq 1 ] && [ -f "${LAT[0]}" ] \
  || { echo "score.sh: not exactly one $W/work*/worker_0/latents_req0001.pt" >&2; exit 3; }
# the CPU-only switch: keeps torch from loading the neuron backend; -B: no .pyc into $REPO/scripts
TORCH_DEVICE_BACKEND_AUTOLOAD=0 exec nice -n 19 "$PY" -I -B - "$W" "$MODEL" "$REF" "$EXT" "${LAT[0]}" "$REPO" <<'EOF'
import importlib.util, json, sys
from pathlib import Path

w, model, ref, ext, latents, repo = sys.argv[1:]
w, ref = Path(w), Path(ref)
lines = (w / "requests.jsonl").read_text().splitlines() if (w / "requests.jsonl").exists() else []
request = json.loads(lines[1]) if len(lines) == 2 else {"output": str(w / f"warm_2.{ext}")}
cand = Path(request["output"])
for p in (cand, ref / f"out.{ext}", ref / "latents.pt", ref / "run.json"):
    if not p.exists():
        print(f"score.sh: missing {p}", file=sys.stderr)
        sys.exit(3)
settings = json.loads((ref / "run.json").read_text())["settings"]
problems = [f"{k}: request {request[k]!r}, reference {settings[k]!r}" for k in ("prompt", "seed", "steps")
            if k in request and k in settings and request[k] != settings[k]]
spec = importlib.util.spec_from_file_location("cdr", Path(repo) / "scripts/compare_difflet_runs.py")
cdr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cdr)
res = cdr.compare_runs(ref / "latents.pt", Path(latents), ref / f"out.{ext}", cand)
decoded, lat = res.get("image") or res["video"], res["latents"]
out = {"model": model, "psnr": decoded["psnr"], "psnr_worst": decoded.get("psnr_worst"),
       "ssim": decoded["ssim"], "latent_rel_l2": lat["rel_l2"], "latent_cosine": lat["cosine"],
       "method": f"compare_difflet_runs.py: fp32 out.{ext} vs request 2's {ext}; fp32 latents.pt vs latents_req0001.pt",
       "problems": problems, "compare": res}
(w / "quality.json").write_text(json.dumps(out, indent=1) + "\n")
print({k: v for k, v in out.items() if k != "compare"})
sys.exit(1 if problems else 0)
EOF
