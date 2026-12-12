# trn2.48xlarge native image acceptance

Date: 2026-12-10. Host: `i-020208463571f65bd`, `trn2.48xlarge`, us-east-2, 16 Trainium2 devices, 4 logical cores and 96 GB each, LNC 2. Image: `049956871663.dkr.ecr.us-east-2.amazonaws.com/difflet-neuron:trn-sdk2.33.1`. Login: `ubuntu@13.185.182.52`.

One chip is 4 logical cores. Cores `0-3` are device 0, `4-7` device 1, `8-15` devices 2 and 3. Every container mapped all `/dev/neuron*`. `DIFFLET_BACKEND=neuron` is already set in the image. `serve` does not take `--backend`.

Image chat completions return a Base64 data URL (`data:image/png;base64,...`) when S3 is not configured. The CLI writes a PNG or MP4 on disk.

## Single chip

### FLUX CLI

Cores `0-3`, `--tp-degree 4`, 1024×1024, 28 steps.

```bash
export HF_TOKEN=...
mkdir -p /home/ubuntu/difflet-cache
IMG=049956871663.dkr.ecr.us-east-2.amazonaws.com/difflet-neuron:trn-sdk2.33.1
DEVICES=$(ls /dev/neuron[0-9]* | sed 's/^/--device=/')

docker run --rm $DEVICES -e NEURON_RT_VISIBLE_CORES=0-3 -e HF_TOKEN \
  -v /home/ubuntu/difflet-cache:/root/.cache \
  $IMG run --model-id black-forest-labs/FLUX.1-dev --tp-degree 4 \
  --height 1024 --width 1024 \
  --prompt "a small red sailboat on a calm blue lake" \
  --output /root/.cache/sailboat.png
```

Result: `sailboat.png`, 1024×1024 PNG, 826 KB. Request 15.99 s. Step median 262.1 ms.

The same shape on cores `8-11` (still one chip, `--tp-degree 4`) wrote `lighthouse.png`, 1024×1024, 1.4 MB. Request 10.01 s. Step median 261.7 ms.

### FLUX serve

Same cores `0-3`. The server was still running after the checks below.

```bash
docker run --rm $DEVICES -e NEURON_RT_VISIBLE_CORES=0-3 -e HF_TOKEN \
  -v /home/ubuntu/difflet-cache:/root/.cache -p 8091:8091 \
  $IMG serve --model-id black-forest-labs/FLUX.1-dev --tp-degree 4 \
  --height 1024 --width 1024 --port 8091
```

Log: `Flux generation smoke passed`, then `Uvicorn running on http://0.0.0.0:8091`. `GET /ready` returned `{"status":"ready","model":"black-forest-labs/FLUX.1-dev"}`.

```bash
curl -sS http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"black-forest-labs/FLUX.1-dev","messages":[{"role":"user","content":"a cat sitting on a red boat"}]}' \
  | python3 -c 'import sys,json,base64; u=json.load(sys.stdin)["choices"][0]["message"]["content"][0]["image_url"]["url"]; open("/home/ubuntu/difflet-cache/serve-cat.png","wb").write(base64.b64decode(u.split(",",1)[1]))'
```

Result: `serve-cat.png`, 1024×1024 PNG, 1.1 MB. The URL in the JSON was a Base64 data URL. The call returned in about 12 s.

### Wan 2.1 CLI

Cores `4-7`, `--tp-degree 4`, 480×832, 9 frames, 20 steps.

```bash
docker run --rm $DEVICES -e NEURON_RT_VISIBLE_CORES=4-7 -e HF_TOKEN \
  -v /home/ubuntu/difflet-cache:/root/.cache \
  $IMG run --model-id Wan-AI/Wan2.1-T2V-14B-Diffusers --tp-degree 4 \
  --height 480 --width 832 --num-frames 9 --steps 20 \
  --prompt "a red sailboat moving slowly across a calm blue lake" \
  --output /root/.cache/wan21.mp4
```

Result: `wan21.mp4`, 54 KB. H.264, 832×480, 9 frames, 0.56 s, 16 fps. Request 14.93 s. Step median 532.1 ms. A decoded frame shows a red boat on water.

## Two chips on the same trn2.48xlarge

Cores `8-15` are devices 2 and 3. `--tp-degree 8`.

### FLUX

```bash
docker run --rm $DEVICES -e NEURON_RT_VISIBLE_CORES=8-15 -e HF_TOKEN \
  -v /home/ubuntu/difflet-cache:/root/.cache \
  $IMG run --model-id black-forest-labs/FLUX.1-dev --tp-degree 8 \
  --height 1024 --width 1024 \
  --prompt "a white lighthouse on a rocky coast at dusk" \
  --output /root/.cache/lighthouse-tp8.png
```

Result: `lighthouse-tp8.png`, 1024×1024 PNG, 1.3 MB. Request 6.46 s. Step median 181.4 ms.

### Wan 2.1

```bash
docker run --rm $DEVICES -e NEURON_RT_VISIBLE_CORES=8-15 -e HF_TOKEN \
  -v /home/ubuntu/difflet-cache:/root/.cache \
  $IMG run --model-id Wan-AI/Wan2.1-T2V-14B-Diffusers --tp-degree 8 \
  --height 480 --width 832 --num-frames 9 --steps 20 \
  --prompt "a red sailboat moving slowly across a calm blue lake" \
  --output /root/.cache/wan21-tp8.mp4
```

Result: `wan21-tp8.mp4`, 54 KB. H.264, 832×480, 9 frames, 0.56 s, 16 fps. Request 10.93 s. Step median 380.9 ms.

## Video serve

A later boot of the same account, hostname `ip-172-31-9-27`, public `3.145.49.219`. The disk was empty, so this section is a cold start.

This account cannot pull the Marketplace tag. `docker pull 709825985650.dkr.ecr.us-east-1.amazonaws.com/yotta-labs/difflet:0.0.2` returned `You are not entitled to pull this AWS Marketplace product image`. The bytes are the image pushed as that tag: pulled `049956871663.dkr.ecr.us-east-2.amazonaws.com/difflet-neuron:trn-sdk2.33.1`, digest `sha256:139276c26fcadc54633d51e44f3fc15c17618bfc989046b301f88486d35c47b8`.

Cores `0-3`, `--tp-degree 4`, 480×832, 9 frames. No `HF_TOKEN`. The weight download completed without one.

```bash
IMG=049956871663.dkr.ecr.us-east-2.amazonaws.com/difflet-neuron:trn-sdk2.33.1
DEVICES=$(ls /dev/neuron[0-9]* | sed 's/^/--device=/')
mkdir -p /home/ubuntu/difflet-cache

docker run --rm $DEVICES -e NEURON_RT_VISIBLE_CORES=0-3 \
  -v /home/ubuntu/difflet-cache:/root/.cache -p 8091:8091 \
  $IMG serve --model-id Wan-AI/Wan2.1-T2V-14B-Diffusers --tp-degree 4 \
  --height 480 --width 832 --num-frames 9 --port 8091
```

Log: `Wan generation smoke passed`, then `Uvicorn running on http://0.0.0.0:8091`. `GET /ready` returned `{"status":"ready","model":"Wan-AI/Wan2.1-T2V-14B-Diffusers"}`. Startup spent about eight minutes in `loading` after the weights were on disk, including writing the sharded transformer (about 7 GB per rank).

```bash
curl -sS -D wan21-serve.headers -o /home/ubuntu/difflet-cache/wan21-serve.mp4 \
  http://127.0.0.1:8091/v1/videos/sync \
  -F 'model=Wan-AI/Wan2.1-T2V-14B-Diffusers' \
  -F 'prompt=a red sailboat moving slowly across a calm blue lake' \
  -F 'num_inference_steps=20' \
  -F 'height=480' -F 'width=832' -F 'num_frames=9'
```

Result: HTTP 200, `content-type: video/mp4`, `wan21-serve.mp4` 72 KB. H.264, 832×480, 0.56 s, 16 fps. Response header `X-Inference-Time-S: 29.126654`. The serve log records `engine.run_start` at 09:00:24 and `worker_process_generation_ok` at 09:00:53. It does not print the CLI's `[wan] request:` line, so there is no step median for this call. The 29.13 s covers the whole video job after the pipeline was resident, including decode and writing the MP4. The CLI line above (14.93 s, step median 532.1 ms) is the denoise timer on the earlier host, not this header.

## Serve concurrency

One `difflet serve` process runs one generation at a time. `ResidentWorkerServingEngine` requires `max_running_requests=1` and holds a run lock across the resident pipeline. The default queue is 8 (`max_queued_requests`), so the heartbeat `capacity=9` is 1 running plus 8 waiting, not 9 generations on the chip together. A second request waits. HTTP 429 `queue_full` starts at the 10th request that has not finished.

Parallel generations need separate `serve` processes, each with its own `NEURON_RT_VISIBLE_CORES` and port. On this host that is how the 16 chips are filled: up to 16 servers at `--tp-degree 4`, or 8 servers at `--tp-degree 8`. Two servers must not be given the same cores. This run kept a single FLUX server on cores `0-3` and did not start a second one.

## Performance against the older trn2.3xlarge record

The older numbers are the Trainium AOT backend on `trn2.3xlarge`, 2026-06-30, in `benchmark/trn2/`. Same shapes: FLUX 1024×1024, 28 steps; Wan 2.1 480×832×9, 20 steps. They are not the same stack as this image (AOT, torch 2.9, neuronx-cc 2.26 versus this native image). The step time is the comparable column. The old end-to-end time includes a cold or warm weight load; the times below are the resident request after weights were already loaded.

| Run | Step median | Request after load | Source |
|---|---|---|---|
| FLUX tp4, AOT, trn2.3xlarge | 267.6 ms | warm e2e 35.3 s, of which weight load 18 s | `benchmark/trn2/flux_1_dev.md`, summary in `benchmark/trn2/RESULTS.md` |
| FLUX tp4, this image, one chip | 262.1 ms, then 261.7 ms | 15.99 s, then 10.01 s | this run |
| FLUX tp8, this image, two chips | 181.4 ms | 6.46 s | this run |
| Wan 2.1 tp4, AOT, trn2.3xlarge | 554.8 ms | warm e2e 56.4 s, of which weight load 28 s | `benchmark/trn2/wan_2_1.md` |
| Wan 2.1 tp4, this image, one chip | 532.1 ms | 14.93 s | this run, CLI |
| Wan 2.1 tp4, this image, video serve | not printed | `X-Inference-Time-S` 29.13 s | this run, `POST /v1/videos/sync` after `/ready` |
| Wan 2.1 tp8, this image, two chips | 380.9 ms | 10.93 s | this run, CLI |

Native neuron measurements for other models are under `docs/verification/` (`neuron-backend-results.md`, `qwen-image-neuron-evidence.md`, `hunyuan-video-neuron-evidence.md`). Those hosts are `trn2.3xlarge`. This file is the first record for this container image on `trn2.48xlarge`.

## Not in this run

Wan 2.2, HunyuanVideo, and LTX-2 were not run. `--quant mxfp8` was not used. No single job used all 16 devices, and no second `serve` was started beside the one on cores `0-3`. The video server on the later boot is the only `serve` that ran there. Qwen-Image was not run on this trn2 host. It was run later on a trn3, in the section below.

## trn3.48xlarge, Marketplace tag 0.0.3

Date: 2026-12-10. Host: `i-06ed55f4b8022521d`, hostname `ip-172-31-48-247`, public `75.3.178.211`, `trn3.48xlarge`, 16 Trainium3 devices, 4 logical cores and 144 GB each, LNC 2. Image: `709825985650.dkr.ecr.us-east-1.amazonaws.com/yotta-labs/difflet:0.0.3`, digest `sha256:9451dbd650d3f5ad932abda244011e23d8c549c4976db463f640e2b904a82569`. This tag is the `0.0.2` image (`sha256:139276c26fcadc54633d51e44f3fc15c17618bfc989046b301f88486d35c47b8`) plus a new command: with no extra arguments the container runs Qwen-Image `serve` on cores `0-3`. These runs passed `run` or `serve` as the container command, which replaces that default.

Weights were already on the host at `/mnt/nvme/hub` (Qwen-Image about 54 GB, Wan 2.1 about 75 GB). Containers used `HF_HUB_CACHE=/hf-hub`, `HF_HUB_OFFLINE=1`, and no `HF_TOKEN`. Compile output went to a new directory, `/mnt/nvme/difflet-market-003`, not into the existing caches. Every container mapped all `/dev/neuron*`. Qwen used cores `0-3` and Wan used cores `4-7`, at the same time. Both `serve` processes were stopped after the requests below. Outputs and logs are in `/mnt/nvme/difflet-market-003/out`.

```bash
IMG=709825985650.dkr.ecr.us-east-1.amazonaws.com/yotta-labs/difflet:0.0.3
DEVICES=$(ls /dev/neuron[0-9]* | sed 's/^/--device=/')
mkdir -p /mnt/nvme/difflet-market-003/qwen /mnt/nvme/difflet-market-003/wan /mnt/nvme/difflet-market-003/out
```

### Qwen-Image CLI

Cores `0-3`, `--tp-degree 4`, 1024×1024. `--steps` was not passed. On this neuron path the CLI uses 4 steps in that case. The log's `n=3` is the number of gaps between 4 step marks.

```bash
docker run --rm $DEVICES -e NEURON_RT_VISIBLE_CORES=0-3 \
  -e HF_HUB_CACHE=/hf-hub -e HF_HUB_OFFLINE=1 -e DIFFLET_COMPILE_CACHE=/cache \
  -v /mnt/nvme/hub:/hf-hub \
  -v /mnt/nvme/difflet-market-003/qwen:/cache \
  -v /mnt/nvme/difflet-market-003/out:/out \
  $IMG run --model-id Qwen/Qwen-Image --tp-degree 4 \
  --height 1024 --width 1024 \
  --prompt "a small red sailboat on a calm blue lake" \
  --output /out/qwen-sailboat.png
```

Result: `qwen-sailboat.png`, 1024×1024 PNG, 1,136,235 bytes. Request 1.49 s. Step median 294.7 ms. Exit 0.

### Qwen-Image serve

Same cores and the same compile cache. `GET /ready` returned `{"status":"ready","model":"Qwen/Qwen-Image"}` after `Qwen-Image generation smoke passed` and `Uvicorn running on http://0.0.0.0:8091`.

```bash
docker run --rm $DEVICES -e NEURON_RT_VISIBLE_CORES=0-3 \
  -e HF_HUB_CACHE=/hf-hub -e HF_HUB_OFFLINE=1 -e DIFFLET_COMPILE_CACHE=/cache \
  -v /mnt/nvme/hub:/hf-hub \
  -v /mnt/nvme/difflet-market-003/qwen:/cache \
  -p 8091:8091 \
  $IMG serve --model-id Qwen/Qwen-Image --tp-degree 4 \
  --height 1024 --width 1024 --port 8091 --worker-restart-timeout 3600
```

The request body did not set steps, guidance, or seed. The server logged `steps=50 guidance=4.0 seed=42`.

```bash
curl -sS http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen-Image","messages":[{"role":"user","content":"a cat sitting on a red boat"}]}'
```

Result: HTTP 200. The JSON content was a Base64 PNG data URL. `qwen-serve-cat.png`, 1024×1024, 944,252 bytes. `engine.run_start` 12:02:43.845, `worker_process_generation_ok` 12:03:02.247, log `total_ms=18405.86`. The serve log does not print the CLI step-median line. This 18.41 s is 50 steps. The CLI 1.49 s above is 4 steps, so the two times are not the same workload.

### Wan 2.1 CLI

Cores `4-7`, `--tp-degree 4`, 480×832, 9 frames, 20 steps. Same prompt as the trn2 section.

```bash
docker run --rm $DEVICES -e NEURON_RT_VISIBLE_CORES=4-7 \
  -e HF_HUB_CACHE=/hf-hub -e HF_HUB_OFFLINE=1 -e DIFFLET_COMPILE_CACHE=/cache \
  -v /mnt/nvme/hub:/hf-hub \
  -v /mnt/nvme/difflet-market-003/wan:/cache \
  -v /mnt/nvme/difflet-market-003/out:/out \
  $IMG run --model-id Wan-AI/Wan2.1-T2V-14B-Diffusers --tp-degree 4 \
  --height 480 --width 832 --num-frames 9 --steps 20 \
  --prompt "a red sailboat moving slowly across a calm blue lake" \
  --output /out/wan21.mp4
```

Result: `wan21.mp4`, 55,059 bytes. H.264, 832×480, 9 frames, 0.56 s. Request 12.84 s. Step median 428.2 ms. Exit 0.

### Wan 2.1 serve

Same cores `4-7`, port 8092, same compile cache. `GET /ready` returned `{"status":"ready","model":"Wan-AI/Wan2.1-T2V-14B-Diffusers"}` after `Wan generation smoke passed`.

```bash
docker run --rm $DEVICES -e NEURON_RT_VISIBLE_CORES=4-7 \
  -e HF_HUB_CACHE=/hf-hub -e HF_HUB_OFFLINE=1 -e DIFFLET_COMPILE_CACHE=/cache \
  -v /mnt/nvme/hub:/hf-hub \
  -v /mnt/nvme/difflet-market-003/wan:/cache \
  -p 8092:8092 \
  $IMG serve --model-id Wan-AI/Wan2.1-T2V-14B-Diffusers --tp-degree 4 \
  --height 480 --width 832 --num-frames 9 --port 8092 --worker-restart-timeout 3600

curl -D wan21-serve.headers -o wan21-serve.mp4 \
  http://127.0.0.1:8092/v1/videos/sync \
  -F 'model=Wan-AI/Wan2.1-T2V-14B-Diffusers' \
  -F 'prompt=a red sailboat moving slowly across a calm blue lake' \
  -F 'num_inference_steps=20' \
  -F 'height=480' -F 'width=832' -F 'num_frames=9'
```

Result: HTTP 200, `content-type: video/mp4`, `X-Inference-Time-S: 24.693588`. `wan21-serve.mp4`, 72,575 bytes. H.264, 832×480, 9 frames, 0.56 s. `engine.run_start` 12:05:59.272, `worker_process_generation_ok` 12:06:23.896. As on trn2, this header is the whole video job after the pipeline was resident, including decode and writing the MP4. The CLI 12.84 s / 428.2 ms is the denoise timer.

| Run | Step median | Request after load | Source |
|---|---|---|---|
| Qwen-Image tp4, 4 steps, CLI | 294.7 ms | 1.49 s | this trn3 run |
| Qwen-Image tp4, 50 steps, serve | not printed | 18.41 s | this trn3 run, `POST /v1/chat/completions` after `/ready` |
| Wan 2.1 tp4, 20 steps, CLI | 428.2 ms | 12.84 s | this trn3 run |
| Wan 2.1 tp4, 20 steps, video serve | not printed | `X-Inference-Time-S` 24.69 s | this trn3 run, `POST /v1/videos/sync` after `/ready` |
