# Difflet on Amazon ECS

Image: `709825985650.dkr.ecr.us-east-1.amazonaws.com/yotta-labs/difflet:0.0.3`

The examples run one `difflet serve` process with Wan 2.1 text-to-video on one chip of a
`trn2.48xlarge` or `trn3.48xlarge`. Fargate has no Neuron devices and cannot run Difflet.
The EKS manifest is `deploy/eks/eks-difflet.yaml`.

Files in this directory:

- `ecs-task-definition.json`: Amazon ECS task definition for `difflet serve`. The process keeps running.
- `ecs-task-definition-serve-s3.json`: `difflet serve` for `Qwen/Qwen-Image`, plus `DIFFLET_S3_BUCKET` and a task role. Create the bucket in the account that runs the task, then replace `YOUR_BUCKET_NAME` and `YOUR_ACCOUNT_ID`.
- `ecs-task-definition-run.json`: Amazon ECS task definition for `difflet run`. The process exits after it writes the video.
- `usage-instructions.txt`: combined ECS and EKS text for the Marketplace form.
- `usage-instructions-ecs.txt`: ECS-only Marketplace usage instructions. The EKS-only text is `deploy/eks/usage-instructions-eks.txt`.

## Before you deploy

- **Subscribe** to the product in the AWS account that runs the cluster. Amazon ECS pulls the image
  with the container instance role (`ecsInstanceRole` with `AmazonEC2ContainerServiceforEC2Role`).
- **Instance**: `trn2.48xlarge` or `trn3.48xlarge` with the Neuron driver. Use the Amazon ECS-optimized Amazon Linux
  2023 Neuron AMI. Its ID is in the SSM parameter
  `/aws/service/ecs/optimized-ami/amazon-linux-2023/neuron/recommended/image_id`.
  - Root volume: at least 500 GiB. The image and the model weights are stored on it.
  - Service quota: "Running On-Demand Trn instances" must allow 192 vCPUs for one 48xlarge. Spot uses the Spot vCPU quota.
- **Internet access** to `huggingface.co`. On first start the container downloads the model weights
  from Hugging Face. The example model needs no token. Gated models, for example
  `black-forest-labs/FLUX.1-dev`, need `HF_TOKEN` from an account that accepted the model's license.

## How the container runs

- The entrypoint is `difflet`. With no extra arguments the container serves `Qwen/Qwen-Image` on port 8091 and stays up. Any arguments replace that command. Amazon ECS appends `command` to the entrypoint. On EKS, put the same flags in `args`.
- Map every `/dev/neuron*` device of the instance into the container, not a subset.
- `NEURON_RT_VISIBLE_CORES` selects the cores for the process. One Trainium2 or Trainium3 chip is 4 cores, so
  `0-3` is the first chip, used with `--tp-degree 4`. The image sets this to `0-3`.
- Mount a volume at `/root/.cache`. The weights are cached there, so later starts skip the download.
- Port 8091 opens only after the weights are downloaded and loaded. The first start can take
  20 minutes or more. The log then prints `Uvicorn running on http://0.0.0.0:8091`. After that
  `GET /health` and `GET /ready` return 200. Do not put a short HTTP health check on the first start.

## Amazon ECS

1. Create a cluster:

   ```bash
   aws ecs create-cluster --cluster-name difflet
   ```

2. Launch a `trn2.48xlarge` or `trn3.48xlarge` with the ECS Neuron AMI, the `ecsInstanceRole` instance profile, a
   500 GiB root volume, and this user data:

   ```bash
   #!/bin/bash
   echo ECS_CLUSTER=difflet >> /etc/ecs/ecs.config
   ```

3. Register the task definition as it is and run it:

   ```bash
   aws ecs register-task-definition --cli-input-json file://ecs-task-definition.json
   aws ecs run-task --cluster difflet --launch-type EC2 --task-definition difflet-wan21-serve
   aws ecs register-task-definition --cli-input-json file://ecs-task-definition-run.json
   aws ecs run-task --cluster difflet --launch-type EC2 --task-definition difflet-wan21-run
   ```

4. On the container instance, follow the log until `Uvicorn running on http://0.0.0.0:8091`. The
   task maps port 8091 on the instance.

   ```bash
   sudo docker logs -f $(sudo docker ps -q --filter label=com.amazonaws.ecs.container-name=difflet)
   ```

To run it as an ECS service behind a load balancer, set `healthCheckGracePeriodSeconds` to 3600 so
the first start is not replaced.

Optional, logs in CloudWatch: create the log group with
`aws logs create-log-group --log-group-name /ecs/difflet`, and add this to the container definition
(replace `<REGION>`). The container instance role already allows writing log streams.

```json
"logConfiguration": {
  "logDriver": "awslogs",
  "options": {
    "awslogs-group": "/ecs/difflet",
    "awslogs-region": "<REGION>",
    "awslogs-stream-prefix": "difflet"
  }
}
```

## Check that it works

```bash
curl -s http://127.0.0.1:8091/ready
# {"status":"ready","model":"Wan-AI/Wan2.1-T2V-14B-Diffusers"}

curl -sS -o out.mp4 http://127.0.0.1:8091/v1/videos/sync \
  -F model=Wan-AI/Wan2.1-T2V-14B-Diffusers \
  -F 'prompt=a red sailboat moving slowly across a calm blue lake' \
  -F num_inference_steps=20 -F height=480 -F width=832 -F num_frames=9
```

The response is an MP4 file, 832×480, 9 frames.

- `GET /health`: the server process is up and its worker is healthy.
- `GET /ready`: the model is loaded and requests are accepted.
- Logs: `sudo docker logs` on the container instance.

## Security and data

- **API key**: set `DIFFLET_API_KEY` to require a Bearer key on the `/v1` endpoints. Without it the
  API has no authentication. `/health` and `/ready` never need the key.
- **Secrets**: pass `HF_TOKEN` and `DIFFLET_API_KEY` from AWS Secrets Manager, not as plain text.
  Use the container's `secrets` field; it needs a task execution role
  (`executionRoleArn`) that can read the secret.
- **TLS**: port 8091 is plain HTTP. Keep it inside the VPC, or put it behind a load balancer that
  terminates TLS.
- **S3 output**: set `DIFFLET_S3_BUCKET` and `DIFFLET_S3_REGION`, and give the ECS task role access
  to the bucket. Do not pass AWS access keys to the container. `ecs-task-definition-serve-s3.json`
  is that optional path. A bucket is not required for the serve or run task definitions.
- **Stored data**: model weights are cached under `/root/.cache`, that is the mounted volume.

## Other models and more servers

- Image models are served on `POST /v1/chat/completions`. Without S3 the image comes back as a
  Base64 data URL in `choices[0].message.content[0].image_url.url`.
- One `serve` process runs one generation at a time. To use more chips, start more processes, each
  with its own `NEURON_RT_VISIBLE_CORES` range and port.
