# ECS cluster run, 2026-12-10

Account `049956871663`, region `us-east-2`. All times below are UTC+8 on
2026-12-10. `AWS_REGION` overrides `AWS_DEFAULT_REGION`; an earlier lookup in
this shell used `us-west-2` and must not be reused.

This instance cannot be turned into an EKS node. It was launched from the ECS
Neuron AMI and is already registered to the ECS cluster. An EKS managed node
group launches a new instance from the EKS Neuron AMI. See the last section.

## Shut down at 21:37

Terminate was requested at 21:37:13 UTC+8. The instance then entered
`shutting-down`. The 500 GiB volume `vol-07385c398363797d1` is deleted with
the instance (`DeleteOnTermination`). Spot billing stops once the state is
`terminated`.

The ECS cluster was not deleted. An empty EC2-launch-type cluster has no
charge, and there is no stop action. These records stay:

| Resource | Value |
|---|---|
| Instance | `i-01ea6ea0a61fad06a`, name `difflet-ecs-test`, Spot, `trn2.48xlarge`, `us-east-2a`, public IP `3.17.162.97` |
| Spot request | `sir-gf4r2ffg`, ceiling `85.964`. Market price at launch `$8.5964` per hour in `us-east-2a` |
| Cluster | `difflet`, left ACTIVE with 0 instances, 0 tasks, 0 services |
| Container instance | `f0d9743fe20a4e02a5e15613ef78e738` |
| Task definitions | `difflet-wan21:1`, `difflet-wan21-serve:1`, `difflet-wan21-run:1`, `difflet-qwen-serve-s3:1` |
| Qwen task | `f50e8443842c41cd85c487a27ca6fb23`, stop requested with the instance |

SSH: `ssh -i ~/.ssh/minyu-trn3-ohio.pem -o IdentitiesOnly=yes ec2-user@3.17.162.97`.
The login user on this AMI is `ec2-user`. Port 8091 is not open on the security
group. From a laptop, use an SSH tunnel, or curl `127.0.0.1:8091` on the instance.

```bash
ssh -i ~/.ssh/minyu-trn3-ohio.pem -o IdentitiesOnly=yes -L 8091:127.0.0.1:8091 ec2-user@3.17.162.97
```

## Timeline

| Time | What happened |
|---|---|
| 20:33:54 | Security group `sg-06b5a7cc8919941b1` created (`difflet-ecs-test`, `vpc-02809ffea2feb4f73`) |
| 20:33:55 | Ingress tcp/22 from `137.131.44.219/32` only |
| 20:34:07 | IAM role `ecsInstanceRole` created, trust `ec2.amazonaws.com` |
| 20:34:09 | Instance profile `ecsInstanceRole` created |
| 20:34:13 | `run-instances` failed: `Invalid IAM Instance Profile`. The profile was too new. |
| 20:34:35 | Spot instance launched. `i-01ea6ea0a61fad06a`, `3.17.162.97` |
| 20:34:41 | `aws ec2 wait instance-running` started |
| 20:37:19 | ECS agent registered the container instance |
| 20:37:25 | `wait instance-running` returned |
| 20:38:38 | Task definition `difflet-wan21:1` registered. Image `difflet:0.0.3`, command `serve` Wan 2.1. This family name cannot be renamed. |
| 20:38:39 | Wan serve task `b28789ca33e84884af9a42f3f5593511` created |
| 20:40:22 | Wan serve container started (image pull finished) |
| 20:51:57 | Log: `Uvicorn running on http://0.0.0.0:8091`. `/ready` returned `Wan-AI/Wan2.1-T2V-14B-Diffusers`. Cold start from container start was about 11.5 minutes. |
| 20:52:16 | `POST /v1/videos/sync` HTTP 200, 129419 bytes, `X-Inference-Time-S: 29.158882` |
| 20:59:46 | Wan serve task stopped. Reason `serve test finished`, exit 0. Stop was requested at 20:59:40. |
| 20:59:42 | Task definition `difflet-wan21-run:1` registered |
| 20:59:53 | Wan `difflet run` task `ab110fbece3a4fdda7ecd486ea97b302` started |
| 21:03:45 | Run task stopped by itself. Exit 0. Reason `Essential container in task exited`. Request 11.48 s, step median 533.1 ms. File `/var/lib/difflet-cache/wan21-run.mp4`, 65918 bytes. |
| 21:04:00 | Task definition `difflet-wan21-serve:1` registered. Same Wan serve command as `difflet-wan21:1`. No task was started from this revision. |
| 21:18:13 | Bucket `difflet-049956871663` created in `us-east-2`. Public access stays blocked. |
| 21:18:14 | Task role `difflet-serve-s3` created, trust `ecs-tasks.amazonaws.com` |
| 21:18:29 | Task definition `difflet-qwen-serve-s3:1` registered. Command `serve` `Qwen/Qwen-Image`, 1024×1024. The registered copy has the real bucket and role ARN. |
| 21:18:33 | Qwen task `f50e8443842c41cd85c487a27ca6fb23` started |
| 21:21:35 | Log: `Uvicorn running on http://0.0.0.0:8091`. `/ready` returned `Qwen/Qwen-Image`. |
| 21:22:30 | `POST /v1/chat/completions` HTTP 200, JSON, 1782 bytes |
| 21:22:55 | Object `s3://difflet-049956871663/difflet/835bb411691940c4b49dc6fd1b427a7b.png`, 894917 bytes |

Local copies:

- `/Users/clark/Downloads/difflet-ecs-test/wan21-serve.mp4` (129419 bytes)
- `/Users/clark/Downloads/difflet-ecs-test/wan21-run.mp4` (65918 bytes)
- `/Users/clark/Downloads/difflet-ecs-test/qwen-sailboat.png` (894917 bytes)

`difflet serve` stays Running after one request. `difflet run` exits, and ECS
then stops the task. Stopping a task does not terminate the instance.

The image tag in `deploy/ecs/*.json` is `0.0.3`. ECS `command` replaces the
image CMD and is appended to the entrypoint `difflet`. The Wan task therefore
ran Wan, not the image's default Qwen command.

## Repeat the commands

Use credentials for account `049956871663` in `us-east-2`. Do not write the
access key or the secret into this file. SSH key:
`~/.ssh/minyu-trn3-ohio.pem`, key pair name `minyu-trn3-ohio`.

```bash
export AWS_REGION=us-east-2
export AWS_DEFAULT_REGION=us-east-2
REPO=/Users/clark/project/yotta/Difflet
KEY_NAME=minyu-trn3-ohio
KEY_FILE=~/.ssh/minyu-trn3-ohio.pem
CLUSTER=difflet
SUBNET=subnet-0926913e0f75fe216          # us-east-2a, public, vpc-02809ffea2feb4f73
VPC=vpc-02809ffea2feb4f73
```

```bash
unset AWS_PROFILE
aws sts get-caller-identity --query Account --output text    # 049956871663
```

### 0. Entitlement

Stop if this digest is missing.

```bash
aws ecr batch-get-image --region us-east-1 --registry-id 709825985650 \
  --repository-name yotta-labs/difflet --image-ids imageTag=0.0.3 \
  --query 'images[0].imageId.imageDigest' --output text
```

Expected: `sha256:9451dbd650d3f5ad932abda244011e23d8c549c4976db463f640e2b904a82569`.

### 1. AMI, cluster, instance role

```bash
AMI=$(aws ssm get-parameter --region "$AWS_REGION" \
  --name /aws/service/ecs/optimized-ami/amazon-linux-2023/neuron/recommended/image_id \
  --query Parameter.Value --output text)
ROOTDEV=$(aws ec2 describe-images --region "$AWS_REGION" --image-ids "$AMI" \
  --query 'Images[0].RootDeviceName' --output text)
echo "$AMI $ROOTDEV"
```

This run: `ami-0b5dc2a6c8d986d35` and `/dev/xvda`. Do not hardcode the AMI id.
The SSM parameter is the value to keep.

```bash
aws ecs create-cluster --region "$AWS_REGION" --cluster-name "$CLUSTER" \
  --query cluster.status --output text

aws iam create-role --role-name ecsInstanceRole --assume-role-policy-document \
  '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
aws iam attach-role-policy --role-name ecsInstanceRole \
  --policy-arn arn:aws:iam::aws:policy/service-role/AmazonEC2ContainerServiceforEC2Role
aws iam create-instance-profile --instance-profile-name ecsInstanceRole
aws iam add-role-to-instance-profile --instance-profile-name ecsInstanceRole \
  --role-name ecsInstanceRole
sleep 15
```

`run-instances` at 20:34:13, four seconds after the profile existed, returned
`Invalid IAM Instance Profile`. The retry at 20:34:35 worked.

### 2. Security group

SSH only, from the current public address. Port 8091 stays closed.

```bash
MYIP=$(curl -fsS https://checkip.amazonaws.com | tr -d '[:space:]')
SG=$(aws ec2 create-security-group --region "$AWS_REGION" \
  --group-name difflet-ecs-test --description "Difflet ECS test SSH" \
  --vpc-id "$VPC" --query GroupId --output text)
aws ec2 authorize-security-group-ingress --region "$AWS_REGION" \
  --group-id "$SG" --protocol tcp --port 22 --cidr "${MYIP}/32"
echo "$SG"
```

This run: `sg-06b5a7cc8919941b1`, SSH from `137.131.44.219/32`. If the client
IP changes, SSH fails until this rule is updated. Do not open SSH or 8091 to
`0.0.0.0/0`.

### 3. Spot instance

User data joins the cluster and shuts the instance down after 3 hours.
Shutdown terminates it. Spot can be reclaimed. A buyer-facing path should use
On-Demand. This test used Spot.

```bash
printf '#!/bin/bash\necho ECS_CLUSTER=%s >> /etc/ecs/ecs.config\nshutdown -h +180\n' "$CLUSTER" > /tmp/difflet-ecs-userdata.sh
IID=$(aws ec2 run-instances --region "$AWS_REGION" \
  --instance-type trn2.48xlarge --image-id "$AMI" \
  --subnet-id "$SUBNET" --security-group-ids "$SG" --key-name "$KEY_NAME" \
  --iam-instance-profile Name=ecsInstanceRole \
  --block-device-mappings "DeviceName=${ROOTDEV},Ebs={VolumeSize=500,VolumeType=gp3,DeleteOnTermination=true}" \
  --user-data file:///tmp/difflet-ecs-userdata.sh \
  --instance-initiated-shutdown-behavior terminate \
  --instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=difflet-ecs-test}]' \
  --query 'Instances[0].InstanceId' --output text)
echo "$IID"
aws ec2 wait instance-running --region "$AWS_REGION" --instance-ids "$IID"
aws ec2 describe-instances --region "$AWS_REGION" --instance-ids "$IID" \
  --query 'Reservations[0].Instances[0].{state:State.Name,ip:PublicIpAddress,lifecycle:InstanceLifecycle,az:Placement.AvailabilityZone}' \
  --output json
```

Wait until the ECS agent registers. An empty list means cloud-init is still
writing `/etc/ecs/ecs.config`. On this run that took from 20:34:35 to 20:37:19.

```bash
aws ecs list-container-instances --region "$AWS_REGION" --cluster "$CLUSTER"
```

### 4. Wan serve

Register `deploy/ecs/ecs-task-definition.json`. Family `difflet-wan21-serve`.
The first registration this evening used the old family name `difflet-wan21`
and is the task that actually ran.

```bash
aws ecs register-task-definition --region "$AWS_REGION" \
  --cli-input-json file://"$REPO/deploy/ecs/ecs-task-definition.json" \
  --query taskDefinition.taskDefinitionArn --output text
TASK=$(aws ecs run-task --region "$AWS_REGION" --cluster "$CLUSTER" \
  --launch-type EC2 --task-definition difflet-wan21-serve \
  --query 'tasks[0].taskArn' --output text)
echo "$TASK"
```

If `TASK` is `None`, run the same `run-task` without `--query` and read
`failures`. `PENDING` during the image pull is normal. ECS `RUNNING` is not
model-ready. Wait for Uvicorn, then `/ready`.

```bash
IP=$(aws ec2 describe-instances --region "$AWS_REGION" --instance-ids "$IID" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
ssh -i "$KEY_FILE" -o IdentitiesOnly=yes "ec2-user@$IP" \
  'sudo docker logs -f $(sudo docker ps -q --filter label=com.amazonaws.ecs.container-name=difflet)'
```

`docker ps` is empty while the image is still pulling. Stop when the log
prints `Uvicorn running on http://0.0.0.0:8091`. There is no CloudWatch log
driver, so the ECS console Logs tab stays empty. Logs are `sudo docker logs`
on the instance.

On the instance:

```bash
curl -sS http://127.0.0.1:8091/ready; echo
curl -sS -D /tmp/wan21-serve.headers -o /tmp/wan21-serve.mp4 \
  http://127.0.0.1:8091/v1/videos/sync \
  -F model=Wan-AI/Wan2.1-T2V-14B-Diffusers \
  -F 'prompt=a red sailboat on a calm lake' \
  -F num_inference_steps=20 -F height=480 -F width=832 -F num_frames=9
ls -l /tmp/wan21-serve.mp4
```

The form field is `num_frames`, not `num-frames`. The response body is the
MP4. This run: HTTP 200 at 20:52:16, 129419 bytes, inference 29.16 s.

To stop the server without terminating the instance:

```bash
aws ecs stop-task --region "$AWS_REGION" --cluster "$CLUSTER" --task "$TASK" \
  --reason "serve test finished" --query task.lastStatus --output text
```

### 5. Wan CLI run

`deploy/ecs/ecs-task-definition-run.json`, family `difflet-wan21-run`. The
process writes the file and exits. ECS then marks the task STOPPED. A second
run on the same instance reuses `/var/lib/difflet-cache` for weights and the
Neuron compile cache. Generation still runs.

```bash
aws ecs register-task-definition --region "$AWS_REGION" \
  --cli-input-json file://"$REPO/deploy/ecs/ecs-task-definition-run.json" \
  --query taskDefinition.taskDefinitionArn --output text
aws ecs run-task --region "$AWS_REGION" --cluster "$CLUSTER" \
  --launch-type EC2 --task-definition difflet-wan21-run
```

This run started at 20:59:53 and stopped at 21:03:45, exit 0. Log line:
`[wan] video saved to /root/.cache/wan21-run.mp4`. `difflet run` does not
upload to S3.

### 6. Qwen serve with S3

A bucket is not part of the required setup. This section is the optional path
in `deploy/ecs/ecs-task-definition-serve-s3.json`. Create the bucket in the
account that runs the task. The file in git keeps `YOUR_BUCKET_NAME` and
`YOUR_ACCOUNT_ID`. Replace them only in the copy that is registered.

```bash
aws s3api create-bucket --region "$AWS_REGION" --bucket difflet-049956871663 \
  --create-bucket-configuration LocationConstraint=us-east-2
aws iam create-role --role-name difflet-serve-s3 --assume-role-policy-document \
  '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ecs-tasks.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
aws iam put-role-policy --role-name difflet-serve-s3 --policy-name difflet-bucket \
  --policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Action":["s3:PutObject","s3:GetObject","s3:DeleteObject","s3:AbortMultipartUpload"],"Resource":"arn:aws:s3:::difflet-049956871663/*"}]}'
```

Copy the task definition, set the bucket and the task role, then register and
run family `difflet-qwen-serve-s3`. Do not put access keys in the container.
`NEURON_RT_VISIBLE_CORES=0-3` stays. There is no `num-frames` on this command.

On the instance, after `/ready` says `Qwen/Qwen-Image`:

```bash
curl -sS http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen-Image","messages":[{"role":"user","content":"a small red sailboat on a calm blue lake"}]}'
```

The JSON `image_url.url` is a presigned S3 URL. It contains a temporary
credential. Do not paste the query string into chat or into this file. Another
image is another curl. The task definition is only how the container was
started. This run returned HTTP 200 at 21:22:30. The object key is
`difflet/835bb411691940c4b49dc6fd1b427a7b.png`.

Logs for this task:

```bash
sudo docker logs -f $(sudo docker ps -q --filter label=com.amazonaws.ecs.task-definition-family=difflet-qwen-serve-s3)
```

### 7. Clean up

```bash
aws ecs stop-task --region "$AWS_REGION" --cluster "$CLUSTER" --task "$TASK" \
  --query task.lastStatus --output text
aws ec2 terminate-instances --region "$AWS_REGION" --instance-ids "$IID" \
  --query 'TerminatingInstances[0].CurrentState.Name' --output text
```

The 3-hour shutdown also terminates the instance if this step is skipped.
Spot billing continues until the instance is terminated. Deleting the ECS
cluster, the security group, the bucket, and the IAM roles is separate. This
run had not deleted them at 21:32.

## EKS test, separate Spot node

`i-01ea6ea0a61fad06a` was not joined to EKS. It was the ECS Neuron AMI
`ami-0b5dc2a6c8d986d35`, its instance profile was `ecsInstanceRole`, and its
user data had already started the ECS agent for cluster `difflet`. EKS needs
AMI type `AL2023_x86_64_NEURON` and a node role with
`AmazonEKSWorkerNodePolicy`, `AmazonEKS_CNI_Policy`, and
`AmazonEC2ContainerRegistryReadOnly`. `create-nodegroup` launched a new
instance. That ECS instance later reached `terminated`.

EKS was tested on its own Spot node. Times are UTC+8 on 2026-12-10.

| Time | What happened |
|---|---|
| 21:43:35 | Cluster `difflet-test` created, Kubernetes 1.37. Active at 21:51:04. |
| 21:51:28 | Node group `trn2` created. Spot, `trn2.48xlarge`, `us-east-2a`, AMI type `AL2023_x86_64_NEURON`, 500 GiB. Active at 21:55:26. |
| 21:52:20 | Node instance `i-0fdbb096b068ebc73`, later named `difflet-eks-test`, public IP `77.113.248.244`. Kubernetes node `ip-172-31-13-77.us-east-2.compute.internal`. |
| 21:56:05 | Neuron device plugin installed (`neuron-helm-chart` 1.12.0). The node advertised `aws.amazon.com/neuron: 16`. |
| 21:56 | `kubectl apply -f deploy/eks/eks-difflet.yaml`. Image `difflet:0.0.3`. Pod `difflet-wan21-796dd6bd85-clnv2`. |
| 22:10:21 | `Uvicorn running on http://0.0.0.0:8091`. `/ready` returned `Wan-AI/Wan2.1-T2V-14B-Diffusers`. |
| 22:13:06 | `POST /v1/videos/sync` HTTP 200. File `~/.ssh/wan21.mp4`, 129557 bytes, H.264, 832×480, 0.56 s. |
| 22:17:21 | Node group delete requested. By 22:45 the instance was `terminated` and the node group was gone. |
| 22:45:54 | `aws eks delete-cluster --name difflet-test` returned `DELETING`. The control plane bills about $0.10 per hour until that status clears. |

`deploy/eks/eks-difflet.yaml` puts `serve` in `args`. Kubernetes `command` would replace the entrypoint. The request path was:

```bash
kubectl --context difflet-test port-forward svc/difflet-wan21 8091:8091
curl -sS http://127.0.0.1:8091/ready
curl -sS -o wan21.mp4 http://127.0.0.1:8091/v1/videos/sync \
  -F model=Wan-AI/Wan2.1-T2V-14B-Diffusers \
  -F 'prompt=a red sailboat on a calm lake' \
  -F num_inference_steps=20 -F height=480 -F width=832 -F num_frames=9
```
