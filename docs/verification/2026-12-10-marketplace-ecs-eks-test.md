# AWS Marketplace delivery test on Amazon ECS and Amazon EKS

Status: not run yet. Fill in the Results section after the run.

Purpose: run the deployment a Marketplace reviewer or buyer runs, with the files in
`deploy/ecs/`, before the listing is resubmitted. The publish request
`4kodn59l6k499pczzciyzp5rs` failed with: "Container deployment: Ensure the container image is
pullable from AWS Marketplace ECR and deploys successfully."

What this covers that `2026-12-10-trn2-48xlarge-neuron-acceptance.md` did not:

- Pulling from the Marketplace registry `709825985650` with a subscribed buyer account. The
  acceptance run pulled the same digest from the private repository in `049956871663`.
- The Neuron driver of the ECS-optimized AL2023 Neuron AMI and the EKS AL2023 Neuron AMI. The
  acceptance run used an Ubuntu DLAMI.
- `deploy/ecs/ecs-task-definition.json` and `deploy/eks/eks-difflet.yaml` as written. EKS is not part of the current delivery folder.
- Whether the Neuron device plugin changes `NEURON_RT_VISIBLE_CORES` inside the pod.

Image: `709825985650.dkr.ecr.us-east-1.amazonaws.com/yotta-labs/difflet:0.0.2`, digest
`sha256:139276c26fcadc54633d51e44f3fc15c17618bfc989046b301f88486d35c47b8`. No new image is built.

## Setup

Run in zsh or bash, not fish. EKS also needs `helm` (`brew install helm`).

```bash
TRN=<AWS CLI profile of account 049956871663>
MARKET=<AWS CLI profile of the seller account>
EXISTING=i-020208463571f65bd          # existing trn2.48xlarge: its subnet, security group and key are reused
REPO=/Users/clark/project/yotta/Difflet
export AWS_PROFILE=$TRN AWS_REGION=us-east-2
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
WORK=$(mktemp -d); cd $WORK; echo $ACCOUNT_ID $WORK
read SUBNET SG KEY <<< "$(aws ec2 describe-instances --instance-ids $EXISTING \
  --query 'Reservations[0].Instances[0].[SubnetId,SecurityGroups[0].GroupId,KeyName]' --output text)"
echo $SUBNET $SG $KEY
```

## 0. Entitlement (no cost)

Do not launch a Trainium instance until this prints the digest.

```bash
aws ecr batch-get-image --region us-east-1 --registry-id 709825985650 \
  --repository-name yotta-labs/difflet --image-ids imageTag=0.0.2 \
  --query 'images[0].imageId' --output json
```

If it says the account is not entitled, check the allowlist change and subscribe from the
product page:

```bash
aws marketplace-catalog list-change-sets --catalog AWSMarketplace --region us-east-1 --profile $MARKET \
  --sort SortBy=StartTime,SortOrder=DESCENDING \
  --query 'ChangeSetSummaryList[0:5].[StartTime,ChangeSetName,Status,FailureCode]' --output table
```

## 1. Capacity and price (no cost)

```bash
aws ec2 describe-instance-type-offerings --location-type availability-zone \
  --filters Name=instance-type,Values=trn2.48xlarge,trn2.3xlarge \
  --query 'InstanceTypeOfferings[].[InstanceType,Location]' --output text
aws ec2 describe-spot-price-history --instance-types trn2.48xlarge trn2.3xlarge \
  --product-descriptions Linux/UNIX --start-time "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  --query 'SpotPriceHistory[].[InstanceType,AvailabilityZone,SpotPrice]' --output text
aws ec2 describe-instances --instance-ids $EXISTING \
  --query 'Reservations[0].Instances[0].[State.Name,InstanceLifecycle,CapacityReservationId]' --output text
```

No Spot price means no Spot: drop the Spot options below and use On-Demand.

## 2. Amazon ECS

### 2.1 Cluster and instance role (no cost)

The task definition has no execution role and no log driver: the container instance role pulls
the image, and the logs stay on the instance (`docker logs`).

```bash
aws ecs create-cluster --cluster-name difflet --query cluster.status
aws iam get-instance-profile --instance-profile-name ecsInstanceRole >/dev/null 2>&1 || {
  aws iam create-role --role-name ecsInstanceRole --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
  aws iam attach-role-policy --role-name ecsInstanceRole \
    --policy-arn arn:aws:iam::aws:policy/service-role/AmazonEC2ContainerServiceforEC2Role
  aws iam create-instance-profile --instance-profile-name ecsInstanceRole
  aws iam add-role-to-instance-profile --instance-profile-name ecsInstanceRole --role-name ecsInstanceRole; }
```

### 2.2 Container instance (Trainium billing starts)

The user data joins the cluster and shuts the instance down after 3 hours; shutdown terminates it.

```bash
AMI=$(aws ssm get-parameter --name /aws/service/ecs/optimized-ami/amazon-linux-2023/neuron/recommended/image_id \
  --query Parameter.Value --output text)
ROOTDEV=$(aws ec2 describe-images --image-ids "$AMI" --query 'Images[0].RootDeviceName' --output text)
printf '#!/bin/bash\necho ECS_CLUSTER=difflet >> /etc/ecs/ecs.config\nshutdown -h +180\n' > ecs-userdata.sh
IID=$(aws ec2 run-instances --instance-type trn2.48xlarge --image-id "$AMI" \
  --subnet-id "$SUBNET" --security-group-ids "$SG" --key-name "$KEY" \
  --iam-instance-profile Name=ecsInstanceRole \
  --block-device-mappings "DeviceName=$ROOTDEV,Ebs={VolumeSize=500,VolumeType=gp3}" \
  --user-data file://ecs-userdata.sh --instance-initiated-shutdown-behavior terminate \
  --instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=difflet-ecs-test}]' \
  --query 'Instances[0].InstanceId' --output text); echo $IID
aws ec2 wait instance-running --instance-ids $IID
aws ecs list-container-instances --cluster difflet      # one entry after 1-3 minutes
IP=$(aws ec2 describe-instances --instance-ids $IID \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text); echo $IP
```

`Invalid IAM Instance Profile` right after 2.1: wait 10 s and run again.

### 2.3 Task

```bash
The task definition is registered unchanged, as a buyer would.

```bash
aws ecs register-task-definition --cli-input-json file://$REPO/deploy/ecs/ecs-task-definition.json \
  --query taskDefinition.taskDefinitionArn
TASK=$(aws ecs run-task --cluster difflet --launch-type EC2 --task-definition difflet-wan21-serve \
  --query 'tasks[0].taskArn' --output text); echo $TASK
ssh -i <key file> ec2-user@$IP \
  'sudo docker logs -f $(sudo docker ps -q --filter label=com.amazonaws.ecs.container-name=difflet)'
# until "Uvicorn running on http://0.0.0.0:8091"
```

`docker ps` finds nothing while the image is still being pulled; run the `ssh` line again.

`TASK` is `None`: run the same `run-task` without `--query` to see `failures`. The task stops:

```bash
aws ecs describe-tasks --cluster difflet --tasks $TASK \
  --query 'tasks[0].[lastStatus,stoppedReason,containers[0].exitCode,containers[0].reason]'
```

### 2.4 Check

```bash
ssh -i <key file> ec2-user@$IP 'curl -s localhost:8091/ready; echo
  curl -sS -o out.mp4 -w "%{http_code}\n" localhost:8091/v1/videos/sync \
    -F model=Wan-AI/Wan2.1-T2V-14B-Diffusers -F "prompt=a red sailboat on a calm lake" \
    -F num_inference_steps=20 -F height=480 -F width=832 -F num_frames=9
  ls -l out.mp4; sudo du -sh /var/lib/difflet-cache; df -h /'
```

### 2.5 Clean up

```bash
aws ecs stop-task --cluster difflet --task $TASK --query task.lastStatus
aws ec2 terminate-instances --instance-ids $IID --query 'TerminatingInstances[0].CurrentState.Name'
```

## 3. Amazon EKS

### 3.1 Roles and cluster (control plane only)

```bash
VPC=$(aws ec2 describe-subnets --subnet-ids $SUBNET --query 'Subnets[0].VpcId' --output text)
SUBNETS=$(aws ec2 describe-subnets --filters Name=vpc-id,Values=$VPC \
  --query 'Subnets[].SubnetId' --output text | tr '\t' ',')
aws iam create-role --role-name difflet-eks-cluster --assume-role-policy-document \
  '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"eks.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
aws iam attach-role-policy --role-name difflet-eks-cluster \
  --policy-arn arn:aws:iam::aws:policy/AmazonEKSClusterPolicy
aws iam create-role --role-name difflet-eks-node --assume-role-policy-document \
  '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
for p in AmazonEKSWorkerNodePolicy AmazonEC2ContainerRegistryReadOnly AmazonEKS_CNI_Policy; do
  aws iam attach-role-policy --role-name difflet-eks-node --policy-arn arn:aws:iam::aws:policy/$p; done
aws eks create-cluster --name difflet-test \
  --role-arn arn:aws:iam::$ACCOUNT_ID:role/difflet-eks-cluster \
  --resources-vpc-config subnetIds=$SUBNETS \
  --access-config authenticationMode=API_AND_CONFIG_MAP --query cluster.status
aws eks wait cluster-active --name difflet-test        # 10-15 minutes
aws eks update-kubeconfig --name difflet-test
```

### 3.2 Node group (Trainium billing starts)

```bash
aws eks create-nodegroup --cluster-name difflet-test --nodegroup-name trn2 \
  --node-role arn:aws:iam::$ACCOUNT_ID:role/difflet-eks-node \
  --subnets $SUBNET --instance-types trn2.48xlarge \
  --ami-type AL2023_x86_64_NEURON --disk-size 500 --capacity-type SPOT \
  --scaling-config minSize=0,maxSize=1,desiredSize=1 --query nodegroup.status
aws eks wait nodegroup-active --cluster-name difflet-test --nodegroup-name trn2
kubectl get nodes -L node.kubernetes.io/instance-type
```

No Spot capacity: `--capacity-type ON_DEMAND`.

### 3.3 Device plugin and deployment

```bash
helm upgrade --install neuron-helm-chart oci://public.ecr.aws/neuron/neuron-helm-chart --set "npd.enabled=false"
kubectl get ds -n kube-system neuron-device-plugin
kubectl get nodes -o custom-columns='NAME:.metadata.name,NEURON:.status.allocatable.aws\.amazon\.com/neuron'   # 16
kubectl apply -f $REPO/deploy/eks/eks-difflet.yaml
kubectl logs -f deploy/difflet-wan21      # until "Uvicorn running on http://0.0.0.0:8091"
```

### 3.4 Check

```bash
kubectl exec deploy/difflet-wan21 -- sh -c 'env | grep -i neuron; ls /dev/neuron* | wc -l'
kubectl port-forward svc/difflet-wan21 8091:8091 &
curl -s localhost:8091/ready
curl -sS -o out.mp4 -w '%{http_code}\n' localhost:8091/v1/videos/sync \
  -F model=Wan-AI/Wan2.1-T2V-14B-Diffusers -F 'prompt=a red sailboat on a calm lake' \
  -F num_inference_steps=20 -F height=480 -F width=832 -F num_frames=9
ls -l out.mp4
```

The `env` line must show `NEURON_RT_VISIBLE_CORES=0-3`, and the device count must be 16.

### 3.5 Clean up

Delete the node group first; it is the Trainium bill.

```bash
aws eks delete-nodegroup --cluster-name difflet-test --nodegroup-name trn2
aws eks wait nodegroup-deleted --cluster-name difflet-test --nodegroup-name trn2
aws eks delete-cluster --name difflet-test
```

## Results

| Check | ECS | EKS |
|---|---|---|
| Entitlement (step 0) | | |
| Instance or node: market type, AZ | | |
| Image pulled from `709825985650` | | |
| Start to `Uvicorn running` (cold) | | |
| `/ready` | | |
| `/v1/videos/sync`: HTTP code, MP4 size | | |
| `NEURON_RT_VISIBLE_CORES` in the container | 0-3 (task definition) | |
| `/var/lib/difflet-cache` size, root disk used | | |

## After the run

- Replace "20 minutes or more" and "at least 500 GiB" in `deploy/ecs/README.md` and
  `deploy/ecs/usage-instructions.txt` with the measured values.
- Merge `deploy/ecs/` to `main`. The usage instructions link to it there.
- Paste `deploy/ecs/usage-instructions.txt` into the 0.0.2 delivery option in the
  Marketplace console, then publish again.
