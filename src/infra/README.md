# Infrastructure

AWS infrastructure for training and serving the ReasonForge model.

## Overview

This directory contains CloudFormation templates and scripts to set up:
- S3 buckets for model storage
- ECR repository for Docker images
- IAM roles for EKS service accounts
- EKS cluster configuration

## Architecture

```
┌─────────────────────────────────────────┐
│         AWS Infrastructure              │
├─────────────────────────────────────────┤
│                                         │
│  ┌──────────┐      ┌───────────────┐   │
│  │ S3       │      │ ECR Registry  │   │
│  │ Buckets  │      │ reasonforge/  │   │
│  │          │      │ vllm-serve    │   │
│  └──────────┘      └───────────────┘   │
│                                         │
│  ┌──────────────────────────────────┐  │
│  │      EKS Cluster                 │  │
│  │  ┌────────────┐  ┌────────────┐ │  │
│  │  │ GPU Node 1 │  │ GPU Node 2 │ │  │
│  │  │ (g5.xlarge)│  │ (g5.xlarge)│ │  │
│  │  └────────────┘  └────────────┘ │  │
│  │                                  │  │
│  │  ┌──────────────────────────┐   │  │
│  │  │ Ray Cluster              │   │  │
│  │  │ - Head + Workers         │   │  │
│  │  │ - vLLM Serving           │   │  │
│  │  └──────────────────────────┘   │  │
│  └──────────────────────────────────┘  │
│                                         │
│  ┌──────────────────────────────────┐  │
│  │ IAM Roles                        │  │
│  │ - vLLM Service Account Role      │  │
│  │ - S3 Access                      │  │
│  │ - ECR Access                     │  │
│  └──────────────────────────────────┘  │
└─────────────────────────────────────────┘
```

## Prerequisites

1. AWS CLI installed and configured
2. kubectl installed
3. eksctl installed (for EKS cluster creation)
4. Proper AWS IAM permissions

## Quick Start

### 1. Create S3 Buckets

```bash
cd src/infra

aws cloudformation create-stack \
  --stack-name reasonforge-s3-dev \
  --template-body file://cloudformation/01-s3-buckets.yaml \
  --parameters ParameterKey=Environment,ParameterValue=dev
```

### 2. Create IAM Roles

```bash
aws cloudformation create-stack \
  --stack-name reasonforge-iam-dev \
  --template-body file://cloudformation/02-iam-roles.yaml \
  --parameters ParameterKey=Environment,ParameterValue=dev \
  --capabilities CAPABILITY_NAMED_IAM
```

### 3. Create ECR Repository

```bash
aws cloudformation create-stack \
  --stack-name reasonforge-ecr-dev \
  --template-body file://cloudformation/03-ecr-repository.yaml \
  --parameters ParameterKey=Environment,ParameterValue=dev
```

### 4. Create EKS IAM Roles

```bash
aws cloudformation create-stack \
  --stack-name reasonforge-eks-iam-dev \
  --template-body file://cloudformation/04-eks-iam-roles.yaml \
  --parameters ParameterKey=Environment,ParameterValue=dev \
  --capabilities CAPABILITY_NAMED_IAM
```

### 5. Create EKS Cluster

```bash
cd eks

# Create cluster with GPU nodes
eksctl create cluster -f cluster.yaml
```

This creates:
- EKS cluster named "reasonforge"
- 2 GPU nodegroups with g5.xlarge instances
- VPC and networking configuration

### 6. Set Up EKS Infrastructure

```bash
# Install Ray operator and AWS Load Balancer Controller
./setup-eks-infra.sh
```

This script:
- Installs Kuberay operator for Ray cluster management
- Sets up AWS Load Balancer Controller for ingress
- Configures IAM roles for service accounts (IRSA)

### 7. Deploy Ray Cluster

```bash
kubectl apply -f ray/raycluster.yaml
```

## EKS Cluster Configuration

The EKS cluster has:
- Name: reasonforge
- Region: us-east-1
- Kubernetes Version: 1.31
- Nodegroups:
  - GPU workers: 2x g5.xlarge (NVIDIA A10G, 24GB GPU memory)
  - Mix of x86_64 and ARM64 architectures

## Resources Created

### S3 Buckets
- `reasonforge-models-dev-{account-id}` - Trained models
- `reasonforge-adapters-dev-{account-id}` - LoRA adapters
- `reasonforge-datasets-dev-{account-id}` - Training datasets

### ECR Repository
- `reasonforge/vllm-serve` - Docker images for serving

### IAM Roles
- `reasonforge-training-instance-role-dev` - For training EC2 instances
- `reasonforge-vllm-service-role-dev` - For EKS pods (IRSA)

### EKS Resources
- EKS cluster with GPU nodes
- Ray operator (Kuberay)
- AWS Load Balancer Controller
- Service accounts with IAM roles

## Deploy Script

Use the deploy script for easier deployment:

```bash
./deploy.sh
```

This deploys all CloudFormation stacks in order.

## Cleanup

### Delete EKS Resources
```bash
kubectl delete -f ray/raycluster.yaml
eksctl delete cluster -f eks/cluster.yaml
```

### Delete CloudFormation Stacks
```bash
aws cloudformation delete-stack --stack-name reasonforge-eks-iam-dev
aws cloudformation delete-stack --stack-name reasonforge-ecr-dev
aws cloudformation delete-stack --stack-name reasonforge-iam-dev
aws cloudformation delete-stack --stack-name reasonforge-s3-dev
```

## Key Files

```
src/infra/
├── cloudformation/
│   ├── 01-s3-buckets.yaml       # S3 storage
│   ├── 02-iam-roles.yaml        # IAM roles
│   ├── 03-ecr-repository.yaml   # Container registry
│   └── 04-eks-iam-roles.yaml    # EKS service account roles
├── eks/
│   ├── cluster.yaml             # EKS cluster definition
│   └── setup-eks-infra.sh       # Ray operator + ALB setup
├── ray/
│   └── raycluster.yaml          # Ray cluster configuration
├── config.yaml                  # Configuration reference
└── deploy.sh                    # Deployment script
```

## Verification

### Check S3 Buckets
```bash
aws s3 ls | grep reasonforge
```

### Check ECR Repository
```bash
aws ecr describe-repositories --repository-names reasonforge/vllm-serve
```

### Check EKS Cluster
```bash
kubectl get nodes
kubectl get pods -A
```

### Check Ray Cluster
```bash
kubectl get raycluster
kubectl get pods -l ray.io/cluster=reasonforge-ray
```

## Costs

Approximate AWS costs (us-east-1):
- EKS cluster: $0.10/hour
- g5.xlarge GPU nodes: $1.01/hour each (2 nodes = $2.02/hour)
- S3 storage: $0.023/GB/month
- ECR storage: $0.10/GB/month
- Data transfer: Variable

Total running cost: ~$2.12/hour when cluster is active

## Next Steps

After infrastructure is set up:
1. Build and push Docker image (see [../serve/](../serve/))
2. Deploy Ray Serve application
3. Test inference endpoints
4. Configure monitoring and observability
