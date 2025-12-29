# ReasonForge

Fine-tuning and serving Qwen3-4B for advanced reasoning tasks using AWS infrastructure.

## Project Objective

ReasonForge fine-tunes the Qwen3-4B language model on the Turing-Open-Reasoning dataset to improve step-by-step reasoning capabilities. The trained model is deployed on AWS EKS using Ray Serve and vLLM for scalable, low-latency inference with LangSmith observability.

## Architecture

```
┌─────────────────┐      ┌──────────────────┐      ┌─────────────────┐
│   Training      │      │   Model Registry │      │   Serving       │
│                 │      │                  │      │                 │
│  EC2 + GPU      │─────▶│  HuggingFace Hub │─────▶│  EKS + Ray      │
│  Unsloth        │      │  ashutosh2211/   │      │  vLLM           │
│  QLoRA          │      │  qwen3-4b-*      │      │  LangSmith      │
└─────────────────┘      └──────────────────┘      └─────────────────┘
```

## Project Structure

- **[src/train/](src/train/)** - Model fine-tuning scripts and training workflow
- **[src/serve/](src/serve/)** - Model serving with Ray and vLLM
- **[src/infra/](src/infra/)** - AWS infrastructure setup (EKS, ECR, IAM)

## Quick Start

### 1. Training

See [src/train/README.md](src/train/README.md) for:
- Dataset preparation
- Fine-tuning the model with Unsloth
- Pushing to HuggingFace Hub

### 2. Infrastructure

See [src/infra/README.md](src/infra/README.md) for:
- Setting up AWS resources
- Creating EKS cluster
- Configuring IAM roles

### 3. Serving

See [src/serve/README.md](src/serve/README.md) for:
- Building Docker image
- Deploying to EKS
- Testing inference endpoints

## Model

- **Base Model**: unsloth/Qwen3-4B
- **Fine-tuned Model**: ashutosh2211/qwen3-4b-reasonforge
- **Training Data**: TuringEnterprises/Turing-Open-Reasoning
- **Method**: QLoRA with Unsloth

## Key Features

- Efficient fine-tuning with Unsloth (4x faster, 60% less memory)
- Scalable serving with Ray and vLLM
- GPU-accelerated inference on EKS
- LangSmith integration for reasoning trace observability
- Production-ready AWS infrastructure

## Technology Stack

**Training**: PyTorch, Unsloth, Transformers, QLoRA
**Serving**: Ray Serve, vLLM, FastAPI
**Infrastructure**: AWS EKS, ECR, CloudFormation, Kubernetes
**Observability**: LangSmith

## Status

- Training: Completed
- Model: Available at ashutosh2211/qwen3-4b-reasonforge
- Infrastructure: EKS cluster ready
- Serving: In progress
