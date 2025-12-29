# ReasonForge

Fine-tuning and serving Qwen2.5-3B for advanced reasoning tasks using AWS infrastructure.

## Project Objective

ReasonForge fine-tunes the Qwen2.5-3B language model on the isaiahbjork/r1-reasoning-json dataset to improve step-by-step reasoning capabilities. The trained model is deployed on AWS EKS using Ray Serve and vLLM for scalable, low-latency inference with LangSmith observability.

## Architecture

```
┌─────────────────┐      ┌──────────────────┐      ┌─────────────────┐
│   Training      │      │   Model Registry │      │   Serving       │
│                 │      │                  │      │                 │
│  EC2 + GPU      │─────▶│  HuggingFace Hub │─────▶│  EKS + Ray      │
│  Unsloth        │      │  ashutosh2211/   │      │  vLLM           │
│  QLoRA          │      │  qwen2.5-3b-*    │      │  LangSmith      │
└─────────────────┘      └──────────────────┘      └─────────────────┘
```

## Project Structure

- **[TRAINING](src/train/)** - Model fine-tuning scripts and training workflow
- **[SERVING](src/serve/)** - Model serving with Ray and vLLM
- **[INFRASTRUCTURE](src/infra/)** - AWS infrastructure setup (EKS, ECR, IAM)

## Quick Start

### 1. Training

See [Training Documentation](src/train/README.md) for:
- Dataset preparation
- Fine-tuning the model with Unsloth
- Pushing to HuggingFace Hub

### 2. Infrastructure

See [Infrastructure Documentation](src/infra/README.md) for:
- Setting up AWS resources
- Creating EKS cluster
- Configuring IAM roles

### 3. Serving

See [Serving Documentation](src/serve/README.md) for:
- Building Docker image
- Deploying to EKS
- Testing inference endpoints

## Model

- **Base Model**: Qwen/Qwen2.5-3B
- **Fine-tuned Model**: ashutosh2211/qwen3-4b-reasonforge
- **Training Data**: isaiahbjork/r1-reasoning-json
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
