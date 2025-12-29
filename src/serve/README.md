# Serving

Deploying the fine-tuned Qwen2.5-3B model on AWS EKS using Ray Serve and vLLM.

## Overview

This directory contains the serving infrastructure for the ReasonForge model. The deployment uses Ray Serve for scalability and vLLM for high-performance inference.

## Serving Stack

```
┌──────────────────────────────────────────────┐
│           AWS Application Load Balancer       │
└──────────────┬───────────────────────────────┘
               │
┌──────────────▼───────────────────────────────┐
│            Ray Serve Cluster                  │
│  ┌────────────┐         ┌─────────────┐     │
│  │ Ray Head   │────────▶│ Ray Worker  │     │
│  │ (FastAPI)  │         │ (vLLM)      │     │
│  │            │         │ GPU         │     │
│  └────────────┘         └─────────────┘     │
└───────────────────────────────────────────────┘
               │
               ▼
        ┌─────────────┐
        │  LangSmith  │ (Observability)
        └─────────────┘
```

## Prerequisites

- AWS EKS cluster with GPU nodes
- kubectl configured for your cluster
- Docker installed locally
- AWS CLI configured with ECR access
- LangSmith API key (optional, for tracing)

## Quick Start

### 1. Build Docker Image

```bash
cd src/serve

# Build the image
docker build -t 071909720457.dkr.ecr.us-east-1.amazonaws.com/reasonforge/vllm-serve:latest .
```

### 2. Push to ECR

```bash
# Login to ECR
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin 071909720457.dkr.ecr.us-east-1.amazonaws.com

# Push image
docker push 071909720457.dkr.ecr.us-east-1.amazonaws.com/reasonforge/vllm-serve:latest
```

### 3. Create LangSmith Secret (Optional)

```bash
kubectl create secret generic langsmith-secret -n default \
  --from-literal=api-key=YOUR_LANGSMITH_API_KEY \
  --from-literal=project=YOUR_PROJECT_ID
```

### 4. Apply Service Account

```bash
kubectl apply -f k8s/serviceaccount.yaml
```

### 5. Deploy to EKS

```bash
kubectl apply -f deploy.yaml
```

### 6. Wait for Deployment

```bash
# Watch pods come up
kubectl get pods -w

# Check Ray cluster status
kubectl get rayservice
```

### 7. Get Service URL

```bash
# Get the LoadBalancer URL
kubectl get svc reasonforge-ray-serve -o jsonpath='{.status.loadBalancer.ingress[0].hostname}'
```

## API Endpoints

### Health Check
```bash
curl http://<SERVICE_URL>:8000/health
```

### Generate Response
```bash
curl -X POST http://<SERVICE_URL>:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Solve: If x + 5 = 12, what is x?",
    "max_tokens": 256
  }'
```

### Chat Completion
```bash
curl -X POST http://<SERVICE_URL>:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "Explain step-by-step: 2 + 2 = ?"}
    ],
    "max_tokens": 512
  }'
```

## Configuration

### Model Settings (in serve.py)
- Model: ashutosh2211/qwen3-4b-reasonforge
- GPU Memory: 90% utilization
- Max Tokens: 2048
- Temperature: 0.7

### Ray Serve Settings (in deploy.yaml)
- Ray Version: 2.53.0
- Replicas: 1 (autoscales based on load)
- GPU per worker: 1
- CPU per worker: 4
- Memory: 16GB

## Files

```
src/serve/
├── serve.py              # Ray Serve application with vLLM
├── Dockerfile            # Container image definition
├── deploy.yaml           # Kubernetes RayService manifest
├── pyproject.toml        # Python dependencies
├── uv.lock               # Locked dependencies
└── k8s/
    └── serviceaccount.yaml  # K8s service account with IAM role
```

## Monitoring

### Check Pod Logs
```bash
kubectl logs -f <pod-name>
```

### Check Ray Dashboard
```bash
# Port forward to Ray dashboard
kubectl port-forward svc/reasonforge-ray-head 8265:8265

# Open http://localhost:8265 in browser
```

### LangSmith Traces
If LangSmith is configured, view reasoning traces at:
https://smith.langchain.com/

## Scaling

### Manual Scaling
Edit `deploy.yaml`:
```yaml
workerGroupSpecs:
  - replicas: 3  # Increase worker count
```

### Autoscaling
Ray Serve automatically scales based on request load.

## Troubleshooting

### Pods Not Starting
```bash
# Check events
kubectl describe pod <pod-name>

# Check image pull
kubectl get events --sort-by='.lastTimestamp'
```

### Out of Memory
Reduce GPU memory utilization in `serve.py`:
```python
gpu_memory_utilization=0.8  # Reduce from 0.9
```

### Slow Inference
- Check GPU is being used: `kubectl exec <pod> -- nvidia-smi`
- Verify vLLM is loaded correctly in pod logs
- Increase worker replicas for parallel processing

## Performance

With 1x A10G GPU (24GB):
- Throughput: ~20 tokens/second
- Latency: ~50ms first token
- Concurrent requests: 4-6 (depending on sequence length)

## Next Steps

1. Test inference endpoints with sample queries
2. Configure LangSmith for observability
3. Set up monitoring and alerts
4. Implement CI/CD for model updates
