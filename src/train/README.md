# Training

Fine-tuning Qwen3-4B on the Turing-Open-Reasoning dataset using Unsloth and QLoRA.

## Overview

This directory contains the training pipeline for creating a reasoning-focused language model. The training uses QLoRA for efficient fine-tuning with minimal GPU memory.

## Training Flow

```
Dataset Download → Preprocessing → Fine-tuning → Evaluation → Push to Hub
     (HF)             (Format)      (Unsloth)      (Test)     (HF Hub)
```

## Prerequisites

- Python 3.10+
- CUDA-capable GPU (16GB+ VRAM recommended)
- HuggingFace account and API token

## Quick Start

### 1. Install Dependencies

```bash
cd src/train
pip install -r requirements.txt
```

### 2. Set HuggingFace Token

```bash
export HF_TOKEN=your_huggingface_token
```

### 3. Run Training

```bash
python train.py
```

The script will:
1. Download TuringEnterprises/Turing-Open-Reasoning dataset
2. Load unsloth/Qwen3-4B base model
3. Fine-tune with QLoRA
4. Save checkpoints
5. Push final model to ashutosh2211/qwen3-4b-reasonforge

## Training Configuration

### Model Settings
- Base Model: unsloth/Qwen3-4B
- Method: QLoRA (4-bit quantization)
- LoRA Rank: 16
- LoRA Alpha: 16
- Target Modules: q_proj, k_proj, v_proj, o_proj

### Training Parameters
- Batch Size: 2 per device
- Gradient Accumulation: 4 steps
- Learning Rate: 2e-4
- Max Steps: 1000
- Warmup Steps: 100
- Optimizer: AdamW 8-bit

### Dataset
- Source: TuringEnterprises/Turing-Open-Reasoning
- Format: Chat template with system/user/assistant messages
- Focus: Multi-step reasoning tasks

## Output

Training produces:

```
src/train/
├── checkpoints/           # Model checkpoints
│   ├── checkpoint-500/
│   └── checkpoint-1000/
├── logs/                  # Training logs
│   └── tensorboard/
└── final_model/           # Final merged model
```

## Commands

### Start Training
```bash
python train.py
```

### Resume from Checkpoint
```bash
python train.py --resume_from_checkpoint checkpoints/checkpoint-500
```

### Monitor Training
```bash
tensorboard --logdir logs/tensorboard
```

### Push Model to HuggingFace Hub
```bash
python train.py --push_to_hub --hub_model_id ashutosh2211/qwen3-4b-reasonforge
```

## Training Time

With a single A10G GPU (24GB):
- Time per step: ~3-4 seconds
- Total training (1000 steps): ~1 hour
- Memory usage: ~18GB VRAM

## Model Evaluation

After training, test the model:

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    "ashutosh2211/qwen3-4b-reasonforge",
    max_seq_length=2048,
    load_in_4bit=True
)

messages = [
    {"role": "user", "content": "Solve: If x + 5 = 12, what is x?"}
]

inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    return_tensors="pt"
).to("cuda")

outputs = model.generate(inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0]))
```

## Key Files

- `train.py` - Main training script
- `requirements.txt` - Python dependencies
- `config/` - Training configuration files

## Next Steps

After training is complete:
1. Test model quality with sample reasoning tasks
2. Push model to HuggingFace Hub
3. Deploy using the serving infrastructure (see [../serve/](../serve/))
