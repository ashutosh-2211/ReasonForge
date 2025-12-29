"""Ray Serve vLLM deployment for ReasonForge"""
import os
import re
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from ray import serve
from vllm import LLM, SamplingParams
from langsmith.run_helpers import traceable

# FastAPI app
app = FastAPI(title="ReasonForge vLLM")

# Environment variables
MODEL_ID = os.getenv("MODEL_ID", "ashutosh2211/qwen3-4b-reasonforge")
GPU_MEMORY = float(os.getenv("VLLM_GPU_MEMORY_UTILIZATION", "0.90"))
MAX_LEN = int(os.getenv("VLLM_MAX_MODEL_LEN", "8192"))
TENSOR_PARALLEL = int(os.getenv("VLLM_TENSOR_PARALLEL_SIZE", "1"))


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: Optional[int] = 512
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9
    include_reasoning: Optional[bool] = True


class GenerateResponse(BaseModel):
    generated_text: str
    reasoning_steps: Optional[List[str]] = None
    metadata: Dict


@serve.deployment(
    num_replicas=1,
    autoscaling_config={
        "min_replicas": 1,
        "max_replicas": 4,
        "target_num_ongoing_requests_per_replica": 3,
    },
    ray_actor_options={"num_gpus": 1, "num_cpus": 4},
)
@serve.ingress(app)
class VLLMDeployment:
    def __init__(self):
        print(f"Loading model: {MODEL_ID}")
        self.llm = LLM(
            model=MODEL_ID,
            tensor_parallel_size=TENSOR_PARALLEL,
            gpu_memory_utilization=GPU_MEMORY,
            max_model_len=MAX_LEN,
            trust_remote_code=True,
            dtype="auto",
        )
        print(f"Model loaded successfully")

    @app.get("/health")
    async def health(self):
        return {
            "status": "healthy",
            "model": MODEL_ID,
            "tensor_parallel_size": TENSOR_PARALLEL,
        }

    @traceable(run_type="llm", name="qwen3-reasoning")
    @app.post("/generate", response_model=GenerateResponse)
    async def generate(self, request: GenerateRequest):
        try:
            sampling_params = SamplingParams(
                temperature=request.temperature,
                top_p=request.top_p,
                max_tokens=request.max_tokens,
            )

            outputs = self.llm.generate([request.prompt], sampling_params)
            text = outputs[0].outputs[0].text

            # Extract reasoning steps from <think> tags
            reasoning_steps = []
            final_answer = text

            if request.include_reasoning:
                matches = re.findall(r"<think>(.*?)</think>", text, re.DOTALL)
                if matches:
                    reasoning_steps = [s.strip() for s in matches]
                    final_answer = re.sub(
                        r"<think>.*?</think>", "", text, flags=re.DOTALL
                    ).strip()

            return GenerateResponse(
                generated_text=final_answer,
                reasoning_steps=reasoning_steps,
                metadata={
                    "model": MODEL_ID,
                    "temperature": request.temperature,
                    "num_reasoning_steps": len(reasoning_steps),
                },
            )

        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))


deployment = VLLMDeployment.bind()
