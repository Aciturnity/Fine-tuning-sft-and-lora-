#!/bin/bash

CUDA_VISIBLE_DEVICES=6 \
vllm serve ./checkpoints/sft/checkpoint-full \
	--host 0.0.0.0 \
	--port 27009 \
	--served-model-name llm \
	--max-model-len 2048 \
	--dtype half \
	--gpu-memory-utilization 0.85
	--log-level debug