import argparse
import torch
from pathlib import Path
from typing import List, Tuple, Any
from dataclasses import dataclass, field, asdict
from aio import hf_get_or_download


@dataclass
class SFTArgs:
    model: str = 'Qwen/Qwen3-8B'
    dtype: str = torch.bfloat16
    max_seq_length: int = 8192
    random_state: int = 3407
    train_datasets: List[Tuple[str, float]] = field(default_factory=lambda: [
        ('public/common/selfcog', 1.0),
        ('public/common/retarded_bar', 1.0),
        ('public/common/ruozhiba', 1.0),
        # ('public/common/HC3-Chinese', 1.0),
        #('public/emotion/cei', 1.0),
        #('public/emotion/lccc', 0.01),
        #('public/emotion/mtchat800k', 0.01),
    ])

    # --------- sft lora args ---------
    rank: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    bias: str = 'none'
    use_rslora: bool = False
    loftq_config: str = None
    use_gradient_checkpointing: str | bool = 'unsloth'
    layers_to_transform: List[int] | None = None
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

    # --------- training args ---------
    dataset_num_proc: int = 8
    packing: bool = True
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 24
    gradient_accumulation_steps: int = 1
    lr_scheduler_type: str = 'cosine'
    warmup_steps: int = 100
    warmup_ratio: float = 0.05
    learning_rate: float = 2e-5
    max_grad_norm: float = 1.0
    train_on_responses_only: bool = True

    # --------- logging & saving args ---------
    max_steps: int = -1
    save_strategy: str = 'epoch'
    save_steps: int = 500
    save_total_limit: int = 2
    logging_steps: int = 25
    output_dir: str = 'checkpoints/sft'
    optim: str = 'adamw_torch_fused'

    # --------- precision args ---------
    seed: int = 3407
    bf16: bool = True
    fp16: bool = False

    def __post_init__(self):
        if not Path(self.model).exists():
            self.model = hf_get_or_download(self.model)

    def to_dict(self):
        return asdict(self)


@dataclass
class ServerArgs:

    # --------- global inference setting ---------
    model: str = 'Qwen/Qwen3-8B'
    dtype: str = "bfloat16"
    max_model_len: int = 8192
    seed: int = 42
    task: str = 'generate'
    batch_size: int = 8
    enable_thinking: bool = False
    device: str = 'cuda:1'

    # --------- hf inference args ---------
    attn_implementation: str = 'eager'
    trust_remote_code: bool = True
    load_in_8bit: bool = False
    load_in_4bit: bool = False

    # --------- vllm inference args ---------
    kv_cache_dtype: str = "auto"
    gpu_memory_utilization: float = 0.50
    swap_space: int = 16
    attention_backend: str = "flashinfer"
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    data_parallel_size: int = 1
    enable_chunked_prefill: bool = False
    max_num_seqs: int = 32
    max_num_batched_tokens: int = 16384
    enable_prefix_caching: bool = True
    block_size: int = 64
    use_v2_block_manager: bool = True
    enforce_eager: bool = False

    # --------- vllm + hf sampling args ---------
    stop: list[str] = field(default_factory=lambda: ["<|im_end|>", "<|endoftext|>"])
    max_tokens: int = 8192
    max_new_tokens: int = 8192
    num_beams: int = 1  # 1 for greedy, 2,3,... for beam search
    temperature: float = 0.7
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    top_p: float = 0.9
    top_k: int = 50
    logprobs: int | None = None
    prompt_logprobs: int | None = None
    skip_special_tokens: bool = False
    include_stop_str_in_output: bool = True
    n: int = 1  # number of outputs to sample
    guided_decoding: Any = None

    # --------- http remote server args ---------
    host: str = '0.0.0.0'
    port: int = 8081
    max_batch_size: int = 4
    timeout: int = 10
    max_wait_time: int = 10
    num_workers: int = 1
    cuda_devices: str = '0'
    endpoint: str = "/chat"

    def __post_init__(self):
        if not Path(self.model).exists():
            self.model = hf_get_or_download(self.model)

    def set_params(self, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)

        return self

    def to_dict(self):
        return asdict(self)


if __name__ == '__main__':
    import tyro
    args = tyro.cli(SFTArgs)

    print(args)
