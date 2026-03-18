import unsloth
import os
import re
import torch
import inspect
import tyro
from importlib import import_module
from unsloth import FastLanguageModel
from loguru import logger
from datasets import concatenate_datasets
from trl import SFTTrainer, SFTConfig
from unsloth.chat_templates import train_on_responses_only
from aio.datasets.hfds_ext import TK_HFDataset
from aio.args import SFTArgs
from aio.datasets.public.common.selfcog import Dataset

# llama-factory
# deepspeed

args = tyro.cli(SFTArgs)

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=args.model,
    dtype=torch.bfloat16,
    local_files_only=True,
    max_seq_length=args.max_seq_length,  # Choose any for long context!
    load_in_4bit=False,
    load_in_8bit=False,
)


def formatting_func(example):
    # 用户输入：<|im_start|>user\n你是？<|im_end|><|im_start|>assistant\n
    # 模型输出：\n我是kunkun，..<|im_end|>

    prompts = []
    for p, r in zip(example['prompts'], example['responses']):
        p = [p] if isinstance(p, dict) else p
        r = [r] if isinstance(r, dict) else r
        messages = p + r
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        prompts.append(prompt.strip())

    #print(prompts[0:2])

    return prompts


if __name__ == '__main__':
    train_ds = Dataset().get_train()
    train_ds[0].pprint()

    # Do model patching and add fast LoRA weights
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        max_seq_length=args.max_seq_length,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
    )

    # 透传逻辑
    sft_keys = inspect.signature(SFTConfig).parameters.keys()
    sft_args = {k: v for k, v in args.to_dict().items() if k in sft_keys}
    logger.info(f"sft_args: {sft_args}")

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_ds,
        formatting_func=formatting_func,
        tokenizer=tokenizer,
        args=SFTConfig(**sft_args),
    )

    trainer.train()

    merged_hf_path = args.output_dir + '/checkpoint-full'
    model.save_pretrained_merged(merged_hf_path, tokenizer, save_method="merged_16bit")
