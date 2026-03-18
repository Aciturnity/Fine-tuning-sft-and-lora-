import unsloth
import os
import re
import json
import random
import inspect
import tyro
from importlib import import_module
from unsloth import FastLanguageModel, FastModel
from loguru import logger
from datasets import concatenate_datasets
from trl import SFTTrainer, SFTConfig
from unsloth.chat_templates import train_on_responses_only
from aio.datasets.hfds_ext import TK_HFDataset
from aio.args import SFTArgs

args = tyro.cli(SFTArgs)

# 4bit pre quantized models we support for 4x faster downloading + no OOMs.
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=args.model,
    dtype=args.dtype,
    local_files_only=True,
    max_seq_length=8192,  # Choose any for long context!
    load_in_4bit=False,  # 4 bit quantization to reduce memory
    load_in_8bit=False,  # [NEW!] A bit more accurate, uses 2x memory
    full_finetuning=False,  # [NEW!] We have full finetuning now!
    trust_remote_code=False,
    # token = "hf_...", # use one if using gated models
)
# 【新增】强制卸载已有 LoRA（若存在）
if hasattr(model, "peft_config") and model.peft_config is not None:
    model = model.unload_peft_weights()  # Unsloth 提供的“卸载 LoRA”方法
    print("已卸载旧 LoRA 适配器，准备绑定新参数")
print(model)


def import_data(args: SFTArgs):
    train_dss, eval_dss = [], []
    for dataset, w in args.train_datasets:
        module = re.sub('/', '.', dataset.strip('/'))
        module = 'aio.datasets.' + module
        module = import_module(module)
        ds = module.Dataset().get_train(w)
        train_dss.append(ds)

    train_dss = concatenate_datasets(train_dss).shuffle(seed=42)
    train_dss = TK_HFDataset(train_dss)
    return train_dss, eval_dss


def formatting_func(example):
    # plain = {k: example[k][0:2] for k in example}
    # print(json.dumps(plain, ensure_ascii=False, indent=2))
    # #print(len(plain['prompts']), len(plain['responses']))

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
    train_ds, eval_ds = import_data(args)

    logger.info(args.to_dict())
    logger.info(f"train_ds: {len(train_ds)}")

    keys = inspect.signature(FastLanguageModel.get_peft_model).parameters.keys()
    logger.info(f"keys: {keys}")

    # Do model patching and add fast LoRA weights
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.rank,
        target_modules=args.target_modules,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,  # Supports any, but = 0 is optimized
        bias=args.bias,  # Supports any, but = "none" is optimized
        # [NEW] "unsloth" uses 30% less VRAM, fits 2x larger batch sizes!
        layers_to_transform=args.layers_to_transform,
        use_gradient_checkpointing=args.use_gradient_checkpointing,  # True or "unsloth" for very long context
        max_seq_length=args.max_seq_length,
        use_rslora=args.use_rslora,  # We support rank stabilized LoRA
        loftq_config=None,  # And LoftQ
    )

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
    # trainer = train_on_responses_only(
    #     trainer,
    #     instruction_part="<|im_start|>user\n",
    #     response_part="<|im_start|>assistant\n",
    # )
    trainer.train()

    merged_hf_path = args.output_dir + '/checkpoint-full'
    model.save_pretrained_merged(merged_hf_path, tokenizer, save_method="merged_16bit")
