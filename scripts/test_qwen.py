import os
import torch
from time import sleep
from transformers import AutoModelForCausalLM

if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = '7'
    path = os.path.expanduser('~/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/0060bc56d46589041c1048efd1a397421b1142b5/')
    model = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    )
    model.to('cuda')
    print(model)
    sleep(100)
