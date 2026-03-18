# 大模型微调项目

基于 Unsloth + TRL 的大语言模型微调框架，支持 SFT（监督微调）和 LoRA 微调，并提供高性能推理服务。

## 项目结构

```
大模型微调/
├── aio/                          # 主模块
│   ├── __init__.py               # 模块初始化，包含模型下载工具
│   ├── args.py                   # 参数配置（SFTArgs, ServerArgs）
│   ├── datasets/                 # 数据集模块
│   │   ├── hfds_ext.py           # HuggingFace 数据集扩展类
│   │   └── public/common/        # 公共数据集
│   │       ├── selfcog.py        # 自我认知数据集
│   │       ├── ruozhiba.py       # 弱智吧数据集
│   │       ├── retarded_bar.py   # 弱智吧数据集（别名）
│   │       └── ...
│   ├── experiment/               # 实验脚本
│   │   ├── run_sft.py            # SFT 训练脚本
│   │   └── run_lora.py           # LoRA 微调脚本
│   ├── remote/                   # 远程服务
│   │   └── openai.py             # OpenAI 兼容的 API 服务
│   └── utils/                    # 工具模块
│       └── inference.py          # 推理引擎封装
├── scripts/                      # 测试脚本
│   ├── test_load.py              # 模型加载测试
│   └── test_vllm.sh              # vLLM 测试脚本
└── README.md
```

## 功能特性

- **SFT 训练**: 支持全参数微调和 LoRA 微调
- **高性能推理**: 支持 HuggingFace 原生推理和 vLLM 加速推理
- **异步服务**: 提供兼容 OpenAI API 的流式推理服务
- **数据集管理**: 支持多种数据集格式，方便扩展

## 环境要求

- Python 3.10+
- CUDA 11.8+
- PyTorch 2.0+

## 安装依赖

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install unsloth
pip install transformers datasets trl vllm
pip install tyro loguru fastapi uvicorn
```

## 快速开始

### 1. 配置环境变量

```bash
export HF_TOKEN="your_huggingface_token"
```

### 2. SFT 训练

```bash
python -m aio.experiment.run_sft \
    --model Qwen/Qwen3-8B \
    --output-dir checkpoints/sft \
    --num-train-epochs 3 \
    --learning-rate 2e-5 \
    --per-device-train-batch-size 24
```

### 3. LoRA 微调

```bash
python -m aio.experiment.run_lora \
    --model Qwen/Qwen3-8B \
    --rank 16 \
    --lora-alpha 16 \
    --output-dir checkpoints/lora
```

### 4. 启动推理服务

```bash
python -m aio.remote.openai \
    --model Qwen/Qwen3-8B \
    --host 0.0.0.0 \
    --port 8081
```

## API 使用示例

启动服务后，可以使用 OpenAI 兼容的 API 进行调用：

```python
import openai

client = openai.OpenAI(
    base_url="http://localhost:8081/v1",
    api_key="dummy"
)

response = client.chat.completions.create(
    model="llm",
    messages=[
        {"role": "user", "content": "你好，请介绍一下你自己"}
    ],
    stream=True
)

for chunk in response:
    print(chunk.choices[0].delta.content, end="", flush=True)
```

## 参数配置

### SFTArgs - 训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `model` | `Qwen/Qwen3-8B` | 基础模型路径 |
| `max_seq_length` | `8192` | 最大序列长度 |
| `rank` | `16` | LoRA 秩 |
| `lora_alpha` | `16` | LoRA alpha 参数 |
| `learning_rate` | `2e-5` | 学习率 |
| `num_train_epochs` | `3` | 训练轮数 |
| `per_device_train_batch_size` | `24` | 单卡批次大小 |
| `output_dir` | `checkpoints/sft` | 输出目录 |

### ServerArgs - 推理服务参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `model` | `Qwen/Qwen3-8B` | 模型路径 |
| `host` | `0.0.0.0` | 服务地址 |
| `port` | `8081` | 服务端口 |
| `max_model_len` | `8192` | 最大模型长度 |
| `gpu_memory_utilization` | `0.50` | GPU 显存利用率 |
| `temperature` | `0.7` | 采样温度 |
| `top_p` | `0.9` | Top-p 采样 |
| `max_tokens` | `8192` | 最大生成 token 数 |

## 数据集格式

数据集需要包含 `prompts` 和 `responses` 字段：

```python
{
    'prompts': [
        {'role': 'user', 'content': '你好'}
    ],
    'responses': [
        {'role': 'assistant', 'content': '你好！有什么可以帮助你的吗？'}
    ]
}
```

## 推理引擎

项目提供三种推理引擎：

1. **HFEngine**: HuggingFace 原生推理引擎
2. **VLLMEngine**: vLLM 同步推理引擎（高性能）
3. **AsyncVLLMEngine**: vLLM 异步推理引擎（支持流式输出）

## 许可证

MIT License
