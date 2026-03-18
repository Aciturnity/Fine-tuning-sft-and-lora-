import json
import asyncio
import traceback
import uuid
import traceback
from uvicorn.config import Config
from uvicorn.server import Server
from pydantic import BaseModel
from contextlib import asynccontextmanager
from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from typing import List, Optional, Union, Dict
from loguru import logger
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from aio.args import ServerArgs
from aio.utils.inference import AsyncVLLMEngine


# 1. Load model at startup (global engine instance)
# 2. Use vllm async engine for inference
@asynccontextmanager
async def lifespan(app: FastAPI):
    # ──── startup ────
    args = tyro.cli(ServerArgs)
    app.state.engine = await asyncio.to_thread(AsyncVLLMEngine, args)

    yield

    # ──── shutdown ────
    await asyncio.to_thread(app.state.engine.shutdown)


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "*"  # Allow all origins in development, should be restricted in production
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=86400,  # Cache time for preflight request results (seconds)
)


# Define request model
class MultimodalContent(BaseModel):
    type: str
    image_url: Optional[Dict[str, str]]
    text: Optional[str]


class Message(BaseModel):
    role: str
    content: Union[str, List[MultimodalContent]]


class ChatRequest(BaseModel):
    request_id: str = str(uuid.uuid4())
    messages: List[Message]
    model: str = "llm"
    temperature: float = 0.1
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    top_p: float = 1.0
    top_k: int = 10
    max_tokens: Optional[int] = 1000
    max_completion_tokens: Optional[int] = 1000
    skip_special_tokens: bool = False
    include_stop_str_in_output: bool = True
    stop_tokens: list[str] = ["<|im_end|>", "<|endoftext|>"]
    seed: int = 42


# 使用量查询接口
@app.get("/v1/usage")
async def get_usage():
    return {
        "total_usage": 100  # 示例数据
    }


# 订阅信息接口
@app.get("/v1/subscription")
async def get_subscription():
    return {
        "hard_limit_usd": 100.0  # 示例数据
    }


# 聊天接口
@app.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest):
    engine: AsyncVLLMEngine = app.state.engine

    try:
        return StreamingResponse(
            stream_chat_response(engine, request),
            media_type="text/event-stream",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 流式响应生成器
async def stream_chat_response(engine: AsyncVLLMEngine, request: ChatRequest):
    try:
        logger.info(json.dumps(request.model_dump(), indent=2, ensure_ascii=False))

        request_id = await engine.add_request(
            messages=[m.model_dump() for m in request.messages],
            temperature=request.temperature,
            repetition_penalty=request.repetition_penalty,
            top_p=request.top_p,
            top_k=request.top_k,
            max_tokens=request.max_tokens,
            stop=request.stop_tokens,
            skip_special_tokens=request.skip_special_tokens,
            include_stop_str_in_output=request.include_stop_str_in_output,
            frequency_penalty=request.frequency_penalty,
            presence_penalty=request.presence_penalty,
            seed=request.seed,
        )

        # 发送开始事件
        event_data = {"choices": [{"delta": {"role": "assistant"}}]}
        yield "data: " + json.dumps(event_data) + "\n\n"

        async for index, delta in engine.delta(request_id):
            if delta:
                # 确保每个块都是正确的SSE格式
                event_data = {
                    "choices": [{
                        "delta": {
                            "role": "assistant",
                            "content": delta
                        },
                        "index": index,
                        "finish_reason": None
                    }],
                    "id": request_id,
                    "model": request.model,
                    "object": "chat.completion.chunk"
                }
                yield "data: " + json.dumps(event_data) + "\n\n"

        # 发送结束事件
        event_data = {"choices": [{"delta": {}, "index": 0, "finish_reason": "stop"}]}
        yield "data: " + json.dumps(event_data) + "\n\n"
        yield "data: [DONE]\n\n"

    except Exception as e:
        logger.error(traceback.format_exc())
        error_data = {"error": str(e)}
        yield "data: " + json.dumps(error_data) + "\n\n"
        yield "data: [DONE]\n\n"


if __name__ == "__main__":
    import tyro
    args = tyro.cli(ServerArgs)
    print(args)
    http = Config(app, host=args.host, port=args.port)
    http = Server(config=http).run()
