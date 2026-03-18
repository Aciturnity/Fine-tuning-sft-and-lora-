import json
import asyncio
import time
import torch
import uuid
import copy
import inspect
import numpy as np
import re
from itertools import dropwhile
from abc import ABC, abstractmethod
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLMEngine, AsyncLLMEngine
from vllm import SamplingParams
from vllm.outputs import CompletionOutput
from vllm.sampling_params import GuidedDecodingParams
from typing import List, Any
from collections import defaultdict
from loguru import logger
from dataclasses import asdict
from aio.args import ServerArgs


class Metric():

    def __init__(self, *args, **kwargs) -> None:
        self.dts = defaultdict(list)
        self.tokens = defaultdict(list)
        self.step_start = time.time()

    def update(self, key, n_tokens) -> Any:
        t = time.time()

        if key not in self.dts:
            self.dts[key] = [0]

        if key not in self.tokens:
            self.tokens[key] = [0]

        self.tokens[key].append(n_tokens)
        self.dts[key].append(t - self.step_start)

    def info(self) -> Any:
        ttfts, tpss = [], []
        for key in self.dts:
            ts = self.dts[key]
            tokens = self.tokens[key]
            ttfts.append(ts[-1] * 1000)
            tpss.append((tokens[-1] - tokens[1]) / (ts[-1] - ts[1]))

        logger.info(f"engine.ttft: {np.mean(ttfts):0.2f} ms")
        logger.info(f"engine.tps: {np.mean(tpss):0.2f} tokens/s")


class Engine(ABC):

    def __init__(self, args: ServerArgs, **kwargs) -> None:
        self.args = args.set_params(**kwargs)
        self.engine = None
        self.tokenizer = None
        self.image_tokenizer = None
        self.audio_tokenizer = None

    @abstractmethod
    def get_sampling_params(self, **kwargs):
        pass

    @abstractmethod
    def generate(self, prompts: List[str], **kwargs) -> List[Any]:
        pass

    @abstractmethod
    def get_probas(self, prompts: List[str], gen_texts: List[str], **kwargs) -> List[torch.Tensor]:
        pass

    def get_hidden_states(self, prompts: List[str], **kwargs) -> List[torch.Tensor]:
        pass

    def get_attentions(self, prompts: List[str], **kwargs) -> List[torch.Tensor]:
        pass

    def apply_chat_template(
        self,
        batchs: List[List[dict]],
        enable_thinking: bool = False,
    ) -> List[str]:
        prompts = [
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            ) for messages in batchs
        ]

        return prompts


class HFEngine(Engine):

    def __init__(self, args: ServerArgs, **kwargs) -> None:
        self.args = args.set_params(**kwargs)
        self.engine = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path=self.args.model,
            torch_dtype=torch.float16,
            device_map=args.device_map,
            trust_remote_code=args.trust_remote_code,
            load_in_8bit=args.load_in_8bit,
            load_in_4bit=args.load_in_4bit,
            attn_implementation=args.attn_implementation,
        )
        self.engine.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(self.args.model)

        assert self.tokenizer.pad_token_id != self.tokenizer.eos_token_id
        assert self.tokenizer.pad_token_id != self.tokenizer.bos_token_id

    def get_sampling_params(self, **kwargs):
        args = copy.deepcopy(self.args).set_params(**kwargs)
        sampling_params = {
            'max_length': args.max_tokens,
            'max_new_tokens': args.max_new_tokens,
            'temperature': args.temperature,
            'early_stopping': False,
            'num_beams': args.num_beams,
            'top_p': args.top_p,
            'top_k': args.top_k,
            'do_sample': True,
            'bos_token_id': self.tokenizer.bos_token_id,
            'eos_token_id': self.tokenizer.eos_token_id,
            'pad_token_id': self.tokenizer.pad_token_id,
            'repetition_penalty': args.repetition_penalty,
            'num_return_sequences': args.n,
        }

        logger.info(f"sampling_params: {sampling_params}")
        return sampling_params

    def generate(self, prompts: List[str], **kwargs) -> List[Any]:
        inputs = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            padding_side='left',
            max_length=self.args.max_model_len,
            return_tensors="pt",
            return_attention_mask=True,
            add_special_tokens=True,
        ).to(self.engine.device)

        print(inputs)

        sampling_params = self.get_sampling_params(**kwargs)
        n = sampling_params['num_return_sequences']
        pad_token = re.escape(self.tokenizer.pad_token)
        pad_token_id = self.tokenizer.pad_token_id

        with torch.no_grad():
            outputs = self.engine.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                use_cache=True,
                **sampling_params,
            )

        responses = []
        for i in range(len(prompts)):
            completions = []
            for k in range(n):
                l = inputs.input_ids.shape[1]
                gen_tokens = outputs[i + k * n][l:]
                gen_tokens = gen_tokens[gen_tokens != pad_token_id]

                text = self.tokenizer.decode(
                    gen_tokens,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=True,
                    spaces_between_special_tokens=True,
                )

                completions.append(
                    CompletionOutput(
                        index=k,
                        text=text,
                        token_ids=gen_tokens.cpu().tolist(),
                        cumulative_logprob=None,
                        finish_reason='stop',
                        logprobs=None,
                    ))

            responses.append(completions)

        return responses

    def get_probas(self, prompts: List[str], gen_texts: List[str], **kwargs) -> List[torch.Tensor]:
        pass

    def get_attentions(self, prompts: List[str], **kwargs) -> List[torch.Tensor]:
        inputs = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            padding_side='left',
            max_length=self.args.max_model_len,
            return_tensors="pt",
            return_attention_mask=True,
            add_special_tokens=True,
        ).to(self.engine.device)

        with torch.no_grad():
            outputs = self.engine(**inputs, output_attentions=True, use_cache=False)

        return outputs.attentions


class VLLMEngine(Engine):

    def __init__(self, args: ServerArgs, **kwargs) -> None:
        self.args = args.set_params(**kwargs)
        self.model = self.args.model
        self.engine_args = self.get_engine_args(args)
        self.engine = LLMEngine.from_engine_args(self.engine_args)
        self.tokenizer = self.engine.tokenizer.tokenizer

    def get_engine_args(self, args: ServerArgs, enabled_async: bool = False):
        if enabled_async:
            from vllm import AsyncEngineArgs as EngineArgs
        else:
            from vllm import EngineArgs

        engine_keys = inspect.signature(EngineArgs).parameters.keys()
        engine_args = {k: v for k, v in args.to_dict().items() if k in engine_keys}
        engine_args = EngineArgs(**engine_args)

        logger.info(f"engine_args: {engine_args}")

        return engine_args

    def get_sampling_params(self, **kwargs):
        guided_decoding = kwargs.get('guided_decoding', None)
        args = copy.deepcopy(self.args).set_params(**kwargs)
        sampling_keys = inspect.signature(SamplingParams).parameters.keys()
        sampling_args = {k: v for k, v in args.to_dict().items() if k in sampling_keys}
        sampling_params = SamplingParams(**sampling_args, guided_decoding=guided_decoding)

        logger.info(f"sampling_params: {sampling_params}")

        return sampling_params

    def add_request(self, prompts: List[str], **kwargs) -> List[str]:
        # lstrip bos_token because vllm will add it.
        if self.tokenizer.bos_token:
            prompts = [prompt.lstrip(self.tokenizer.bos_token) for prompt in prompts]

        # add dummy request to start prefilling kv-cache
        dummy_params = self.get_sampling_params(max_tokens=1)
        self.engine.add_request('req_dummy', 'dummy', dummy_params)

        sampling_params = self.get_sampling_params(**kwargs)

        request_id_list = []
        for prompt in prompts:
            request_id = "req_" + str(uuid.uuid4())
            request_id_list.append(request_id)
            self.engine.add_request(request_id, prompt, sampling_params)

        return request_id_list

    def generate(self, prompts: List[str], **kwargs) -> List[Any]:
        request_id_list = self.add_request(prompts, **kwargs)
        n = kwargs.get('n', None) or self.args.n

        outputs, count = defaultdict(list), 0
        while self.engine.has_unfinished_requests():
            request_outputs = self.engine.step()

            for req_out in request_outputs:
                if req_out.request_id not in request_id_list:
                    continue
                for output in req_out.outputs:
                    if output.finish_reason:
                        outputs[req_out.request_id].append(output)
                        count += 1

                if count == len(prompts) * n:
                    break

        outputs = [outputs[req_id] for req_id in request_id_list]
        outputs = [sorted(output, key=lambda x: x.index) for output in outputs]

        return outputs

    def get_probas(self, prompts: List[str], gen_texts: List[str] = None, **kwargs) -> List[np.ndarray]:
        if not gen_texts:
            return []

        gen_token_ids = self.tokenizer(gen_texts)
        print(gen_token_ids)

        cmpl_prompts = []
        for prompt in prompts:
            for gen_text in gen_texts:
                cmpl_prompts.append(prompt + gen_text)

        request_id_list = self.add_request(cmpl_prompts, prompt_logprobs=0, max_tokens=1)

        outputs = {}
        while self.engine.has_unfinished_requests():
            request_outputs = self.engine.step()

            for req_out in request_outputs:
                if req_out.request_id not in request_id_list:
                    continue
                prompt_logprobs = req_out.prompt_logprobs
                outputs[req_out.request_id] = prompt_logprobs

            if all([rid in outputs for rid in request_id_list]):
                break

        cum_logprobs = []

        shift = 0
        for prompt in prompts:
            choice_logprobs = []
            for gen_token_id in gen_token_ids['input_ids']:
                logprobs = outputs[request_id_list[shift]]
                l = len(gen_token_id) or 1
                logprobs = [lp.logprob for klp in logprobs[-l:] for k, lp in klp.items()]
                choice_logprobs.append(sum(logprobs))
                shift += 1

            cum_logprobs.append(choice_logprobs)

        return np.array(cum_logprobs)


class AsyncVLLMEngine(VLLMEngine):

    def __init__(self, args: ServerArgs, **kwargs):
        self.args = args.set_params(**kwargs)
        self.engine_args = self.get_engine_args(args, enabled_async=True)
        self.engine = AsyncLLMEngine.from_engine_args(self.engine_args)
        self.tokenizer = None
        self.q = {}

    async def add_request(self, messages: List[dict], **kwargs) -> str:
        if self.tokenizer is None:
            self.tokenizer = await self.engine.get_tokenizer()

        request_id = f"vllm-chatcmpl-{uuid.uuid4()}"
        sampling_params = self.get_sampling_params(**kwargs)

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.args.enable_thinking,
        )

        # lstrip bos_token because vllm will add it.
        if self.tokenizer.bos_token:
            prompt = prompt.lstrip(self.tokenizer.bos_token)

        logger.info(f"prompt: {repr(prompt)}")

        if request_id not in self.q:
            self.q[request_id] = asyncio.Queue()

        async def generator():
            async for req_out in self.engine.generate(prompt, sampling_params, request_id):
                if req_out is not None:
                    await self.q[request_id].put(req_out)
            # ending flag
            await self.q[request_id].put(None)

        asyncio.create_task(generator())

        return request_id

    async def delta(self, request_id: str) -> Any:
        last_texts = defaultdict(str)
        while True:
            req_out = await self.q[request_id].get()
            if req_out is None:
                break

            for output in req_out.outputs:
                delta = output.text[len(last_texts[output.index]):]
                last_texts[output.index] = output.text
                yield output.index, delta

    async def shutdown(self) -> None:
        await self.engine.shutdown()
