import random
import os
from datasets import load_dataset
from jinja2 import Template
from typing import List
from aio.datasets.hfds_ext import HFDSLoader
from aio import hf_get_or_download


class Dataset(HFDSLoader):

    def __init__(
        self,
        download_mode="reuse_cache_if_exists",
        **kwargs,
    ) -> None:
        """
        初始化数据集加载器
        
        Args:
            cache_dir: 指定缓存目录，默认使用 huggingface 默认缓存目录
            download_mode: 下载模式，默认为 "reuse_cache_if_exists" 优先使用缓存
        """
        data_path = hf_get_or_download('modelscope/self-cognition', repo_type="dataset")

        # 优先从缓存加载，避免重新下载
        self.dataset = load_dataset(
            path=data_path,
            cache_dir='/root/shared-nvme/users/llm_2022/s009/.cache/huggingface/hub/tmp/self-cognition',
            download_mode=download_mode  # "reuse_cache_if_exists" 或 "force_redownload"
        )

        self.train = self.dataset['train']
        self.test = self.dataset['train']

    def process_data(self, sample: dict, phase: str = 'train') -> dict:
        template = Template(sample['response'])
        response = template.render(
            NAME='kunkun',
            AUTHOR='练习时长两年半的个人练习生',
        )

        data = {
            'prompts': [{
                'role': 'user',
                'content': sample['query']
            }],
            'responses': [{
                'role': 'assistant',
                'content': response
            }],
        }

        return data


if __name__ == '__main__':
    dataset = Dataset().get_train()
    dataset[0].pprint()
