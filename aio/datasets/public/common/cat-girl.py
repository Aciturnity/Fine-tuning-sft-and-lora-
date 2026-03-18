from aio.datasets.hfds_ext import HFDSLoader
from aio import hf_get_or_download
from datasets import load_dataset
import json
import os


class Dataset(HFDSLoader):
    def __init__(
        self,
        download_mode: str = "reuse_cache_if_exists",
        version: str = "v1",  # v1/v2/v2-qwen3
        **kwargs,
    ) -> None:
        # 获取数据集路径
        data_path = hf_get_or_download('kxdw2580/catgirl-dataset', repo_type="dataset")
        
        # 加载数据集
        self.dataset = load_dataset(
            'json',
            data_files=os.path.join(data_path, version, 'catgirl.json'),
            cache_dir='/root/shared-nvme/users/llm_2022/s009/.cache/huggingface/hub/tmp/catgirl-dataset',
            download_mode=download_mode,
        )

        # 获取训练集数据
        data = self.dataset['train']
        a, b, n = int(len(data) * 0.8), int(len(data) * 0.9), len(data)

        # 划分数据集
        self.train = data.select(range(0, a))
        self.test = data.select(range(a, b))
        self.validation = data.select(range(b, n))

    def process_data(self, sample: dict, phase: str) -> dict:
        return {
            'prompts': [{
                'role': 'user',
                'content': sample['instruction']
            }],
            'responses': [{
                'role': 'assistant',
                'content': sample['output']
            }],
        }


if __name__ == '__main__':
    # 测试加载v1版本
    ds = Dataset(version="v1").get_train()
    ds[0].pprint()