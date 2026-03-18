from aio.datasets.hfds_ext import HFDSLoader
from aio import hf_get_or_download
from datasets import load_dataset


class Dataset(HFDSLoader):

    def __init__(
        self,
        download_mode: str = "reuse_cache_if_exists",
        **kwargs,
    ) -> None:
        data_path = hf_get_or_download(' Hello-SimpleAI/HC3-Chinese', repo_type="dataset")
        self.dataset = load_dataset(
            data_path,
            cache_dir='/root/shared-nvme/users/llm_2022/s009/.cache/huggingface/hub/tmp/HC3-Chinese',
            download_mode=download_mode,
        )

        data = self.dataset['train']
        a, b, n = int(len(data) * 0.8), int(len(data) * 0.9), len(data)

        # split train val test
        self.train = data.select(range(0, a))
        self.test = data.select(range(a, b))
        self.validation = data.select(range(b, n))

    def process_data(self, sample: dict, phase: str) -> dict:
        data = {
            'prompts': [{
                'role': 'user',
                'content': sample['instruction']
            }],
            'responses': [{
                'role': 'assistant',
                'content': sample['output']
            }],
        }

        return data


if __name__ == '__main__':
    ds = Dataset().get_train()
    ds[0].pprint()
