import unsloth
import torch
import random
import numpy as np


# 锁定所有随机数
def set_seed(seed: int = 42):
    random.seed(seed)  # Python 内置随机数
    np.random.seed(seed)  # numpy 随机数
    torch.manual_seed(seed)  # torch CPU 随机数
    torch.cuda.manual_seed(seed)  # torch 当前GPU 随机数
    torch.cuda.manual_seed_all(seed)  # torch 所有GPU 随机数

    # 保证 cudnn 的确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 允许混合精度
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


set_seed(42)