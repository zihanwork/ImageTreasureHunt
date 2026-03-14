import numpy as np  # pyright: ignore[reportMissingImports]
import os
import torch  # pyright: ignore[reportMissingImports]
import random

def seed_everything(seed):
    """
    为了保证训练过程可复现，使用确定的随机数种子。
    对 torch, numpy 和 random 都使用相同的种子。
    """
    random.seed(seed)  # 为内置 random 模块设置随机数种子
    os.environ["PYTHONHASHSEED"] = str(seed)  # 设置 Python 哈希种子，保证 hash() 结果可复现
    np.random.seed(seed)  # 为 numpy 随机数生成器设置种子
    torch.manual_seed(seed)  # 为 CPU 上的 torch 设置种子
    torch.cuda.manual_seed(seed)  # 为所有的 GPU 设置种子
    torch.backends.cudnn.deterministic = True  # 保证 CUDA 卷积操作的确定性，禁用非确定算法
    torch.backends.cudnn.benchmark = False  # 设置为 False 防止 CUDNN 自动寻找最优算法导致结果波动
