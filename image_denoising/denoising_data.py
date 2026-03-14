__all__ = ["ImageDataset"]  # 指定当使用`from xxx import *`时可以被导入的对象名

from PIL import Image  # pyright: ignore[reportMissingImports]  # 导入PIL库中的Image模块用于图片处理
import os  # 导入os库用于文件和目录的操作
from torch.utils.data import Dataset  # pyright: ignore[reportMissingImports]  # 导入PyTorch的数据集基类
import denoising_config  # 导入配置文件denoising_config，其中包含超参数等设定
import torch  # pyright: ignore[reportMissingImports]  # 导入torch库，用于张量操作
import re  # 导入正则表达式库，用于字符串处理和排序


def sorted_alphanumeric(data):
    """按字母数字混合顺序对文件名进行排序"""
    convert = lambda text: int(text) if text.isdigit() else text.lower()
    alphanum_key = lambda key: [convert(c) for c in re.split('([0-9]+)', key)]
    return sorted(data, key=alphanum_key)


class ImageDataset(Dataset):
    def __init__(self, main_dir, transform=None):
        self.main_dir = main_dir
        self.transform = transform
        self.all_imgs = sorted_alphanumeric(os.listdir(main_dir))

    def __len__(self):
        return len(self.all_imgs)

    def __getitem__(self, idx):
        img_loc = os.path.join(self.main_dir, self.all_imgs[idx])
        image = Image.open(img_loc).convert("RGB")

        if self.transform is not None:
            tensor_image = self.transform(image)
        else:
            raise ValueError("transform参数不能为None，需指定预处理方法")

        noisy_imgs = tensor_image + denoising_config.NOISE_FACTOR * torch.randn(*tensor_image.shape)
        noisy_imgs = torch.clip(noisy_imgs, 0., 1.)

        return noisy_imgs, tensor_image
