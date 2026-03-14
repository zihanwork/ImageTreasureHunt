__all__ = ["ImageDataset"]

from PIL import Image
import os
from torch.utils.data import Dataset
import pandas as pd
import classification_config
import re


def sorted_alphanumeric(data):
    """按字母数字混合顺序对文件名进行排序"""
    convert = lambda text: int(text) if text.isdigit() else text.lower()
    alphanum_key = lambda key: [convert(c) for c in re.split('([0-9]+)', key)]
    return sorted(data, key=alphanum_key)


class ImageDataset(Dataset):
    def __init__(self, main_dir, fashion_label_path, transform=None):
        self.main_dir = main_dir
        self.transform = transform
        self.all_imgs = sorted_alphanumeric(os.listdir(main_dir))
        self.classifications = pd.read_csv(fashion_label_path)
        self.label_dict = dict(zip(self.classifications['id'], self.classifications['target']))

    def __len__(self):
        return len(self.all_imgs)

    def __getitem__(self, idx):
        img_loc = os.path.join(self.main_dir, self.all_imgs[idx])
        image = Image.open(img_loc).convert("RGB")
        img_flag_id = self.label_dict[idx]

        if self.transform is not None:
            tensor_image = self.transform(image)
        else:
            raise RuntimeError("transform参数不能为None，需指定预处理方法")

        return tensor_image, img_flag_id
