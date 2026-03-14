import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import torch
import denoising_model
import denoising_engine
import torchvision.transforms as T
import denoising_data
import denoising_config
import numpy as np
from tqdm import tqdm
import torch.nn as nn
import torch.optim as optim
from common import utils


def test(denoiser, val_loader, device):
    import matplotlib.pyplot as plt

    dataiter = iter(val_loader)
    noisy_images, original_images = next(dataiter)

    denoiser = denoiser.to(device)
    noisy_images = noisy_images.to(device)

    output = denoiser(noisy_images)

    noisy_images = noisy_images.cpu().numpy()
    noisy_images = np.moveaxis(noisy_images, 1, -1)

    output = output.view(denoising_config.TEST_BATCH_SIZE, 3, 68, 68)
    output = output.detach().cpu().numpy()
    output = np.moveaxis(output, 1, -1)

    original_images = original_images.cpu().numpy().transpose((0, 2, 3, 1))

    fig, axes = plt.subplots(nrows=3, ncols=10, sharex=True, sharey=True, figsize=(25, 4))
    for imgs, row in zip([noisy_images, original_images, output], axes):
        for img, ax in zip(imgs, row):
            ax.imshow(np.squeeze(img))
            ax.get_xaxis().set_visible(False)
            ax.get_yaxis().set_visible(False)
    plt.show()


if __name__ == "__main__":
    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    print("设置训练去噪模型的随机数种子, seed = {}".format(denoising_config.SEED))
    utils.seed_everything(denoising_config.SEED)

    transforms = T.Compose([T.Resize((68, 68)), T.ToTensor()])

    print("------------ 正在创建数据集 ------------")
    full_dataset = denoising_data.ImageDataset(denoising_config.IMG_PATH, transforms)

    train_size = int(denoising_config.TRAIN_RATIO * len(full_dataset))
    val_size = len(full_dataset) - train_size

    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )

    print("------------ 数据集创建完成 ------------")
    print("------------ 创建数据加载器 ------------")

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=denoising_config.TRAIN_BATCH_SIZE,
        shuffle=True,
        drop_last=True
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=denoising_config.TEST_BATCH_SIZE
    )

    print("------------ 数据加载器创建完成 ------------")

    denoiser = denoising_model.ConvDenoiser()
    loss_fn = nn.MSELoss()
    denoiser.to(device)
    optimizer = torch.optim.Adam(denoiser.parameters(), lr=denoising_config.LEARNING_RATE)

    min_loss = 9999

    print("------------ 开始训练 ------------")
    for epoch in tqdm(range(denoising_config.EPOCHS)):
        train_loss = denoising_engine.train_step(
            denoiser, train_loader, loss_fn, optimizer, device=device
        )
        print(f"\n----------> Epochs = {epoch + 1}, Training Loss : {train_loss} <----------")

        val_loss = denoising_engine.val_step(
            denoiser, val_loader, loss_fn, device=device
        )

        if val_loss < min_loss:
            print("验证集的损失减小了，保存新的最好的模型。")
            min_loss = val_loss
            torch.save(denoiser.state_dict(), denoising_config.DENOISER_MODEL_NAME)
        else:
            print("验证集的损失没有减小，不保存模型。")

        print(f"Epochs = {epoch + 1}, Validation Loss : {val_loss}")

    print("\n==========> 训练结束 <==========\n")

    print("本次训练的去噪模型测试结果如下")
    test(denoiser, val_loader, device)

    print("================> 从磁盘加载模型 <================")
    load_denoiser = denoising_model.ConvDenoiser()
    load_denoiser.load_state_dict(torch.load(denoising_config.DENOISER_MODEL_NAME, map_location=device))
    load_denoiser.to(device)
    print("从磁盘加载的去噪模型测试结果如下")
    test(load_denoiser, val_loader, device)
