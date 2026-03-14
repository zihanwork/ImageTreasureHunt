import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import torch
import classification_model
import classification_engine
import torchvision.transforms as T
import classification_data
import classification_config
import numpy as np
from tqdm import tqdm
import torch.nn as nn
import torch.optim as optim
from common import utils


if __name__ == "__main__":
    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    print("设置训练分类模型的随机数种子, seed = {}".format(classification_config.SEED))
    utils.seed_everything(classification_config.SEED)

    transforms = T.Compose([
        T.Resize((64, 64)),
        T.ToTensor()
    ])

    print("------------ 正在创建数据集 ------------")
    full_dataset = classification_data.ImageDataset(
        classification_config.IMG_PATH,
        classification_config.FASHION_LABELS_PATH,
        transforms
    )

    train_size = int(classification_config.TRAIN_RATIO * len(full_dataset))
    val_size = len(full_dataset) - train_size

    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )

    print("------------ 数据集创建完成 ------------")
    print("------------ 创建数据加载器 ------------")

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=classification_config.TRAIN_BATCH_SIZE,
        shuffle=True,
        drop_last=True
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=classification_config.TEST_BATCH_SIZE
    )

    full_loader = torch.utils.data.DataLoader(
        full_dataset,
        batch_size=classification_config.FULL_BATCH_SIZE
    )

    print("------------ 数据加载器创建完成 ------------")

    loss_fn = nn.CrossEntropyLoss()
    classifier = classification_model.Classifier()
    classifier.to(device)
    optimizer = optim.AdamW(classifier.parameters(), lr=classification_config.LEARNING_RATE)

    min_loss = 9999

    print("------------ 开始训练 ------------")
    for epoch in tqdm(range(classification_config.EPOCHS)):
        train_loss = classification_engine.train_step(
            classifier, train_loader, loss_fn, optimizer, device=device
        )
        print(f"\n----------> Epochs = {epoch + 1}, Training Loss : {train_loss} <----------")

        val_loss = classification_engine.val_step(
            classifier, val_loader, loss_fn, device=device
        )

        if val_loss < min_loss:
            print("验证集的损失减小了，保存新的最好的模型。")
            min_loss = val_loss
            torch.save(classifier.state_dict(), classification_config.CLASSIFIER_MODEL_NAME)
        else:
            print("验证集的损失没有减小，不保存模型。")

        print(f"Epochs = {epoch + 1}, Validation Loss : {val_loss}")

    print("\n==========> 训练结束 <==========\n")
