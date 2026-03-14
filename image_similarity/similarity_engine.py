__all__ = ["train_step", "val_step", "create_embedding"]

import torch


def train_step(encoder, decoder, train_loader, loss_fn, optimizer, device):
    """执行一个完整的训练迭代，返回平均训练损失"""
    total_loss = 0
    num_batches = 0

    for train_img, target_img in train_loader:
        train_img = train_img.to(device)
        target_img = target_img.to(device)

        optimizer.zero_grad()
        enc_output = encoder(train_img)
        dec_output = decoder(enc_output)
        loss = loss_fn(dec_output, target_img)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


def val_step(encoder, decoder, val_loader, loss_fn, device):
    """执行验证步骤（不更新参数），返回平均验证损失"""
    total_loss = 0
    num_batches = 0

    with torch.no_grad():
        for train_img, target_img in val_loader:
            train_img = train_img.to(device)
            target_img = target_img.to(device)

            enc_output = encoder(train_img)
            dec_output = decoder(enc_output)
            loss = loss_fn(dec_output, target_img)

            total_loss += loss.item()
            num_batches += 1

    return total_loss / num_batches


def create_embedding(encoder, full_loader, embedding_dim, device):
    """使用编码器为整个数据集生成嵌入表示"""
    embedding = torch.empty(0)

    with torch.no_grad():
        for train_img, target_img in full_loader:
            train_img = train_img.to(device)
            enc_output = encoder(train_img).cpu()
            embedding = torch.cat((embedding, enc_output), 0)

    return embedding
