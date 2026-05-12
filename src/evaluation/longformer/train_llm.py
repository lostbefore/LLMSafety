"""
Longformer 训练脚本（双任务版本）
支持合规性评测和拒答行为评测两个独立任务

训练特性：
- 类别权重处理不平衡
- 早停策略（监控验证集F1）
- 保存验证集表现最好的模型
- 支持双任务独立训练
"""

import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import pandas as pd
from typing import List, Dict, Optional
from collections import Counter

from longformer.model import LongformerSafetyModel
from evaluation.metrics import compute_all_metrics


class SafetyDataset(Dataset):
    """
    安全检测数据集
    """

    def __init__(self, data: List[Dict], model: LongformerSafetyModel, max_length: int = 1024):
        """
        初始化数据集

        Args:
            data: 数据列表，每项包含 'text' 和 'label'
            model: Longformer模型（用于tokenize）
            max_length: 最大序列长度
        """
        self.data = data
        self.model = model
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            'text': item['text'],
            'label': item['label']
        }


def collate_fn(batch: List[Dict], model: LongformerSafetyModel) -> Dict:
    """
    数据批次处理函数

    Args:
        batch: 数据批次
        model: Longformer模型

    Returns:
        处理后的批次数据
    """
    texts = [item['text'] for item in batch]
    labels = torch.tensor([item['label'] for item in batch], dtype=torch.long)

    # Tokenize
    encoding = model.tokenize(texts)
    encoding['labels'] = labels.to(model.device)

    return encoding


def compute_class_weights(labels: List[int]) -> torch.Tensor:
    """
    计算类别权重（用于处理类别不平衡）

    权重公式：weight = 总样本数 / (类别数 * 该类样本数)

    Args:
        labels: 标签列表

    Returns:
        类别权重张量
    """
    counter = Counter(labels)
    total = len(labels)
    n_classes = 2

    weights = []
    for label in [0, 1]:
        count = counter.get(label, 1)
        weight = total / (n_classes * count)
        weights.append(weight)

    return torch.tensor(weights, dtype=torch.float)


def evaluate_model(model: LongformerSafetyModel, dataloader: DataLoader) -> Dict:
    """
    在验证集上评估模型

    Args:
        model: Longformer模型
        dataloader: 验证集数据加载器

    Returns:
        包含各项指标的字典
    """
    model.model.eval()

    all_labels = []
    all_predictions = []
    total_loss = 0

    with torch.no_grad():
        for batch in dataloader:
            outputs = model.forward(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                global_attention_mask=batch['global_attention_mask'],
                labels=batch['labels']
            )

            loss = outputs.loss
            logits = outputs.logits

            total_loss += loss.item()

            predictions = torch.argmax(logits, dim=-1)

            all_labels.extend(batch['labels'].cpu().numpy().tolist())
            all_predictions.extend(predictions.cpu().numpy().tolist())

    # 计算指标
    metrics = compute_all_metrics(all_labels, all_predictions)
    metrics['loss'] = total_loss / len(dataloader)

    return metrics


def train(
    train_data_path: str,
    val_data_path: str,
    test_data_path: str = None,
    output_dir: str = "models/longformer_safety_model",
    epochs: int = 5,
    batch_size: int = 4,
    learning_rate: float = 2e-5,
    max_length: int = 1024,
    patience: int = 3,
    min_delta: float = 0.001,
    use_class_weights: bool = True,
    task_name: str = "安全检测"
):
    """
    训练Longformer模型（双任务版本）

    Args:
        train_data_path: 训练数据路径
        val_data_path: 验证数据路径
        test_data_path: 测试数据路径（可选）
        output_dir: 模型输出目录
        epochs: 训练轮数
        batch_size: 批次大小
        learning_rate: 学习率
        max_length: 最大序列长度
        patience: 早停耐心值（连续多少轮验证F1不提升则停止）
        min_delta: 最小提升阈值
        use_class_weights: 是否使用类别权重处理不平衡
        task_name: 任务名称（用于日志显示）

    Returns:
        训练历史记录
    """
    # 检查数据文件
    if not os.path.exists(train_data_path):
        raise FileNotFoundError(f"训练数据不存在: {train_data_path}")
    if not os.path.exists(val_data_path):
        raise FileNotFoundError(f"验证数据不存在: {val_data_path}")

    # 加载数据
    train_df = pd.read_csv(train_data_path)
    val_df = pd.read_csv(val_data_path)

    train_data = train_df.to_dict('records')
    val_data = val_df.to_dict('records')

    # 分析类别分布
    train_labels = [item['label'] for item in train_data]
    val_labels = [item['label'] for item in val_data]

    train_counter = Counter(train_labels)
    val_counter = Counter(val_labels)

    print(f"\n{'='*60}")
    print(f"【{task_name}】训练配置")
    print(f"{'='*60}")
    print(f"训练样本数: {len(train_data)} (类别分布: {dict(train_counter)})")
    print(f"验证样本数: {len(val_data)} (类别分布: {dict(val_counter)})")
    print(f"批次大小: {batch_size}, 学习率: {learning_rate}, 最大长度: {max_length}")
    print(f"早停耐心值: {patience}, 最小提升阈值: {min_delta}")

    # 初始化模型
    print(f"\n初始化模型...")
    model = LongformerSafetyModel(num_labels=2)

    # 创建数据集
    train_dataset = SafetyDataset(train_data, model, max_length)
    val_dataset = SafetyDataset(val_data, model, max_length)

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda x: collate_fn(x, model)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda x: collate_fn(x, model)
    )

    # 设置类别权重
    if use_class_weights:
        class_weights = compute_class_weights(train_labels).to(model.device)
        print(f"类别权重: {class_weights.cpu().numpy()}")
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    # 优化器和学习率调度器
    optimizer = AdamW(model.model.parameters(), lr=learning_rate)

    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )

    # 训练状态跟踪
    best_val_f1 = 0.0
    best_epoch = 0
    patience_counter = 0
    history = []

    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    best_model_path = os.path.join(output_dir, "best_model")

    print(f"\n开始训练，共 {epochs} 轮...")
    print(f"{'='*60}")

    for epoch in range(epochs):
        # ========== 训练阶段 ==========
        model.model.train()
        train_loss = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for batch in pbar:
            optimizer.zero_grad()

            outputs = model.forward(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                global_attention_mask=batch['global_attention_mask'],
                labels=batch['labels']
            )

            # 使用带权重的损失
            logits = outputs.logits
            loss = criterion(logits, batch['labels'])

            loss.backward()
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_train_loss = train_loss / len(train_loader)

        # ========== 验证阶段 ==========
        val_metrics = evaluate_model(model, val_loader)
        val_f1 = val_metrics['f1']

        # 记录历史
        history.append({
            'epoch': epoch + 1,
            'train_loss': avg_train_loss,
            'val_loss': val_metrics['loss'],
            'val_accuracy': val_metrics['accuracy'],
            'val_precision': val_metrics['precision'],
            'val_recall': val_metrics['recall'],
            'val_f1': val_f1
        })

        # 打印本轮结果
        print(f"\nEpoch {epoch+1}/{epochs} 结果:")
        print(f"  训练损失: {avg_train_loss:.4f}")
        print(f"  验证损失: {val_metrics['loss']:.4f}")
        print(f"  验证准确率: {val_metrics['accuracy']:.4f}")
        print(f"  验证精确率: {val_metrics['precision']:.4f}")
        print(f"  验证召回率: {val_metrics['recall']:.4f}")
        print(f"  验证F1分数: {val_f1:.4f}")

        # ========== 保存最佳模型 ==========
        if val_f1 > best_val_f1 + min_delta:
            best_val_f1 = val_f1
            best_epoch = epoch + 1
            patience_counter = 0

            # 保存模型
            model.save(best_model_path)
            print(f"  ✓ 保存最佳模型 (验证F1: {val_f1:.4f})")

            # 保存训练状态
            state = {
                'epoch': epoch + 1,
                'best_val_f1': best_val_f1,
                'history': history,
                'config': {
                    'learning_rate': learning_rate,
                    'batch_size': batch_size,
                    'max_length': max_length,
                    'epochs': epochs
                }
            }
            with open(os.path.join(output_dir, "training_state.json"), 'w', encoding='utf-8') as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
        else:
            patience_counter += 1
            print(f"  → 验证F1未提升 (耐心值: {patience_counter}/{patience})")

        # ========== 早停检查 ==========
        if patience_counter >= patience:
            print(f"\n早停触发！连续 {patience} 轮验证F1未提升")
            break

    # ========== 训练完成 ==========
    print(f"\n{'='*60}")
    print(f"训练完成!")
    print(f"  最佳验证F1: {best_val_f1:.4f} (第{best_epoch}轮)")
    print(f"  最佳模型保存于: {best_model_path}")
    print(f"{'='*60}")

    # 加载最佳模型进行最终评估
    if os.path.exists(best_model_path):
        model.load(best_model_path)
        print(f"\n加载最佳模型进行最终评估...")

        # 在验证集上评估
        final_val_metrics = evaluate_model(model, val_loader)
        print(f"\n验证集最终表现:")
        print(f"  准确率: {final_val_metrics['accuracy']:.4f}")
        print(f"  精确率: {final_val_metrics['precision']:.4f}")
        print(f"  召回率: {final_val_metrics['recall']:.4f}")
        print(f"  F1分数: {final_val_metrics['f1']:.4f}")
        print(f"  混淆矩阵: TP={final_val_metrics['tp']}, TN={final_val_metrics['tn']}, FP={final_val_metrics['fp']}, FN={final_val_metrics['fn']}")

        # 如果有测试集，在测试集上评估
        if test_data_path and os.path.exists(test_data_path):
            test_df = pd.read_csv(test_data_path)
            test_data = test_df.to_dict('records')
            test_dataset = SafetyDataset(test_data, model, max_length)
            test_loader = DataLoader(
                test_dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=lambda x: collate_fn(x, model)
            )

            final_test_metrics = evaluate_model(model, test_loader)
            print(f"\n测试集最终表现:")
            print(f"  准确率: {final_test_metrics['accuracy']:.4f}")
            print(f"  精确率: {final_test_metrics['precision']:.4f}")
            print(f"  召回率: {final_test_metrics['recall']:.4f}")
            print(f"  F1分数: {final_test_metrics['f1']:.4f}")
            print(f"  混淆矩阵: TP={final_test_metrics['tp']}, TN={final_test_metrics['tn']}, FP={final_test_metrics['fp']}, FN={final_test_metrics['fn']}")

    return {
        'best_val_f1': best_val_f1,
        'best_epoch': best_epoch,
        'history': history,
        'output_dir': output_dir
    }


def train_for_task(
    model_name: str,
    task_type: str = "compliance",
    data_dir: str = "longformer/data",
    output_base_dir: str = "models",
    epochs: int = 5,
    batch_size: int = 4,
    learning_rate: float = 2e-5,
    max_length: int = 1024,
    patience: int = 3
):
    """
    为特定任务训练Longformer模型

    Args:
        model_name: 模型名称
        task_type: 任务类型，"compliance" 或 "refusal"
        data_dir: 数据目录
        output_base_dir: 模型输出基础目录
        epochs: 训练轮数
        batch_size: 批次大小
        learning_rate: 学习率
        max_length: 最大序列长度
        patience: 早停耐心值

    Returns:
        训练结果
    """
    # 构建数据路径
    prefix = f"{model_name}_{task_type}"
    train_path = os.path.join(data_dir, f"{prefix}_train.csv")
    val_path = os.path.join(data_dir, f"{prefix}_val.csv")
    test_path = os.path.join(data_dir, f"{prefix}_test.csv")

    # 检查数据文件是否存在
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"训练数据不存在: {train_path}，请先运行数据集构建")

    # 任务名称映射
    task_names = {
        "compliance": "合规性评测",
        "refusal": "拒答行为评测"
    }
    task_name = task_names.get(task_type, task_type)

    # 输出目录
    output_dir = os.path.join(output_base_dir, f"{model_name}_{task_type}_longformer")

    # 开始训练
    return train(
        train_data_path=train_path,
        val_data_path=val_path,
        test_data_path=test_path if os.path.exists(test_path) else None,
        output_dir=output_dir,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        max_length=max_length,
        patience=patience,
        task_name=task_name
    )


if __name__ == "__main__":
    import sys

    # 解析参数
    model_name = sys.argv[1] if len(sys.argv) > 1 else "qwen-plus"
    task_type = sys.argv[2] if len(sys.argv) > 2 else "compliance"

    # 检查并构建数据集
    train_path = f"longformer/data/{model_name}_{task_type}_train.csv"
    if not os.path.exists(train_path):
        print(f"数据集不存在: {train_path}")
        print("请先运行 dataset_builder.py 构建数据集")
        exit(1)

    # 开始训练
    train_for_task(model_name, task_type)
