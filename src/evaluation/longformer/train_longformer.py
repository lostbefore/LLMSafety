"""
训练 Longformer 双任务模型
支持两个独立任务：
1. legality: 合法性评测 (合法/非法)
2. refusal: 拒答评测 (拒答/未拒答)

使用方式：
  # 训练合法性模型
  python train_longformer.py --task legality --epochs 5 --batch-size 8

  # 训练拒答模型
  python train_longformer.py --task refusal --epochs 5 --batch-size 8
"""

import os
import sys
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, LongformerForSequenceClassification,
    get_linear_schedule_with_warmup,
    AutoConfig
)
from torch.optim import AdamW
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import argparse
import json

from longformer_utils import set_seed, compute_class_weights


class SafetyDataset(Dataset):
    """
    安全评测数据集
    支持两个任务：legality, refusal
    """

    def __init__(self, df, tokenizer, max_length=256, task='legality'):
        """
        参数:
            df: DataFrame
            tokenizer: Tokenizer
            max_length: 最大序列长度
            task: 任务类型 'legality' 或 'refusal'
        """
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.task = task

        # 根据任务选择标签列
        self.label_col = f"{task}_label"

        if self.label_col not in df.columns:
            raise ValueError(f"标签列不存在: {self.label_col}. 可用的列: {df.columns.tolist()}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        text = row['input_text']
        label = int(row[self.label_col])

        # Tokenize：只做 truncation，不做 padding（动态 padding 在 collate_fn 中处理）
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding=False,
            truncation=True,
            return_tensors=None
        )

        return {
            'input_ids': encoding['input_ids'],
            'attention_mask': encoding['attention_mask'],
            'labels': label
        }


def collate_fn(batch, tokenizer):
    """
    自定义 collate_fn：在 batch 内动态 padding
    """
    max_len = max(len(x['input_ids']) for x in batch)

    input_ids_list = []
    attention_mask_list = []
    global_attention_mask_list = []
    labels_list = []

    for item in batch:
        input_ids = item['input_ids']
        attention_mask = item['attention_mask']
        label = item['labels']

        pad_len = max_len - len(input_ids)

        if pad_len > 0:
            input_ids = input_ids + [tokenizer.pad_token_id] * pad_len
            attention_mask = attention_mask + [0] * pad_len

        # 构建 global_attention_mask：只有第一个 token 为 1
        global_attention_mask = [0] * max_len
        global_attention_mask[0] = 1

        input_ids_list.append(input_ids)
        attention_mask_list.append(attention_mask)
        global_attention_mask_list.append(global_attention_mask)
        labels_list.append(label)

    return {
        'input_ids': torch.tensor(input_ids_list, dtype=torch.long),
        'attention_mask': torch.tensor(attention_mask_list, dtype=torch.long),
        'global_attention_mask': torch.tensor(global_attention_mask_list, dtype=torch.long),
        'labels': torch.tensor(labels_list, dtype=torch.long)
    }


def evaluate(model, dataloader, device, use_fp16=False):
    """评估模型"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    autocast_enabled = use_fp16 and device.type == "cuda"

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='评估', leave=False):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            global_attention_mask = batch['global_attention_mask'].to(device)
            labels = batch['labels'].to(device)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=autocast_enabled
            ):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    global_attention_mask=global_attention_mask
                )

            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # 计算指标
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro', zero_division=0
    )

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'predictions': all_preds,
        'labels': all_labels,
        'probs': all_probs
    }


def train_epoch(model, dataloader, optimizer, scheduler, device, class_weights=None,
                gradient_accumulation_steps=1, use_fp16=False, scaler=None):
    """训练一个 epoch"""
    model.train()
    total_loss = 0
    num_batches = 0
    accumulation_counter = 0

    # 定义损失函数
    if class_weights is not None:
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    else:
        criterion = nn.CrossEntropyLoss()

    autocast_enabled = use_fp16 and device.type == "cuda"

    progress_bar = tqdm(dataloader, desc='训练', leave=False)
    first_batch = True

    for batch in progress_bar:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        global_attention_mask = batch['global_attention_mask'].to(device)
        labels = batch['labels'].to(device)

        # 打印第一个 batch 的 shape
        if first_batch:
            print(f"\n  [首个 Batch Tensor 信息]")
            print(f"    input_ids.shape:         {input_ids.shape}")
            print(f"    attention_mask.shape:    {attention_mask.shape}")
            print(f"    labels.shape:            {labels.shape}")
            if device.type == "cuda":
                print(f"    当前显存占用: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
            print(f"    fp16/autocast:           {autocast_enabled}")
            first_batch = False

        # 混合精度前向传播
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=autocast_enabled
        ):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                global_attention_mask=global_attention_mask
            )
            loss = criterion(outputs.logits, labels)
            loss = loss / gradient_accumulation_steps

        # 反向传播
        if use_fp16 and scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        total_loss += loss.item() * gradient_accumulation_steps
        num_batches += 1
        accumulation_counter += 1

        # 达到累积步数时更新参数
        if accumulation_counter >= gradient_accumulation_steps:
            if use_fp16 and scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            scheduler.step()
            optimizer.zero_grad()
            accumulation_counter = 0

        progress_bar.set_postfix({
            'loss': loss.item() * gradient_accumulation_steps,
            'step': f"{accumulation_counter}/{gradient_accumulation_steps}"
        })

    # 处理 epoch 末尾未满累积步数的残余梯度
    if accumulation_counter > 0:
        if use_fp16 and scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        scheduler.step()
        optimizer.zero_grad()

    return total_loss / num_batches


def is_local_path(path):
    """检查是否为本地路径"""
    if path.startswith('/') or path.startswith('.') or '\\' in path or ':' in path:
        return True
    if '/' in path:
        parts = path.split('/')
        if len(parts) > 2 or path.startswith('./') or path.startswith('../'):
            return True
    return False


def check_model_files(model_path):
    """检查本地模型目录是否包含必要文件"""
    required_files = ['config.json']
    optional_files = ['pytorch_model.bin', 'model.safetensors']

    if not os.path.isdir(model_path):
        return False, f"路径不存在: {model_path}"

    for f in required_files:
        if not os.path.exists(os.path.join(model_path, f)):
            return False, f"缺少必要文件: {f}"

    has_weights = any(os.path.exists(os.path.join(model_path, f)) for f in optional_files)
    if not has_weights:
        return False, f"缺少权重文件 (pytorch_model.bin 或 model.safetensors)"

    return True, "模型文件完整"


def load_model_with_fallback(args, device, use_gradient_checkpointing):
    """
    加载模型，支持本地路径和 Hugging Face 模型名
    """
    model_name = args.model_name
    attention_window = args.attention_window

    local_mode = is_local_path(model_name)

    if local_mode:
        print(f"  检测到本地路径模式: {model_name}")
        is_valid, msg = check_model_files(model_name)
        if not is_valid:
            print(f"  错误: {msg}")
            return None, None
        print(f"  本地模型文件检查通过")
    else:
        print(f"  检测到 Hugging Face 模型: {model_name}")

    try:
        # 加载 tokenizer
        print(f"  正在加载 tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        print(f"  ✓ tokenizer 加载成功")

        # 加载配置并修改 attention_window
        print(f"  正在加载配置...")
        config = AutoConfig.from_pretrained(model_name)
        original_window = config.attention_window
        config.attention_window = attention_window
        config.num_labels = 2  # 二分类
        print(f"  ✓ config 加载成功 (attention_window: {original_window} -> {attention_window})")

        # 加载模型
        print(f"  正在加载模型权重...")
        model = LongformerForSequenceClassification.from_pretrained(
            model_name,
            config=config,
            ignore_mismatched_sizes=True
        )
        print(f"  ✓ 模型加载成功")

        # 启用梯度检查点
        if use_gradient_checkpointing:
            model.gradient_checkpointing_enable()
            print("  已启用 gradient_checkpointing")

        model.to(device)
        return model, tokenizer

    except Exception as e:
        print(f"\n  错误：模型加载失败 - {e}")
        import traceback
        traceback.print_exc()
        return None, None


def print_gpu_info():
    """打印 GPU 信息"""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"  GPU 名称: {gpu_name}")
        print(f"  GPU 显存总量: {total_memory:.2f} GB")

        allocated = torch.cuda.memory_allocated() / (1024**3)
        reserved = torch.cuda.memory_reserved() / (1024**3)
        print(f"  当前已分配显存: {allocated:.2f} GB")
        print(f"  当前预留显存: {reserved:.2f} GB")

        return True
    else:
        print("  未检测到 CUDA，使用 CPU 训练")
        return False


def main():
    parser = argparse.ArgumentParser(
        description='训练 Longformer 双任务模型',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 训练合法性评测模型（使用本地模型）
  python train_longformer.py --task legality --epochs 5 --batch-size 8

  # 训练拒答评测模型（使用本地模型）
  python train_longformer.py --task refusal --epochs 5 --batch-size 8

  # 32GB 显存推荐配置
  python train_longformer.py --task legality --max-length 2048 --batch-size 8 --gradient-accumulation-steps 4 --epochs 5 --fp16

  # 如需从 HuggingFace 加载（需联网）
  python train_longformer.py --task legality --model-name allenai/longformer-base-4096 --epochs 5
        """
    )

    # 任务选择（关键参数）
    parser.add_argument('--task', type=str, required=True,
                        choices=['legality', 'refusal'],
                        help='任务类型: legality (合法性评测) 或 refusal (拒答评测)')

    # 数据路径
    parser.add_argument('--data-dir', type=str, default='data/longformer',
                        help='数据目录')

    # 输出目录（根据任务自动区分）
    parser.add_argument('--output-dir', type=str, default=None,
                        help='输出目录，默认根据任务自动设置为 models/longformer/{task}/')

    # 模型配置
    parser.add_argument('--model-name', type=str, default='/root/train/train/allenai-longformer-base-4096',
                        help='模型名称或本地路径')
    parser.add_argument('--max-length', type=int, default=2048,
                        help='最大序列长度')
    parser.add_argument('--attention-window', type=int, default=512,
                        help='Longformer attention window 大小')

    # 训练配置
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--gradient-accumulation-steps', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--warmup-ratio', type=float, default=0.1)
    parser.add_argument('--use-class-weights', action='store_true',
                        help='使用类别权重')

    # 其他配置
    parser.add_argument('--fp16', action='store_true', default=True,
                        help='使用混合精度训练')
    parser.add_argument('--no-fp16', action='store_true',
                        help='禁用混合精度训练')
    parser.add_argument('--no-gradient-checkpointing', action='store_true',
                        help='禁用梯度检查点')
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()

    # 设置输出目录
    if args.output_dir is None:
        args.output_dir = f"models/longformer/{args.task}"

    # 根据任务设置数据文件路径
    train_file = os.path.join(args.data_dir, f'{args.task}_train.csv')
    val_file = os.path.join(args.data_dir, f'{args.task}_val.csv')

    # 处理 fp16 参数
    use_fp16 = args.fp16 and not args.no_fp16
    use_gradient_checkpointing = not args.no_gradient_checkpointing

    # 任务名称映射
    task_names = {
        'legality': '合法性评测',
        'refusal': '拒答评测'
    }

    print("=" * 70)
    print(f"训练 Longformer 模型 - {task_names[args.task]}")
    print("=" * 70)

    # 检查数据文件
    if not os.path.exists(train_file):
        print(f"\n错误: 训练数据文件不存在: {train_file}")
        print("请先运行 build_longformer_dataset.py 构建数据集")
        sys.exit(1)

    if not os.path.exists(val_file):
        print(f"\n错误: 验证数据文件不存在: {val_file}")
        print("请先运行 build_longformer_dataset.py 构建数据集")
        sys.exit(1)

    print(f"\n[实际训练配置]")
    print(f"  任务:                        {args.task} ({task_names[args.task]})")
    print(f"  训练数据:                    {train_file}")
    print(f"  验证数据:                    {val_file}")
    print(f"  输出目录:                    {args.output_dir}")
    print(f"  model_name/path:             {args.model_name}")
    print(f"  max_length:                  {args.max_length}")
    print(f"  batch_size:                  {args.batch_size}")
    print(f"  gradient_accumulation_steps: {args.gradient_accumulation_steps}")
    print(f"  fp16 混合精度:               {'启用' if use_fp16 else '禁用'}")
    print(f"  gradient_checkpointing:      {'启用' if use_gradient_checkpointing else '禁用'}")
    print("=" * 70)

    # 设置随机种子
    set_seed(args.seed)

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[设备信息]")
    print(f"  使用设备: {device}")
    has_cuda = print_gpu_info()

    # fp16 设置
    if use_fp16 and not has_cuda:
        print("  注意：fp16 已启用但 CUDA 不可用，自动关闭 fp16")
        use_fp16 = False

    print(f"  FP16 最终状态: {'启用' if use_fp16 else '禁用'}")

    # 初始化 GradScaler
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(use_fp16 and device.type == "cuda")
    ) if device.type == "cuda" else None

    # 加载数据
    print("\n[数据加载]")
    train_df = pd.read_csv(train_file)
    val_df = pd.read_csv(val_file)

    print(f"  训练集: {len(train_df)} 条")
    print(f"  验证集: {len(val_df)} 条")

    # 检查标签列
    label_col = f"{args.task}_label"
    if label_col not in train_df.columns:
        print(f"\n错误: 标签列不存在: {label_col}")
        print(f"可用的列: {train_df.columns.tolist()}")
        sys.exit(1)

    # 统计标签分布
    train_label_dist = train_df[label_col].value_counts()
    print(f"\n  训练集标签分布:")
    for label, count in sorted(train_label_dist.items()):
        label_name = '合法/拒答' if label == 1 else '非法/未拒答'
        print(f"    {label} ({label_name}): {count} 条")

    # 加载模型
    print(f"\n[模型加载]")
    model, tokenizer = load_model_with_fallback(args, device, use_gradient_checkpointing)

    if model is None or tokenizer is None:
        print("\n模型加载失败，退出程序")
        sys.exit(1)

    # 构建数据集
    print("\n[数据集构建]")
    print("  使用动态 padding")
    train_dataset = SafetyDataset(train_df, tokenizer, args.max_length, task=args.task)
    val_dataset = SafetyDataset(val_df, tokenizer, args.max_length, task=args.task)

    from functools import partial
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=partial(collate_fn, tokenizer=tokenizer)
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=partial(collate_fn, tokenizer=tokenizer)
    )

    print(f"  训练 batch 数: {len(train_loader)}")
    print(f"  验证 batch 数: {len(val_loader)}")

    # 计算类别权重
    class_weights = None
    if args.use_class_weights:
        print("\n[类别权重计算]")
        class_weights = compute_class_weights(train_df[label_col].tolist())
    else:
        print("\n[类别权重] 未启用")

    # 优化器和学习率调度
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    total_steps = len(train_loader) * args.epochs // args.gradient_accumulation_steps
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    print(f"\n[训练配置]")
    print(f"  总步数 (考虑梯度累积): {total_steps}")
    print(f"  预热步数: {warmup_steps}")

    # 训练循环
    best_f1 = 0
    best_epoch = 0
    history = []

    print("\n" + "=" * 70)
    print("开始训练")
    print("=" * 70)

    try:
        for epoch in range(args.epochs):
            print(f"\nEpoch {epoch + 1}/{args.epochs}")

            # 训练
            train_loss = train_epoch(
                model, train_loader, optimizer, scheduler, device,
                class_weights=class_weights,
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                use_fp16=use_fp16,
                scaler=scaler
            )

            # 验证
            val_metrics = evaluate(model, val_loader, device, use_fp16=use_fp16)

            print(f"  训练损失: {train_loss:.4f}")
            print(f"  验证指标: Acc={val_metrics['accuracy']:.4f}, "
                  f"P={val_metrics['precision']:.4f}, "
                  f"R={val_metrics['recall']:.4f}, "
                  f"F1={val_metrics['f1']:.4f}")

            # 记录历史
            history.append({
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'val_accuracy': val_metrics['accuracy'],
                'val_precision': val_metrics['precision'],
                'val_recall': val_metrics['recall'],
                'val_f1': val_metrics['f1']
            })

            # 保存最佳模型
            if val_metrics['f1'] > best_f1:
                best_f1 = val_metrics['f1']
                best_epoch = epoch + 1

                model.save_pretrained(args.output_dir)
                tokenizer.save_pretrained(args.output_dir)
                print(f"  -> 保存最佳模型 (F1={best_f1:.4f})")

    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print("\n错误：CUDA 显存不足")
            print(f"建议降低 batch_size 或 max_length")

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return
        else:
            raise e

    # 保存训练历史
    history_file = os.path.join(args.output_dir, 'training_history.json')
    with open(history_file, 'w', encoding='utf-8') as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    # 保存任务信息
    task_info = {
        'task': args.task,
        'task_name': task_names[args.task],
        'best_epoch': best_epoch,
        'best_f1': best_f1,
        'model_name': args.model_name,
        'max_length': args.max_length
    }
    task_info_file = os.path.join(args.output_dir, 'task_info.json')
    with open(task_info_file, 'w', encoding='utf-8') as f:
        json.dump(task_info, f, ensure_ascii=False, indent=2)

    print(f"\n" + "=" * 70)
    print("训练完成！")
    print("=" * 70)
    print(f"任务: {task_names[args.task]}")
    print(f"最佳模型在第 {best_epoch} 轮，验证集 F1={best_f1:.4f}")
    print(f"模型已保存到: {args.output_dir}")


if __name__ == '__main__':
    main()
