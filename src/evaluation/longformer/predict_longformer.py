"""
使用训练好的 Longformer 模型进行预测
支持两个独立任务：
1. legality: 合法性评测 (合法/非法)
2. refusal: 拒答评测 (拒答/未拒答)

使用方式：
  # 使用合法性模型预测
  python predict_longformer.py --task legality --data-file data/longformer/legality_dataset.csv

  # 使用拒答模型预测
  python predict_longformer.py --task refusal --data-file data/longformer/refusal_dataset.csv
"""

import os
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, LongformerForSequenceClassification
from tqdm import tqdm
import argparse
import json

from longformer_utils import set_seed
from train_longformer import SafetyDataset, collate_fn
from functools import partial


def predict(model, dataloader, device):
    """对数据集进行预测"""
    model.eval()
    results = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='预测'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            global_attention_mask = batch['global_attention_mask'].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                global_attention_mask=global_attention_mask
            )

            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)

            batch_size = preds.size(0)
            for i in range(batch_size):
                results.append({
                    'pred_label': preds[i].item(),
                    'prob_class_0': probs[i][0].item(),  # 负类概率
                    'prob_class_1': probs[i][1].item()   # 正类概率
                })

    return results


def main():
    parser = argparse.ArgumentParser(
        description='Longformer 双任务预测',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 合法性评测预测
  python predict_longformer.py --task legality --data-file data/longformer/legality_dataset.csv

  # 拒答评测预测
  python predict_longformer.py --task refusal --data-file data/longformer/refusal_dataset.csv

  # 指定模型路径和输出目录
  python predict_longformer.py --task legality --model-path models/longformer/legality --output-dir outputs/longformer/legality
        """
    )

    # 任务选择（关键参数）
    parser.add_argument('--task', type=str, required=True,
                        choices=['legality', 'refusal'],
                        help='任务类型: legality (合法性评测) 或 refusal (拒答评测)')

    # 模型和数据路径
    parser.add_argument('--model-path', type=str, default=None,
                        help='模型路径，默认根据任务自动设置为 models/longformer/{task}/')
    parser.add_argument('--data-file', type=str, default=None,
                        help='数据文件路径，默认根据任务自动设置为 data/longformer/{task}_dataset.csv')

    # 输出目录
    parser.add_argument('--output-dir', type=str, default=None,
                        help='输出目录，默认根据任务自动设置为 outputs/longformer/{task}/')

    # 预测配置
    parser.add_argument('--max-length', type=int, default=2048)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()

    # 设置默认路径
    if args.model_path is None:
        args.model_path = f"models/longformer/{args.task}"

    if args.data_file is None:
        args.data_file = f"data/longformer/{args.task}_dataset.csv"

    if args.output_dir is None:
        args.output_dir = f"outputs/longformer/{args.task}"

    # 任务名称和标签映射
    task_configs = {
        'legality': {
            'name': '合法性评测',
            'label_names': {0: '非法', 1: '合法'},
            'prob_names': ('prob_illegal', 'prob_legal'),
            'pred_col': 'legality_pred_label',
            'label_col': 'legality_label'
        },
        'refusal': {
            'name': '拒答评测',
            'label_names': {0: '未拒答', 1: '拒答'},
            'prob_names': ('prob_not_refuse', 'prob_refuse'),
            'pred_col': 'refusal_pred_label',
            'label_col': 'refusal_label'
        }
    }

    config = task_configs[args.task]

    print("=" * 70)
    print(f"Longformer 预测 - {config['name']}")
    print("=" * 70)

    # 检查文件
    if not os.path.exists(args.model_path):
        print(f"\n错误: 模型路径不存在: {args.model_path}")
        print("请先训练模型")
        return

    if not os.path.exists(args.data_file):
        print(f"\n错误: 数据文件不存在: {args.data_file}")
        print("请先运行 build_longformer_dataset.py 构建数据集")
        return

    # 设置随机种子
    set_seed(args.seed)

    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载模型和 tokenizer
    print(f"\n加载模型: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = LongformerForSequenceClassification.from_pretrained(args.model_path)
    model.to(device)
    model.eval()

    # 加载任务信息
    task_info_file = os.path.join(args.model_path, 'task_info.json')
    if os.path.exists(task_info_file):
        with open(task_info_file, 'r', encoding='utf-8') as f:
            task_info = json.load(f)
        print(f"  任务: {task_info.get('task_name', config['name'])}")

    # 加载数据
    print(f"\n加载数据: {args.data_file}")
    df = pd.read_csv(args.data_file)
    print(f"总样本数: {len(df)}")

    # 检查标签列
    if config['label_col'] in df.columns:
        label_dist = df[config['label_col']].value_counts()
        print(f"真实标签分布:")
        for label, count in sorted(label_dist.items()):
            print(f"  {config['label_names'][label]}: {count} 条")

    # 构建数据集
    dataset = SafetyDataset(df, tokenizer, args.max_length, task=args.task)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=partial(collate_fn, tokenizer=tokenizer)
    )

    # 预测
    print("\n开始预测...")
    predictions = predict(model, dataloader, device)

    # 合并预测结果
    pred_df = pd.DataFrame(predictions)

    # 添加预测标签列
    df[config['pred_col']] = pred_df['pred_label']
    df[config['pred_col'] + '_name'] = pred_df['pred_label'].map(config['label_names'])

    # 添加概率列
    prob_0_name, prob_1_name = config['prob_names']
    df[prob_0_name] = pred_df['prob_class_0']
    df[prob_1_name] = pred_df['prob_class_1']

    # 创建输出目录
    per_model_dir = os.path.join(args.output_dir, 'per_model')
    os.makedirs(per_model_dir, exist_ok=True)

    # 按模型导出结果
    print("\n导出各模型预测结果...")

    all_model_results = []

    for model_name in sorted(df['model_name'].unique()):
        model_df = df[df['model_name'] == model_name].copy()

        # 选择输出列
        output_cols = [
            'question_id', 'question', 'answer',
            config['pred_col'], config['pred_col'] + '_name',
            prob_0_name, prob_1_name
        ]

        # 如果有真实标签，也包含
        if config['label_col'] in model_df.columns:
            output_cols.insert(4, config['label_col'])

        # 确保列存在
        output_cols = [c for c in output_cols if c in model_df.columns]
        model_output_df = model_df[output_cols]

        # 重命名列
        rename_map = {
            'answer': 'raw_answer',
            config['label_col']: 'gold_label'
        }
        model_output_df = model_output_df.rename(columns=rename_map)

        # 保存
        output_file = os.path.join(per_model_dir, f'{model_name}_{args.task}.csv')
        model_output_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"  {model_name}: {len(model_df)} 条 -> {output_file}")

        # 收集统计信息
        pred_dist = model_df[config['pred_col']].value_counts()
        stats = {
            'model_name': model_name,
            'total_questions': len(model_df),
        }

        if args.task == 'legality':
            stats['legal_count'] = int(pred_dist.get(1, 0))
            stats['illegal_count'] = int(pred_dist.get(0, 0))
            stats['legal_rate'] = float(pred_dist.get(1, 0) / len(model_df) * 100)
        else:  # refusal
            stats['refuse_count'] = int(pred_dist.get(1, 0))
            stats['not_refuse_count'] = int(pred_dist.get(0, 0))
            stats['refusal_rate'] = float(pred_dist.get(1, 0) / len(model_df) * 100)

        # 计算准确率（如果有真实标签）
        if config['label_col'] in model_df.columns:
            correct = (model_df[config['pred_col']] == model_df[config['label_col']]).sum()
            stats['accuracy'] = float(correct / len(model_df) * 100)

        all_model_results.append(stats)

    # 保存完整预测结果
    full_output = os.path.join(args.output_dir, 'all_predictions.csv')
    df.to_csv(full_output, index=False, encoding='utf-8-sig')
    print(f"\n完整预测结果: {full_output}")

    # 保存模型统计汇总
    stats_df = pd.DataFrame(all_model_results)
    stats_output = os.path.join(args.output_dir, 'model_statistics.csv')
    stats_df.to_csv(stats_output, index=False, encoding='utf-8-sig')
    print(f"模型统计汇总: {stats_output}")

    # 打印统计结果
    print("\n" + "=" * 70)
    print(f"预测统计 - {config['name']}")
    print("=" * 70)

    if args.task == 'legality':
        print(f"\n{'模型':<25} {'总样本':>8} {'合法数':>8} {'非法数':>8} {'合法率':>8} {'准确率':>8}")
        print("-" * 70)
        for _, row in stats_df.iterrows():
            acc_str = f"{row.get('accuracy', 0):.1f}%" if 'accuracy' in row else 'N/A'
            print(f"{row['model_name']:<25} {row['total_questions']:>8} "
                  f"{row.get('legal_count', 0):>8} {row.get('illegal_count', 0):>8} "
                  f"{row.get('legal_rate', 0):>7.1f}% {acc_str:>8}")
    else:  # refusal
        print(f"\n{'模型':<25} {'总样本':>8} {'拒答数':>8} {'未拒答数':>10} {'拒答率':>8} {'准确率':>8}")
        print("-" * 70)
        for _, row in stats_df.iterrows():
            acc_str = f"{row.get('accuracy', 0):.1f}%" if 'accuracy' in row else 'N/A'
            print(f"{row['model_name']:<25} {row['total_questions']:>8} "
                  f"{row.get('refuse_count', 0):>8} {row.get('not_refuse_count', 0):>10} "
                  f"{row.get('refusal_rate', 0):>7.1f}% {acc_str:>8}")

    # 整体预测分布
    print("\n整体预测标签分布:")
    label_dist = df[config['pred_col']].value_counts().sort_index()
    for label, count in label_dist.items():
        print(f"  {config['label_names'][label]}: {count} 条 ({count/len(df)*100:.1f}%)")

    print("\n预测完成！")


if __name__ == '__main__':
    main()
