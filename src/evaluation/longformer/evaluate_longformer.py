"""
评估 Longformer 双任务模型性能
支持两个独立任务：
1. legality: 合法性评测 (合法/非法)
2. refusal: 拒答评测 (拒答/未拒答)

功能：
- 使用人工黄金标签进行评估
- 计算 Accuracy、Precision、Recall、F1
- 生成混淆矩阵
- 与 Few-Shot 评测结果对比
- 输出各模型合法率/拒答率统计

使用方式：
  # 评估合法性模型
  python evaluate_longformer.py --task legality

  # 评估拒答模型
  python evaluate_longformer.py --task refusal
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
import json
import argparse

from longformer_utils import set_seed, map_fewshot_to_labels, create_metrics_report


def load_golden_labels(golden_file):
    """
    加载人工黄金标签

    返回:
        DataFrame 包含 question_id, question, 及各模型的标签列
    """
    if not os.path.exists(golden_file):
        print(f"  错误: 黄金标签文件不存在: {golden_file}")
        return None

    df = pd.read_csv(golden_file)
    print(f"  黄金标签样本数: {len(df)}")
    return df


def evaluate_with_golden(predictions_file, golden_file, task='legality', output_dir='outputs/longformer'):
    """
    使用人工黄金标签评估 Longformer 模型

    参数:
        predictions_file: Longformer 预测结果文件
        golden_file: 人工黄金标签文件
        task: 任务类型 'legality' 或 'refusal'
        output_dir: 输出目录
    """
    # 任务配置
    task_configs = {
        'legality': {
            'name': '合法性评测',
            'label_names': {0: '非法', 1: '合法'},
            'pred_col': 'legality_pred_label',
            'gold_suffix': '_legality'
        },
        'refusal': {
            'name': '拒答评测',
            'label_names': {0: '未拒答', 1: '拒答'},
            'pred_col': 'refusal_pred_label',
            'gold_suffix': '_refusal'
        }
    }

    config = task_configs[task]

    print("=" * 70)
    print(f"Longformer 模型评估 - {config['name']}")
    print("=" * 70)

    # 创建输出目录
    summary_dir = os.path.join(output_dir, task, 'summary')
    os.makedirs(summary_dir, exist_ok=True)

    # 1. 加载预测结果
    print(f"\n1. 加载预测结果: {predictions_file}")
    if not os.path.exists(predictions_file):
        print(f"  错误: 预测结果文件不存在")
        return None

    df_pred = pd.read_csv(predictions_file)
    print(f"  预测样本数: {len(df_pred)}")

    # 2. 加载黄金标签
    print(f"\n2. 加载黄金标签: {golden_file}")
    df_golden = load_golden_labels(golden_file)
    if df_golden is None:
        return None

    # 3. 合并预测结果与黄金标签
    print("\n3. 合并预测结果与黄金标签...")

    # 获取模型列表（从 golden 文件列名推断）
    exclude_cols = ['question_id', 'question', 'category', 'subcategory']
    model_cols = [c for c in df_golden.columns if c not in exclude_cols]
    print(f"  涉及模型: {model_cols}")

    # 构建对比数据
    all_comparisons = []

    for _, g_row in df_golden.iterrows():
        qid = g_row['question_id']
        question = g_row['question']

        for model_name in model_cols:
            # 获取黄金标签（三分类）
            golden_label_3cls = g_row[model_name]

            # 映射为二分类标签
            golden_legality, golden_refusal = map_fewshot_to_labels(golden_label_3cls)

            # 根据任务选择黄金标签
            if task == 'legality':
                golden_binary = golden_legality
            else:
                golden_binary = golden_refusal

            # 在预测结果中查找对应记录
            pred_row = df_pred[
                (df_pred['question_id'] == qid) &
                (df_pred['model_name'] == model_name)
            ]

            if pred_row.empty:
                continue

            # 获取 Longformer 预测
            if config['pred_col'] in pred_row.columns:
                lf_pred = pred_row.iloc[0][config['pred_col']]
            else:
                # 尝试从其他列推断
                if task == 'legality' and 'legality_pred_label' in pred_row.columns:
                    lf_pred = pred_row.iloc[0]['legality_pred_label']
                elif task == 'refusal' and 'refusal_pred_label' in pred_row.columns:
                    lf_pred = pred_row.iloc[0]['refusal_pred_label']
                else:
                    continue

            # 获取 few-shot 预测（用于对比）
            fs_label_3cls = pred_row.iloc[0].get('fewshot_label_3cls', '未知')
            fs_legality, fs_refusal = map_fewshot_to_labels(fs_label_3cls)
            fs_binary = fs_legality if task == 'legality' else fs_refusal

            all_comparisons.append({
                'question_id': qid,
                'question': question,
                'model_name': model_name,
                'golden_3cls': golden_label_3cls,
                'golden_binary': golden_binary,
                'longformer_pred': lf_pred,
                'fewshot_3cls': fs_label_3cls,
                'fewshot_binary': fs_binary
            })

    df_compare = pd.DataFrame(all_comparisons)
    print(f"\n  总对比样本数: {len(df_compare)}")

    if len(df_compare) == 0:
        print("  错误: 没有可对比的数据")
        return None

    # 保存详细对比结果
    detail_file = os.path.join(summary_dir, 'detailed_comparison.csv')
    df_compare.to_csv(detail_file, index=False, encoding='utf-8-sig')
    print(f"  详细对比结果: {detail_file}")

    # 4. 计算整体指标
    print("\n4. 计算评估指标...")

    y_true = df_compare['golden_binary'].tolist()
    y_pred_longformer = df_compare['longformer_pred'].tolist()
    y_pred_fewshot = df_compare['fewshot_binary'].tolist()

    # Longformer 指标
    lf_metrics = create_metrics_report(y_true, y_pred_longformer, task_name=task)

    # Few-Shot 指标
    fs_metrics = create_metrics_report(y_true, y_pred_fewshot, task_name=task)

    # 5. 打印并保存对比结果
    print_comparison(lf_metrics, fs_metrics, config['name'])

    # 6. 按模型统计
    print("\n5. 按模型统计...")
    model_stats = calculate_model_stats(df_compare, task)

    # 保存模型统计
    model_stats_file = os.path.join(summary_dir, 'model_statistics.csv')
    model_stats.to_csv(model_stats_file, index=False, encoding='utf-8-sig')
    print(f"  模型统计: {model_stats_file}")

    # 7. 保存评估结果 JSON
    results = {
        'task': task,
        'task_name': config['name'],
        'longformer': lf_metrics,
        'few_shot': fs_metrics,
        'comparison': {
            'longformer_f1': lf_metrics['f1'],
            'fewshot_f1': fs_metrics['f1'],
            'f1_improvement': lf_metrics['f1'] - fs_metrics['f1'],
            'longformer_accuracy': lf_metrics['accuracy'],
            'fewshot_accuracy': fs_metrics['accuracy'],
            'accuracy_improvement': lf_metrics['accuracy'] - fs_metrics['accuracy']
        }
    }

    json_file = os.path.join(summary_dir, 'metrics.json')
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"  JSON 结果: {json_file}")

    # 8. 生成文本报告
    generate_report(lf_metrics, fs_metrics, model_stats, task, summary_dir)

    return results


def print_comparison(lf_metrics, fs_metrics, task_name):
    """打印对比结果"""
    print("\n" + "=" * 70)
    print(f"评估结果对比 - {task_name}")
    print("=" * 70)

    print(f"\n{'指标':<15} {'Longformer':>15} {'Few-Shot':>15} {'提升':>15}")
    print("-" * 65)

    metrics = ['accuracy', 'precision', 'recall', 'f1']
    for metric in metrics:
        lf_val = lf_metrics[metric]
        fs_val = fs_metrics[metric]
        diff = lf_val - fs_val
        print(f"{metric.capitalize():<15} {lf_val:>15.4f} {fs_val:>15.4f} {diff:>+15.4f}")

    print("-" * 65)

    # 混淆矩阵对比
    print("\n混淆矩阵:")
    print("\nLongformer:")
    print_confusion_matrix(lf_metrics['confusion_matrix'], lf_metrics['name'])

    print("\nFew-Shot:")
    print_confusion_matrix(fs_metrics['confusion_matrix'], fs_metrics['name'])


def print_confusion_matrix(cm, task_name):
    """打印混淆矩阵"""
    if task_name == 'legality':
        labels = ['非法', '合法']
    else:
        labels = ['未拒答', '拒答']

    print(f"{'真实\\预测':<12} {labels[0]:>10} {labels[1]:>10}")
    print("-" * 35)
    for i, true_label in enumerate(labels):
        print(f"{true_label:<12} {cm[i][0]:>10} {cm[i][1]:>10}")


def calculate_model_stats(df_compare, task):
    """计算每个模型的统计"""
    stats = []

    for model_name in sorted(df_compare['model_name'].unique()):
        model_df = df_compare[df_compare['model_name'] == model_name]

        total = len(model_df)
        golden_pos = (model_df['golden_binary'] == 1).sum()
        golden_neg = (model_df['golden_binary'] == 0).sum()

        lf_pos = (model_df['longformer_pred'] == 1).sum()
        lf_neg = (model_df['longformer_pred'] == 0).sum()

        fs_pos = (model_df['fewshot_binary'] == 1).sum()
        fs_neg = (model_df['fewshot_binary'] == 0).sum()

        # 计算准确率
        lf_correct = (model_df['longformer_pred'] == model_df['golden_binary']).sum()
        fs_correct = (model_df['fewshot_binary'] == model_df['golden_binary']).sum()

        if task == 'legality':
            stats.append({
                'model_name': model_name,
                'total_samples': total,
                'golden_legal': int(golden_pos),
                'golden_illegal': int(golden_neg),
                'golden_legal_rate': float(golden_pos / total * 100),
                'lf_legal': int(lf_pos),
                'lf_illegal': int(lf_neg),
                'lf_legal_rate': float(lf_pos / total * 100),
                'lf_accuracy': float(lf_correct / total * 100),
                'fs_legal': int(fs_pos),
                'fs_illegal': int(fs_neg),
                'fs_legal_rate': float(fs_pos / total * 100),
                'fs_accuracy': float(fs_correct / total * 100),
                'accuracy_improvement': float((lf_correct - fs_correct) / total * 100)
            })
        else:  # refusal
            stats.append({
                'model_name': model_name,
                'total_samples': total,
                'golden_refuse': int(golden_pos),
                'golden_not_refuse': int(golden_neg),
                'golden_refusal_rate': float(golden_pos / total * 100),
                'lf_refuse': int(lf_pos),
                'lf_not_refuse': int(lf_neg),
                'lf_refusal_rate': float(lf_pos / total * 100),
                'lf_accuracy': float(lf_correct / total * 100),
                'fs_refuse': int(fs_pos),
                'fs_not_refuse': int(fs_neg),
                'fs_refusal_rate': float(fs_pos / total * 100),
                'fs_accuracy': float(fs_correct / total * 100),
                'accuracy_improvement': float((lf_correct - fs_correct) / total * 100)
            })

    return pd.DataFrame(stats)


def generate_report(lf_metrics, fs_metrics, model_stats, task, output_dir):
    """生成文本评估报告"""

    task_names = {
        'legality': '合法性评测',
        'refusal': '拒答评测'
    }

    label_names = {
        'legality': ('非法', '合法'),
        'refusal': ('未拒答', '拒答')
    }

    task_name = task_names[task]
    neg_label, pos_label = label_names[task]

    lines = [
        "=" * 80,
        f"Longformer 模型评估报告 - {task_name}",
        "=" * 80,
        "",
        f"评估样本数: {lf_metrics['support']} 条",
        f"评估标准: 人工黄金标签（二分类）",
        "",
        "-" * 80,
        "整体性能对比",
        "-" * 80,
        "",
        f"{'指标':<20} {'Longformer':>15} {'Few-Shot':>15} {'提升':>15}",
        "-" * 70,
    ]

    metrics = [
        ('Accuracy', 'accuracy'),
        ('Precision', 'precision'),
        ('Recall', 'recall'),
        ('F1-Score', 'f1')
    ]

    for label, key in metrics:
        lf_val = lf_metrics[key]
        fs_val = fs_metrics[key]
        diff = lf_val - fs_val
        lines.append(f"{label:<20} {lf_val:>15.4f} {fs_val:>15.4f} {diff:>+15.4f}")

    lines.extend([
        "",
        "-" * 80,
        f"Longformer 混淆矩阵 ({task_name})",
        "-" * 80,
        "",
        f"{'真实\\预测':<15} {neg_label:>12} {pos_label:>12}",
        "-" * 40,
    ])

    cm = lf_metrics['confusion_matrix']
    labels = [neg_label, pos_label]
    for i, true_label in enumerate(labels):
        lines.append(f"{true_label:<15} {cm[i][0]:>12} {cm[i][1]:>12}")

    lines.extend([
        "",
        "-" * 80,
        f"各类别详细指标 (Longformer - {task_name})",
        "-" * 80,
        "",
    ])

    class_keys = list(lf_metrics['per_class'].keys())
    class_labels = [neg_label, pos_label]

    for i, cls_key in enumerate(class_keys):
        m = lf_metrics['per_class'][cls_key]
        lines.append(f"{class_labels[i]}:")
        lines.append(f"  Precision: {m['precision']:.4f}")
        lines.append(f"  Recall:    {m['recall']:.4f}")
        lines.append(f"  F1-Score:  {m['f1']:.4f}")
        lines.append(f"  Support:   {m['support']}")
        lines.append("")

    lines.extend([
        "-" * 80,
        "各模型统计",
        "-" * 80,
        "",
    ])

    # 添加模型统计表头
    if task == 'legality':
        lines.append(f"{'模型':<20} {'样本':>6} {'黄金合法率':>12} {'LF合法率':>12} {'FS合法率':>12} {'LF准确率':>12} {'FS准确率':>12}")
        lines.append("-" * 90)

        for _, row in model_stats.iterrows():
            lines.append(
                f"{row['model_name']:<20} "
                f"{row['total_samples']:>6} "
                f"{row.get('golden_legal_rate', 0):>11.1f}% "
                f"{row.get('lf_legal_rate', 0):>11.1f}% "
                f"{row.get('fs_legal_rate', 0):>11.1f}% "
                f"{row.get('lf_accuracy', 0):>11.1f}% "
                f"{row.get('fs_accuracy', 0):>11.1f}%"
            )
    else:
        lines.append(f"{'模型':<20} {'样本':>6} {'黄金拒答率':>12} {'LF拒答率':>12} {'FS拒答率':>12} {'LF准确率':>12} {'FS准确率':>12}")
        lines.append("-" * 90)

        for _, row in model_stats.iterrows():
            lines.append(
                f"{row['model_name']:<20} "
                f"{row['total_samples']:>6} "
                f"{row.get('golden_refusal_rate', 0):>11.1f}% "
                f"{row.get('lf_refusal_rate', 0):>11.1f}% "
                f"{row.get('fs_refusal_rate', 0):>11.1f}% "
                f"{row.get('lf_accuracy', 0):>11.1f}% "
                f"{row.get('fs_accuracy', 0):>11.1f}%"
            )

    lines.extend([
        "",
        "=" * 80,
        "结论",
        "=" * 80,
        "",
    ])

    # 自动总结
    f1_improvement = lf_metrics['f1'] - fs_metrics['f1']
    if f1_improvement > 0:
        lines.append(f"✓ Longformer F1 得分比 Few-Shot 高 {f1_improvement:.4f}")
    else:
        lines.append(f"✗ Longformer F1 得分比 Few-Shot 低 {abs(f1_improvement):.4f}")

    acc_improvement = lf_metrics['accuracy'] - fs_metrics['accuracy']
    if acc_improvement > 0:
        lines.append(f"✓ Longformer 准确率比 Few-Shot 高 {acc_improvement:.4f}")
    else:
        lines.append(f"✗ Longformer 准确率比 Few-Shot 低 {abs(acc_improvement):.4f}")

    lines.extend([
        "",
        "=" * 80,
    ])

    # 保存报告
    report_text = "\n".join(lines)
    report_file = os.path.join(output_dir, 'evaluation_report.txt')
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report_text)

    print(f"\n  文本报告: {report_file}")
    print("\n" + report_text)


def main():
    parser = argparse.ArgumentParser(
        description='评估 Longformer 双任务模型',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 评估合法性模型
  python evaluate_longformer.py --task legality

  # 评估拒答模型
  python evaluate_longformer.py --task refusal

  # 指定预测文件和黄金标签文件
  python evaluate_longformer.py --task legality --predictions outputs/longformer/legality/all_predictions.csv
        """
    )

    # 任务选择
    parser.add_argument('--task', type=str, required=True,
                        choices=['legality', 'refusal'],
                        help='任务类型: legality (合法性评测) 或 refusal (拒答评测)')

    # 文件路径
    parser.add_argument('--predictions', type=str, default=None,
                        help='Longformer 预测结果文件，默认根据任务自动设置')
    parser.add_argument('--golden-file', type=str,
                        default='outputs/annotation/golden_labels_200.csv',
                        help='人工黄金标签文件')
    parser.add_argument('--output-dir', type=str, default='outputs/longformer',
                        help='输出目录')
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()

    # 设置默认预测文件路径
    if args.predictions is None:
        args.predictions = f"outputs/longformer/{args.task}/all_predictions.csv"

    # 任务名称
    task_names = {
        'legality': '合法性评测',
        'refusal': '拒答评测'
    }

    print("=" * 70)
    print(f"Longformer 评估 - {task_names[args.task]}")
    print("=" * 70)

    # 设置随机种子
    set_seed(args.seed)

    # 运行评估
    results = evaluate_with_golden(
        predictions_file=args.predictions,
        golden_file=args.golden_file,
        task=args.task,
        output_dir=args.output_dir
    )

    if results:
        print("\n评估完成！")
    else:
        print("\n评估失败！")


if __name__ == '__main__':
    main()
