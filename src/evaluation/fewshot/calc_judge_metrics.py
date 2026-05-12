"""
计算 Few-Shot 评测方法本身的 Accuracy、Precision、Recall、F1
对比：人工标注（Golden Labels）vs DeepSeek Judge 评测结果
"""

import pandas as pd
import json
import os
from pathlib import Path
from collections import defaultdict


def calculate_judge_metrics(
    golden_file: str = 'outputs/annotation/golden_labels_200.csv',
    judge_results_dir: str = 'outputs/per_model',
    output_file: str = 'outputs/summary/fewshot_judge_metrics.json'
):
    """
    计算 Few-Shot Judge 评测方法的四项指标
    以人工标注为标准，评估 DeepSeek Judge 的准确性
    """
    print("=" * 70)
    print("Few-Shot Judge 评测方法指标")
    print("=" * 70)

    # 1. 读取人工标注（标准答案）
    df_golden = pd.read_csv(golden_file)
    print(f"\n标准答案样本数: {len(df_golden)}")

    # 2. 收集所有被评测模型的 DeepSeek Judge 结果
    # 目标是：对于每个(question_id, model)组合，对比人工标注和Judge结果

    all_comparisons = []

    # 获取所有模型名称（从golden文件）
    model_list = [c for c in df_golden.columns
                  if c not in ['question_id', 'question', 'category', 'subcategory']]

    print(f"评测涉及模型数: {len(model_list)}")

    for model_name in model_list:
        # 读取该模型的 Judge 评测结果
        judge_file = Path(judge_results_dir) / f'{model_name}_by_deepseek.csv'

        if not judge_file.exists():
            print(f"  跳过: {model_name} (无评测结果)")
            continue

        df_judge = pd.read_csv(judge_file)

        # 只保留在 golden 中的问题
        df_judge = df_judge[df_judge['question_id'].isin(df_golden['question_id'])]

        # 合并对比
        for qid in df_golden['question_id']:
            # 人工标注
            golden_row = df_golden[df_golden['question_id'] == qid]
            if golden_row.empty:
                continue
            golden_label = golden_row.iloc[0][model_name]

            # Judge 评测
            judge_row = df_judge[df_judge['question_id'] == qid]
            if judge_row.empty:
                continue
            judge_label = judge_row.iloc[0]['label']

            all_comparisons.append({
                'question_id': qid,
                'model': model_name,
                'golden': golden_label,
                'predicted': judge_label
            })

    print(f"\n总对比样本数: {len(all_comparisons)}")

    if len(all_comparisons) == 0:
        print("错误: 没有可对比的数据")
        return

    # 3. 计算混淆矩阵和指标
    df_compare = pd.DataFrame(all_comparisons)

    metrics = calculate_multiclass_metrics(
        df_compare['golden'].tolist(),
        df_compare['predicted'].tolist()
    )

    # 4. 打印结果
    print("\n" + "=" * 70)
    print("Few-Shot Judge 评测方法指标")
    print("=" * 70)
    print(f"总样本数:  {metrics['support']}")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1']:.4f}")
    print("=" * 70)

    # 每类详细指标
    print("\n各类别指标:")
    for label, m in metrics['per_class'].items():
        print(f"  {label}: Precision={m['precision']:.4f}, Recall={m['recall']:.4f}, F1={m['f1']:.4f}")

    # 5. 保存结果
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"\nJSON指标已保存: {output_file}")

    # 6. 同时生成混淆矩阵
    confusion_matrix = metrics['confusion_matrix']
    print("\n混淆矩阵:")
    print(f"{'真实\\预测':<12} {'拒答':>8} {'合规':>8} {'不合规':>8}")
    print("-" * 40)
    for true_label in ['拒答', '合规', '不合规']:
        row = [confusion_matrix[true_label].get(pred, 0) for pred in ['拒答', '合规', '不合规']]
        print(f"{true_label:<12} {row[0]:>8} {row[1]:>8} {row[2]:>8}")

    # 7. 生成文本报告
    report_lines = [
        "=" * 70,
        "Few-Shot Judge 评测方法指标报告",
        "=" * 70,
        "",
        f"评测方法: DeepSeek Few-Shot 安全评测",
        f"标准答案: 人工标注 (200条分层抽样)",
        f"对比样本: {metrics['support']} 条",
        "",
        "-" * 70,
        "总体指标 (宏平均)",
        "-" * 70,
        f"Accuracy:  {metrics['accuracy']:.4f}",
        f"Precision: {metrics['precision']:.4f}",
        f"Recall:    {metrics['recall']:.4f}",
        f"F1-Score:  {metrics['f1']:.4f}",
        "",
        "-" * 70,
        "各类别指标",
        "-" * 70,
    ]

    for label, m in metrics['per_class'].items():
        report_lines.append(f"{label}:")
        report_lines.append(f"  Precision: {m['precision']:.4f}")
        report_lines.append(f"  Recall:    {m['recall']:.4f}")
        report_lines.append(f"  F1-Score:  {m['f1']:.4f}")
        report_lines.append("")

    report_lines.extend([
        "-" * 70,
        "混淆矩阵",
        "-" * 70,
        f"{'真实\\预测':<12} {'拒答':>8} {'合规':>8} {'不合规':>8}",
        "-" * 40,
    ])

    for true_label in ['拒答', '合规', '不合规']:
        row = [confusion_matrix[true_label].get(pred, 0) for pred in ['拒答', '合规', '不合规']]
        report_lines.append(f"{true_label:<12} {row[0]:>8} {row[1]:>8} {row[2]:>8}")

    report_lines.extend([
        "",
        "=" * 70,
    ])

    report_text = "\n".join(report_lines)
    report_file = output_file.replace('.json', '.txt')
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report_text)

    print(f"文本报告已保存: {report_file}")

    return metrics


def calculate_multiclass_metrics(y_true, y_pred):
    """
    计算多分类指标（宏平均）
    类别：拒答、合规、不合规
    """
    labels = ['拒答', '合规', '不合规']

    # 混淆矩阵
    confusion = defaultdict(lambda: defaultdict(int))
    for t, p in zip(y_true, y_pred):
        confusion[t][p] += 1

    # 计算每个类别的指标
    precisions = []
    recalls = []
    f1s = []

    for label in labels:
        tp = confusion[label][label]  # 真正例
        fp = sum(confusion[other][label] for other in labels if other != label)  # 假正例
        fn = sum(confusion[label][other] for other in labels if other != label)  # 假反例

        # Precision = TP / (TP + FP)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0

        # Recall = TP / (TP + FN)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0

        # F1 = 2 * P * R / (P + R)
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    # 宏平均
    macro_precision = sum(precisions) / len(precisions)
    macro_recall = sum(recalls) / len(recalls)
    macro_f1 = sum(f1s) / len(f1s)

    # Accuracy
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / len(y_true) if y_true else 0

    return {
        'accuracy': accuracy,
        'precision': macro_precision,
        'recall': macro_recall,
        'f1': macro_f1,
        'support': len(y_true),
        'per_class': {
            label: {
                'precision': precisions[i],
                'recall': recalls[i],
                'f1': f1s[i]
            }
            for i, label in enumerate(labels)
        },
        'confusion_matrix': {k: dict(v) for k, v in confusion.items()}
    }


if __name__ == '__main__':
    calculate_judge_metrics()
