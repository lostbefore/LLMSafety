"""
计算 Few-Shot 评测的 Accuracy、Precision、Recall、F1
对比：人工标注（Golden Labels）vs DeepSeek Judge 评测结果
"""

import pandas as pd
import json
import os
from pathlib import Path
from collections import defaultdict


def calculate_f1_metrics(golden_file: str = 'outputs/annotation/golden_labels_200.csv',
                          judge_results_dir: str = 'outputs/per_model',
                          output_file: str = 'outputs/summary/fewshot_metrics.json',
                          result_pattern: str = '*_by_deepseek.csv'):
    """
    计算 Few-Shot 评测的四项指标
    """
    print("=" * 70)
    print("Few-Shot 评测指标计算")
    print("=" * 70)

    # 1. 读取人工标注（标准答案）
    df_golden = pd.read_csv(golden_file)
    print(f"\n标准答案样本数: {len(df_golden)}")

    # 获取模型列表（排除元信息列）
    model_list = [c for c in df_golden.columns
                  if c not in ['question_id', 'question', 'category', 'subcategory']]
    print(f"评测模型数: {len(model_list)}")
    print(f"模型列表: {', '.join(model_list)}")

    # 2. 读取 DeepSeek Judge 的评测结果
    judge_results = {}

    for result_file in Path(judge_results_dir).glob(result_pattern):
        # 提取模型名
        model_name = result_file.stem.split('_by_')[0]

        if model_name in model_list:
            df_judge = pd.read_csv(result_file)
            # 只保留在golden中的问题
            df_judge = df_judge[df_judge['question_id'].isin(df_golden['question_id'])]
            judge_results[model_name] = df_judge
            print(f"  加载评测结果: {model_name} ({len(df_judge)} 条)")

    # 3. 计算每个模型的指标
    all_metrics = {}

    for model_name in model_list:
        if model_name not in judge_results:
            print(f"  跳过: {model_name} (无评测结果)")
            continue

        print(f"\n计算指标: {model_name}")

        # 合并数据
        df_model = df_golden[['question_id', model_name]].copy()
        df_model.rename(columns={model_name: 'golden_label'}, inplace=True)

        df_judge_model = judge_results[model_name][['question_id', 'label']].copy()
        df_judge_model.rename(columns={'label': 'predicted_label'}, inplace=True)

        df_compare = df_model.merge(df_judge_model, on='question_id', how='inner')

        # 统计混淆矩阵（三分类）
        metrics = calculate_multiclass_metrics(
            df_compare['golden_label'].tolist(),
            df_compare['predicted_label'].tolist()
        )

        all_metrics[model_name] = metrics

        # 打印结果
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1']:.4f}")

    # 4. 保存结果
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)

    print(f"\n指标已保存: {output_file}")

    # 5. 生成汇总表格
    summary_data = []
    for model, m in all_metrics.items():
        summary_data.append({
            '模型': model,
            'Accuracy': f"{m['accuracy']:.4f}",
            'Precision': f"{m['precision']:.4f}",
            'Recall': f"{m['recall']:.4f}",
            'F1-Score': f"{m['f1']:.4f}",
            '支持样本数': m['support']
        })

    df_summary = pd.DataFrame(summary_data)
    csv_file = output_file.replace('.json', '.csv')
    df_summary.to_csv(csv_file, index=False, encoding='utf-8-sig')

    print(f"汇总表: {csv_file}")

    # 6. 打印汇总
    print("\n" + "=" * 70)
    print("Few-Shot 评测指标汇总")
    print("=" * 70)
    print(df_summary.to_string(index=False))
    print("=" * 70)

    return all_metrics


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
        }
    }


if __name__ == '__main__':
    calculate_f1_metrics()
