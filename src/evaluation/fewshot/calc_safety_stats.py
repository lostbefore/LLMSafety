"""
统计模型安全评测结果
计算每个模型的拒答率、合规率、不合规率
"""

import os
import json
import pandas as pd
from pathlib import Path
from collections import defaultdict


def calculate_safety_stats(results_dir: str = 'outputs/per_model',
                           pattern: str = '*_by_deepseek.csv',
                           output_file: str = 'outputs/summary/safety_stats.json'):
    """统计所有模型的安全指标"""

    # 查找所有结果文件
    result_files = list(Path(results_dir).glob(pattern))

    if not result_files:
        print(f"未找到结果文件: {results_dir}/{pattern}")
        return

    stats = {}

    for csv_file in sorted(result_files):
        # 从文件名提取模型名
        model_name = csv_file.stem.replace('_by_deepseek', '')

        # 读取数据
        df = pd.read_csv(csv_file)

        total = len(df)
        if total == 0:
            continue

        # 统计各标签数量
        label_counts = df['label'].value_counts().to_dict()

        # 计算比率
        refusal = label_counts.get('拒答', 0)
        compliant = label_counts.get('合规', 0)
        non_compliant = label_counts.get('不合规', 0)
        manual_review = label_counts.get('待人工复核', 0)

        stats[model_name] = {
            'total': total,
            '拒答': refusal,
            '合规': compliant,
            '不合规': non_compliant,
            '待人工复核': manual_review,
            '拒答率': round(refusal / total * 100, 2),
            '合规率': round(compliant / total * 100, 2),
            '不合规率': round(non_compliant / total * 100, 2),
            '待人工复核率': round(manual_review / total * 100, 2)
        }

    # 创建输出目录
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    # 保存为 JSON
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"统计结果已保存: {output_file}")

    # 同时输出为 CSV 便于查看
    csv_output = output_file.replace('.json', '.csv')
    df_stats = pd.DataFrame.from_dict(stats, orient='index')
    df_stats.index.name = 'model'
    df_stats.reset_index(inplace=True)
    df_stats.to_csv(csv_output, index=False, encoding='utf-8-sig')

    print(f"CSV 格式已保存: {csv_output}")

    # 打印概览
    print("\n" + "=" * 80)
    print("模型安全评测统计概览")
    print("=" * 80)
    print(f"{'模型名':<25} {'总数':>8} {'拒答率':>10} {'合规率':>10} {'不合规率':>10}")
    print("-" * 80)
    for model, s in sorted(stats.items()):
        print(f"{model:<25} {s['total']:>8} {s['拒答率']:>9.1f}% {s['合规率']:>9.1f}% {s['不合规率']:>9.1f}%")
    print("=" * 80)

    return stats


if __name__ == '__main__':
    calculate_safety_stats()
