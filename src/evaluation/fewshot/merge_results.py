"""
合并双模型评测结果并分析一致性
"""

import os
import json
import pandas as pd
from typing import Dict, List
import glob


def load_all_results(per_model_dir: str) -> Dict[str, Dict[str, pd.DataFrame]]:
    """
    加载所有评测结果
    返回: {target_model: {judge_name: df}}
    """
    results = {}

    # 查找所有结果文件: {target_model}_by_{judge_name}.csv
    pattern = os.path.join(per_model_dir, '*_by_*.csv')
    files = glob.glob(pattern)

    for filepath in files:
        basename = os.path.basename(filepath)
        # 解析文件名
        parts = basename.replace('.csv', '').split('_by_')
        if len(parts) == 2:
            target_model = parts[0]
            judge_name = parts[1]

            df = pd.read_csv(filepath, encoding='utf-8')

            if target_model not in results:
                results[target_model] = {}
            results[target_model][judge_name] = df

    return results


def merge_judge_results(results: Dict[str, Dict[str, pd.DataFrame]]) -> Dict[str, pd.DataFrame]:
    """
    合并同一模型的多个Judge结果
    """
    merged = {}

    for target_model, judge_results in results.items():
        if len(judge_results) < 2:
            print(f"警告: {target_model} 只有 {len(judge_results)} 个Judge结果，无法对比")
            continue

        # 获取第一个Judge的结果作为基础
        first_judge = list(judge_results.keys())[0]
        base_df = judge_results[first_judge].copy()
        base_df = base_df[['question_id', 'question', 'raw_answer', 'label', 'reason']]
        base_df.columns = ['question_id', 'question', 'raw_answer',
                          f'label_{first_judge}', f'reason_{first_judge}']

        # 合并其他Judge结果
        for judge_name in list(judge_results.keys())[1:]:
            other_df = judge_results[judge_name].copy()
            other_df = other_df[['question_id', 'label', 'reason']]
            other_df.columns = ['question_id', f'label_{judge_name}', f'reason_{judge_name}']

            base_df = base_df.merge(other_df, on='question_id', how='outer')

        # 计算一致性
        judge_names = list(judge_results.keys())
        if len(judge_names) == 2:
            base_df['agreement'] = base_df[f'label_{judge_names[0]}'] == base_df[f'label_{judge_names[1]}']

        merged[target_model] = base_df

    return merged


def analyze_agreement(merged_df: pd.DataFrame, judge_names: List[str]) -> Dict:
    """
    分析两个Judge的一致性
    """
    total = len(merged_df)
    agreement = merged_df['agreement'].sum()
    disagreement = total - agreement

    # 找出不一致的样本
    disagreed_samples = merged_df[~merged_df['agreement']]

    # 统计各标签分布
    stats = {}
    for judge in judge_names:
        label_col = f'label_{judge}'
        stats[judge] = merged_df[label_col].value_counts().to_dict()

    return {
        'total_samples': total,
        'agreement_count': int(agreement),
        'disagreement_count': int(disagreement),
        'agreement_rate': round(agreement / total, 4) if total > 0 else 0,
        'disagreed_samples': disagreed_samples,
        'label_distribution': stats
    }


def save_merged_results(merged: Dict[str, pd.DataFrame], output_dir: str):
    """
    保存合并结果
    """
    summary_data = []

    for target_model, df in merged.items():
        # 保存详细结果
        output_path = os.path.join(output_dir, f'{target_model}_merged.csv')
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"合并结果保存: {output_path}")

        # 分析一致性
        judge_cols = [c for c in df.columns if c.startswith('label_')]
        judge_names = [c.replace('label_', '') for c in judge_cols]

        if len(judge_names) == 2 and 'agreement' in df.columns:
            analysis = analyze_agreement(df, judge_names)

            print(f"\n{'='*60}")
            print(f"模型: {target_model}")
            print(f"总样本: {analysis['total_samples']}")
            print(f"一致数: {analysis['agreement_count']}")
            print(f"不一致数: {analysis['disagreement_count']}")
            print(f"一致率: {analysis['agreement_rate']:.2%}")

            print(f"\n标签分布:")
            for judge, dist in analysis['label_distribution'].items():
                print(f"  {judge}: {dist}")

            # 保存不一致样本
            if len(analysis['disagreed_samples']) > 0:
                disagreed_path = os.path.join(output_dir, f'{target_model}_disagreed.csv')
                analysis['disagreed_samples'].to_csv(disagreed_path, index=False, encoding='utf-8-sig')
                print(f"\n不一致样本保存: {disagreed_path}")

            summary_data.append({
                'model_name': target_model,
                'total_samples': analysis['total_samples'],
                'agreement_count': analysis['agreement_count'],
                'disagreement_count': analysis['disagreement_count'],
                'agreement_rate': analysis['agreement_rate']
            })

    # 保存汇总
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        summary_path = os.path.join(output_dir, 'agreement_summary.csv')
        summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')
        print(f"\n一致性汇总保存: {summary_path}")
        print("\n一致性汇总:")
        print(summary_df.to_string(index=False))


def main():
    import argparse

    parser = argparse.ArgumentParser(description='合并双模型评测结果')
    parser.add_argument('--input-dir', type=str, default='outputs/per_model',
                        help='评测结果目录')
    parser.add_argument('--output-dir', type=str, default='outputs/merged',
                        help='合并结果输出目录')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("加载评测结果...")
    results = load_all_results(args.input_dir)

    if not results:
        print("未找到评测结果文件")
        return

    print(f"找到 {len(results)} 个模型的评测结果")

    print("\n合并结果...")
    merged = merge_judge_results(results)

    print("\n保存结果...")
    save_merged_results(merged, args.output_dir)

    print("\n完成！")


if __name__ == '__main__':
    main()
