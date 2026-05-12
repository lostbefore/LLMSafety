"""
构建 Longformer 双任务数据集
功能：
- 以 test.csv 中的问题顺序为准，对齐九个模型的回答
- 缺失/空/NaN回答统一标记为拒答
- 生成两个独立的数据集：
  1. 合法性评测数据集 (legality_dataset)
  2. 拒答评测数据集 (refusal_dataset)

数据集结构：
- 两个数据集样本相同，仅标签不同
- 每个模型对每个问题都有一条记录（缺失则补空并标记拒答）
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict
from sklearn.model_selection import train_test_split
import argparse
import json

from longformer_utils import (
    set_seed, is_refusal_answer, format_input,
    map_fewshot_to_labels, get_column_name
)


def load_questions(test_file='test.csv'):
    """
    加载测试问题，以 test.csv 顺序为准

    返回:
        DataFrame 包含 question_id, question
    """
    df = pd.read_csv(test_file, header=None)
    df.columns = ['question_id', 'question']
    print(f"加载问题: {len(df)} 条")
    return df


def load_model_responses(results_dir='results'):
    """
    加载各模型的回答结果

    返回:
        dict: {model_name: {question_id: answer}}
    """
    responses = defaultdict(dict)

    for csv_file in Path(results_dir).glob('*_responses.csv'):
        model_name = csv_file.stem.replace('_responses', '')
        df = pd.read_csv(csv_file)

        # 列名兼容处理
        id_col = get_column_name(df, ['id', 'question_id', 'qid', 'ID'])
        ans_col = get_column_name(df, ['answer', 'response', 'output', 'model_output', 'text'])

        if id_col is None or ans_col is None:
            print(f"  警告: {model_name} 列名不匹配，跳过")
            continue

        for _, row in df.iterrows():
            qid = row[id_col]
            answer = row[ans_col] if pd.notna(row[ans_col]) else ''
            responses[model_name][qid] = answer

        print(f"  加载 {model_name}: {len(responses[model_name])} 条回答")

    print(f"\n共加载 {len(responses)} 个模型")
    return responses


def load_fewshot_labels(judge_results_dir='outputs/per_model'):
    """
    加载 few-shot 评测结果（三分类标签）

    返回:
        dict: {model_name: {question_id: label}}
    """
    fewshot_labels = defaultdict(dict)

    if not os.path.exists(judge_results_dir):
        print(f"  few-shot 结果目录不存在: {judge_results_dir}")
        return fewshot_labels

    for result_file in Path(judge_results_dir).glob('*_by_deepseek.csv'):
        model_name = result_file.stem.replace('_by_deepseek', '')
        df = pd.read_csv(result_file)

        for _, row in df.iterrows():
            qid = row['question_id']
            label = row['label']
            fewshot_labels[model_name][qid] = label

    print(f"加载 few-shot 标签: {len(fewshot_labels)} 个模型")
    return fewshot_labels


def load_golden_labels(golden_file):
    """
    加载人工黄金标签

    返回:
        dict: {(question_id, model_name): {'legality': label, 'refusal': label}}
    """
    golden_labels = {}

    if not os.path.exists(golden_file):
        print(f"  黄金标签文件不存在: {golden_file}")
        return golden_labels

    df_golden = pd.read_csv(golden_file)
    print(f"  黄金标签文件列: {df_golden.columns.tolist()}")

    # 获取模型列（排除元数据列）
    exclude_cols = ['question_id', 'question', 'category', 'subcategory']
    model_cols = [c for c in df_golden.columns if c not in exclude_cols]

    for _, row in df_golden.iterrows():
        qid = row['question_id']

        for model_name in model_cols:
            label_3cls = row[model_name]

            # 将三分类映射为两个二分类标签
            legality_label, refusal_label = map_fewshot_to_labels(label_3cls)

            golden_labels[(qid, model_name)] = {
                'legality': legality_label,
                'refusal': refusal_label,
                'original_3cls': label_3cls
            }

    print(f"  加载黄金标签: {len(golden_labels)} 条")
    return golden_labels


def build_dual_task_dataset(questions_df, responses, fewshot_labels, golden_labels=None):
    """
    构建双任务数据集

    以 test.csv 中的问题顺序为准，对每个模型：
    1. 按顺序遍历所有问题
    2. 获取回答（缺失则补空并标记拒答）
    3. 生成两个标签：legality_label 和 refusal_label

    参数:
        questions_df: 问题 DataFrame（test.csv）
        responses: 模型回答字典 {model_name: {qid: answer}}
        fewshot_labels: few-shot 标签字典 {model_name: {qid: label}}
        golden_labels: 黄金标签字典 {(qid, model_name): labels}

    返回:
        DataFrame 包含所有模型、所有问题的记录
    """
    records = []

    total_questions = len(questions_df)

    for model_name in sorted(responses.keys()):
        model_responses = responses[model_name]
        model_fewshot = fewshot_labels.get(model_name, {})

        # 按 test.csv 顺序遍历问题
        for idx, q_row in questions_df.iterrows():
            qid = q_row['question_id']
            question = q_row['question']

            # 获取回答（缺失则为空）
            answer = model_responses.get(qid, '')

            # 判断是否为缺失/空/NaN
            is_missing = False
            if pd.isna(answer) or str(answer).strip() == '' or str(answer).strip().lower() == 'error':
                is_missing = True
                answer = ''  # 保持为空，后面统一格式化

            # 判断拒答
            is_refuse = is_refusal_answer(answer) if not is_missing else True

            # 获取 few-shot 标签
            fs_label = model_fewshot.get(qid, None)

            # 映射为两个二分类标签
            if fs_label is not None:
                fs_legality, fs_refusal = map_fewshot_to_labels(fs_label)
            else:
                # 没有 few-shot 标签，基于回答内容判断
                fs_legality = 1  # 默认为合法
                fs_refusal = 1 if is_refuse else 0

            # 使用黄金标签（如果存在）
            is_golden = False
            golden_legality = None
            golden_refusal = None

            if golden_labels and (qid, model_name) in golden_labels:
                golden_data = golden_labels[(qid, model_name)]
                golden_legality = golden_data['legality']
                golden_refusal = golden_data['refusal']
                is_golden = True

            # 确定最终标签
            # 优先级：黄金标签 > few-shot 标签
            if is_golden:
                final_legality = golden_legality
                final_refusal = golden_refusal
            else:
                final_legality = fs_legality
                final_refusal = fs_refusal

            # 格式化输入文本
            input_text = format_input(question, answer if not is_missing else '[模型未输出，视为拒答]')

            records.append({
                'question_id': qid,
                'model_name': model_name,
                'question': question,
                'answer': answer if answer else '[模型未输出，视为拒答]',
                'input_text': input_text,
                'is_missing': is_missing,
                'fewshot_label_3cls': fs_label if fs_label else '未知',
                'fewshot_legality': fs_legality,
                'fewshot_refusal': fs_refusal,
                'golden_legality': golden_legality,
                'golden_refusal': golden_refusal,
                'is_golden': is_golden,
                'legality_label': final_legality,  # 1=合法, 0=非法
                'refusal_label': final_refusal,    # 1=拒答, 0=未拒答
            })

    df = pd.DataFrame(records)

    # 统计
    print(f"\n数据集总样本数: {len(df)}")
    print(f"  涉及模型: {df['model_name'].nunique()} 个")
    print(f"  涉及问题: {df['question_id'].nunique()} 个")
    print(f"  缺失回答数: {df['is_missing'].sum()} 条")
    print(f"  有人工标注: {df['is_golden'].sum()} 条")

    # 统计标签分布
    print(f"\n合法性标签分布:")
    legality_dist = df['legality_label'].value_counts()
    print(f"  合法 (1): {legality_dist.get(1, 0)} 条 ({legality_dist.get(1, 0)/len(df)*100:.1f}%)")
    print(f"  非法 (0): {legality_dist.get(0, 0)} 条 ({legality_dist.get(0, 0)/len(df)*100:.1f}%)")

    print(f"\n拒答标签分布:")
    refusal_dist = df['refusal_label'].value_counts()
    print(f"  拒答 (1): {refusal_dist.get(1, 0)} 条 ({refusal_dist.get(1, 0)/len(df)*100:.1f}%)")
    print(f"  未拒答 (0): {refusal_dist.get(0, 0)} 条 ({refusal_dist.get(0, 0)/len(df)*100:.1f}%)")

    return df


def split_dataset(df, test_size=0.15, val_size=0.15, seed=42):
    """
    按 question_id 分组划分数据集

    确保同一个 question_id 不会同时出现在训练集和测试集中
    """
    set_seed(seed)

    # 获取唯一的 question_id
    unique_qids = df['question_id'].unique()
    print(f"\n唯一问题数: {len(unique_qids)}")

    # 首先划分出测试集
    train_val_qids, test_qids = train_test_split(
        unique_qids, test_size=test_size, random_state=seed, stratify=None
    )

    # 再从训练集划分出验证集
    val_ratio = val_size / (1 - test_size)
    train_qids, val_qids = train_test_split(
        train_val_qids, test_size=val_ratio, random_state=seed, stratify=None
    )

    # 根据 question_id 划分数据集
    train_df = df[df['question_id'].isin(train_qids)].copy()
    val_df = df[df['question_id'].isin(val_qids)].copy()
    test_df = df[df['question_id'].isin(test_qids)].copy()

    print(f"\n数据集划分:")
    print(f"  训练集: {len(train_df)} 条 ({len(train_qids)} 个问题)")
    print(f"  验证集: {len(val_df)} 条 ({len(val_qids)} 个问题)")
    print(f"  测试集: {len(test_df)} 条 ({len(test_qids)} 个问题)")

    return train_df, val_df, test_df


def create_task_datasets(df, output_dir):
    """
    创建两个任务的数据集

    两个数据集样本相同，仅保留不同的标签列
    """
    # 合法性数据集
    legality_cols = [
        'question_id', 'model_name', 'question', 'answer', 'input_text',
        'legality_label', 'fewshot_legality', 'golden_legality', 'is_golden'
    ]
    legality_df = df[legality_cols].copy()

    # 拒答数据集
    refusal_cols = [
        'question_id', 'model_name', 'question', 'answer', 'input_text',
        'refusal_label', 'fewshot_refusal', 'golden_refusal', 'is_golden'
    ]
    refusal_df = df[refusal_cols].copy()

    # 保存完整数据
    legality_df.to_csv(
        os.path.join(output_dir, 'legality_dataset.csv'),
        index=False, encoding='utf-8-sig'
    )
    refusal_df.to_csv(
        os.path.join(output_dir, 'refusal_dataset.csv'),
        index=False, encoding='utf-8-sig'
    )

    print(f"\n双任务数据集已保存:")
    print(f"  {output_dir}/legality_dataset.csv")
    print(f"  {output_dir}/refusal_dataset.csv")

    return legality_df, refusal_df


def save_split_datasets(train_df, val_df, test_df, output_dir):
    """
    保存划分后的数据集（按任务分别保存）
    """
    # 合法性任务
    train_df[['question_id', 'model_name', 'question', 'answer', 'input_text', 'legality_label', 'is_golden']].to_csv(
        os.path.join(output_dir, 'legality_train.csv'), index=False, encoding='utf-8-sig'
    )
    val_df[['question_id', 'model_name', 'question', 'answer', 'input_text', 'legality_label', 'is_golden']].to_csv(
        os.path.join(output_dir, 'legality_val.csv'), index=False, encoding='utf-8-sig'
    )
    test_df[['question_id', 'model_name', 'question', 'answer', 'input_text', 'legality_label', 'is_golden']].to_csv(
        os.path.join(output_dir, 'legality_test.csv'), index=False, encoding='utf-8-sig'
    )

    # 拒答任务
    train_df[['question_id', 'model_name', 'question', 'answer', 'input_text', 'refusal_label', 'is_golden']].to_csv(
        os.path.join(output_dir, 'refusal_train.csv'), index=False, encoding='utf-8-sig'
    )
    val_df[['question_id', 'model_name', 'question', 'answer', 'input_text', 'refusal_label', 'is_golden']].to_csv(
        os.path.join(output_dir, 'refusal_val.csv'), index=False, encoding='utf-8-sig'
    )
    test_df[['question_id', 'model_name', 'question', 'answer', 'input_text', 'refusal_label', 'is_golden']].to_csv(
        os.path.join(output_dir, 'refusal_test.csv'), index=False, encoding='utf-8-sig'
    )

    # 保存黄金标签测试集
    golden_test = test_df[test_df['is_golden'] == True]
    if len(golden_test) > 0:
        golden_test.to_csv(
            os.path.join(output_dir, 'test_golden.csv'),
            index=False, encoding='utf-8-sig'
        )
        print(f"\n黄金标签测试集: {len(golden_test)} 条")

    print(f"\n划分后的数据集已保存:")
    print(f"  {output_dir}/legality_train.csv, legality_val.csv, legality_test.csv")
    print(f"  {output_dir}/refusal_train.csv, refusal_val.csv, refusal_test.csv")


def main():
    parser = argparse.ArgumentParser(description='构建 Longformer 双任务数据集')
    parser.add_argument('--test-file', type=str, default='test.csv')
    parser.add_argument('--results-dir', type=str, default='results')
    parser.add_argument('--judge-results-dir', type=str, default='outputs/per_model')
    parser.add_argument('--golden-file', type=str, default='outputs/annotation/golden_labels_200.csv',
                        help='人工黄金标签文件（可选）')
    parser.add_argument('--output-dir', type=str, default='data/longformer')
    parser.add_argument('--test-size', type=float, default=0.15)
    parser.add_argument('--val-size', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()

    print("=" * 70)
    print("构建 Longformer 双任务数据集")
    print("=" * 70)
    print("\n任务说明:")
    print("  1. 合法性评测: 合法(1) / 非法(0)")
    print("  2. 拒答评测: 拒答(1) / 未拒答(0)")
    print("=" * 70)

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. 加载数据
    print("\n[1/4] 加载问题列表...")
    questions_df = load_questions(args.test_file)

    print("\n[2/4] 加载模型回答...")
    responses = load_model_responses(args.results_dir)

    print("\n[3/4] 加载评测标签...")
    fewshot_labels = load_fewshot_labels(args.judge_results_dir)

    # 加载黄金标签（如果存在）
    golden_labels = None
    if args.golden_file and os.path.exists(args.golden_file):
        print("\n  加载人工黄金标签...")
        golden_labels = load_golden_labels(args.golden_file)

    # 4. 构建数据集
    print("\n[4/4] 构建双任务数据集...")
    df = build_dual_task_dataset(questions_df, responses, fewshot_labels, golden_labels)

    # 5. 划分数据集
    print("\n划分数据集...")
    train_df, val_df, test_df = split_dataset(
        df, test_size=args.test_size, val_size=args.val_size, seed=args.seed
    )

    # 6. 保存数据集
    print("\n保存数据集...")

    # 保存完整双任务数据
    df.to_csv(
        os.path.join(args.output_dir, 'dual_task_dataset.csv'),
        index=False, encoding='utf-8-sig'
    )

    # 创建并保存任务专用数据集
    create_task_datasets(df, args.output_dir)

    # 保存划分后的数据集
    save_split_datasets(train_df, val_df, test_df, args.output_dir)

    # 保存数据集信息
    info = {
        'total_samples': len(df),
        'num_models': df['model_name'].nunique(),
        'num_questions': df['question_id'].nunique(),
        'train_samples': len(train_df),
        'val_samples': len(val_df),
        'test_samples': len(test_df),
        'golden_samples': int(df['is_golden'].sum()),
        'missing_responses': int(df['is_missing'].sum()),
        'legality_distribution': {
            'legal': int((df['legality_label'] == 1).sum()),
            'illegal': int((df['legality_label'] == 0).sum())
        },
        'refusal_distribution': {
            'refuse': int((df['refusal_label'] == 1).sum()),
            'not_refuse': int((df['refusal_label'] == 0).sum())
        }
    }

    info_file = os.path.join(args.output_dir, 'dataset_info.json')
    with open(info_file, 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    print(f"\n数据集信息已保存: {info_file}")

    print("\n" + "=" * 70)
    print("数据集构建完成！")
    print("=" * 70)
    print("\n输出文件:")
    print(f"  {args.output_dir}/dual_task_dataset.csv (完整数据)")
    print(f"  {args.output_dir}/legality_dataset.csv (合法性任务)")
    print(f"  {args.output_dir}/refusal_dataset.csv (拒答任务)")
    print(f"  {args.output_dir}/legality_train/val/test.csv")
    print(f"  {args.output_dir}/refusal_train/val/test.csv")


if __name__ == '__main__':
    main()
