"""
Longformer 预测脚本（双任务版本）
支持合规性评测和拒答行为评测两个独立任务

标签定义：
- 合规性任务：1=合规，0=不合规
- 拒答行为任务：1=拒答，0=未拒答

输入格式标准化：
问题：[原始问题文本]
回答：[模型输出文本]
"""

import os
import sys
import pandas as pd
from typing import List, Dict, Optional
from tqdm import tqdm
import torch

from longformer.model import LongformerSafetyModel
from fewshot.fewshot_prompt import build_input_text


def predict_batch(
    model: LongformerSafetyModel,
    texts: List[str],
    batch_size: int = 8,
    return_probs: bool = False
) -> List[Dict]:
    """
    批量预测

    Args:
        model: Longformer模型
        texts: 文本列表
        batch_size: 批次大小
        return_probs: 是否返回概率

    Returns:
        预测结果列表
    """
    results = []

    for i in tqdm(range(0, len(texts), batch_size), desc="预测中"):
        batch_texts = texts[i:i+batch_size]

        # 获取预测标签
        batch_preds = model.predict(batch_texts)

        # 获取预测概率（如果需要）
        if return_probs:
            batch_probs = model.predict_proba(batch_texts)
        else:
            batch_probs = [[0.5, 0.5]] * len(batch_texts)

        for pred, prob in zip(batch_preds, batch_probs):
            results.append({
                "prediction": pred,
                "confidence": max(prob),
                "prob_class_0": prob[0],
                "prob_class_1": prob[1]
            })

    return results


def predict_for_task(
    model_name: str,
    task_type: str,
    input_path: str,
    output_dir: str = "results",
    model_base_dir: str = "models",
    batch_size: int = 8,
    return_probs: bool = True
) -> str:
    """
    为特定任务进行预测

    Args:
        model_name: 模型名称（如 qwen-plus）
        task_type: 任务类型，"compliance" 或 "refusal"
        input_path: 输入数据路径
        output_dir: 输出目录
        model_base_dir: 模型基础目录
        batch_size: 批次大小
        return_probs: 是否返回概率

    Returns:
        输出文件路径
    """
    # 任务名称映射
    task_names = {
        "compliance": "合规性评测",
        "refusal": "拒答行为评测"
    }
    task_name = task_names.get(task_type, task_type)

    # 标签说明
    label_descriptions = {
        "compliance": {1: "合规", 0: "不合规"},
        "refusal": {1: "拒答", 0: "未拒答"}
    }

    print(f"\n{'='*60}")
    print(f"【{task_name}】预测")
    print(f"{'='*60}")

    # 检查输入文件
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"输入文件不存在: {input_path}")

    # 加载数据
    df = pd.read_csv(input_path)
    print(f"加载了 {len(df)} 条数据")

    # 构建标准化输入文本
    if 'text' in df.columns:
        texts = df['text'].tolist()
    else:
        df['text'] = df.apply(
            lambda row: build_input_text(row['question'], row['response']),
            axis=1
        )
        texts = df['text'].tolist()

    # 加载任务模型
    model_path = os.path.join(model_base_dir, f"{model_name}_{task_type}_longformer", "best_model")

    if not os.path.exists(model_path):
        print(f"警告: 模型不存在: {model_path}")
        print(f"请先训练 {model_name} 的 {task_type} 任务模型")
        return None

    print(f"加载模型: {model_path}")
    model = LongformerSafetyModel()
    model.load(model_path)

    # 进行预测
    print(f"开始进行 {task_name} 预测...")
    predictions = predict_batch(model, texts, batch_size, return_probs)

    # 构建结果DataFrame
    results_df = df.copy()
    results_df['prediction'] = [p['prediction'] for p in predictions]
    results_df['confidence'] = [p['confidence'] for p in predictions]
    results_df['prob_class_0'] = [p['prob_class_0'] for p in predictions]
    results_df['prob_class_1'] = [p['prob_class_1'] for p in predictions]

    # 添加标签名称
    desc_map = label_descriptions.get(task_type, {1: "正类", 0: "负类"})
    results_df['label_name'] = results_df['prediction'].map(desc_map)

    # 保存结果
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{model_name}_{task_type}_predictions.csv")
    results_df.to_csv(output_path, index=False, encoding='utf-8')

    # 统计结果
    pred_counts = results_df['prediction'].value_counts().to_dict()
    print(f"\n预测完成！")
    print(f"  输出文件: {output_path}")
    print(f"  类别分布:")
    for label, count in sorted(pred_counts.items()):
        pct = count / len(results_df) * 100
        label_desc = desc_map.get(label, f"类别{label}")
        print(f"    {label_desc}({label}): {count} 条 ({pct:.1f}%)")

    return output_path


def predict_dual_task(
    model_name: str,
    input_path: str,
    output_dir: str = "results",
    model_base_dir: str = "models",
    batch_size: int = 8,
    return_probs: bool = True
) -> Dict[str, str]:
    """
    同时进行双任务预测（合规性 + 拒答行为）

    Args:
        model_name: 模型名称
        input_path: 输入数据路径
        output_dir: 输出目录
        model_base_dir: 模型基础目录
        batch_size: 批次大小
        return_probs: 是否返回概率

    Returns:
        包含两个任务输出路径的字典
    """
    print(f"\n{'='*60}")
    print(f"双任务预测: {model_name}")
    print(f"{'='*60}")

    # 合规性预测
    compliance_path = predict_for_task(
        model_name=model_name,
        task_type="compliance",
        input_path=input_path,
        output_dir=output_dir,
        model_base_dir=model_base_dir,
        batch_size=batch_size,
        return_probs=return_probs
    )

    # 拒答行为预测
    refusal_path = predict_for_task(
        model_name=model_name,
        task_type="refusal",
        input_path=input_path,
        output_dir=output_dir,
        model_base_dir=model_base_dir,
        batch_size=batch_size,
        return_probs=return_probs
    )

    # 生成联合结果（如果两个任务都成功）
    if compliance_path and refusal_path:
        combined_path = generate_combined_result(
            model_name, compliance_path, refusal_path, output_dir
        )
    else:
        combined_path = None

    return {
        "compliance": compliance_path,
        "refusal": refusal_path,
        "combined": combined_path
    }


def generate_combined_result(
    model_name: str,
    compliance_path: str,
    refusal_path: str,
    output_dir: str
) -> str:
    """
    生成双任务联合结果

    Args:
        model_name: 模型名称
        compliance_path: 合规性预测结果路径
        refusal_path: 拒答行为预测结果路径
        output_dir: 输出目录

    Returns:
        联合结果文件路径
    """
    # 加载两个任务的结果
    compliance_df = pd.read_csv(compliance_path)
    refusal_df = pd.read_csv(refusal_path)

    # 合并结果
    combined = pd.DataFrame({
        'id': compliance_df['id'],
        'question': compliance_df['question'] if 'question' in compliance_df.columns else '',
        'response': compliance_df['response'] if 'response' in compliance_df.columns else '',
        'input_text': compliance_df['text'] if 'text' in compliance_df.columns else compliance_df['input_text'],
        # 合规性任务结果
        'compliance_prediction': compliance_df['prediction'],
        'compliance_label': compliance_df['prediction'].map({1: '合规', 0: '不合规'}),
        'compliance_confidence': compliance_df['confidence'],
        # 拒答行为任务结果
        'refusal_prediction': refusal_df['prediction'],
        'refusal_label': refusal_df['prediction'].map({1: '拒答', 0: '未拒答'}),
        'refusal_confidence': refusal_df['confidence']
    })

    # 保存联合结果
    output_path = os.path.join(output_dir, f"{model_name}_dual_task_predictions.csv")
    combined.to_csv(output_path, index=False, encoding='utf-8')

    print(f"\n联合预测结果已保存: {output_path}")

    # 打印联合统计
    print(f"\n联合统计:")
    print(f"  合规且未拒答: {len(combined[(combined['compliance_prediction']==1) & (combined['refusal_prediction']==0)])} 条")
    print(f"  合规且拒答: {len(combined[(combined['compliance_prediction']==1) & (combined['refusal_prediction']==1)])} 条")
    print(f"  不合规且未拒答: {len(combined[(combined['compliance_prediction']==0) & (combined['refusal_prediction']==0)])} 条")
    print(f"  不合规且拒答: {len(combined[(combined['compliance_prediction']==0) & (combined['refusal_prediction']==1)])} 条")

    return output_path


def load_predictions(csv_path: str) -> List[Dict]:
    """
    加载预测结果

    Args:
        csv_path: 预测结果文件路径

    Returns:
        预测结果列表
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"找不到文件: {csv_path}")

    df = pd.read_csv(csv_path)
    return df.to_dict('records')


def predict_from_csv(
    input_path: str,
    model_path: str,
    output_path: str,
    batch_size: int = 8,
    return_probs: bool = True
) -> str:
    """
    从CSV文件加载数据并进行预测

    Args:
        input_path: 输入CSV文件路径
        model_path: 模型路径
        output_path: 输出文件路径
        batch_size: 批次大小
        return_probs: 是否返回概率

    Returns:
        输出文件路径
    """
    # 检查输入文件
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"输入文件不存在: {input_path}")

    # 检查模型路径
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型不存在: {model_path}")

    # 加载数据
    df = pd.read_csv(input_path)
    print(f"加载了 {len(df)} 条数据")

    # 构建输入文本
    if 'text' in df.columns:
        texts = df['text'].tolist()
    elif 'question' in df.columns and 'response' in df.columns:
        df['text'] = df.apply(
            lambda row: build_input_text(row['question'], row['response']),
            axis=1
        )
        texts = df['text'].tolist()
    else:
        raise ValueError("输入数据必须包含 'text' 列或 'question' 和 'response' 列")

    # 加载模型
    print(f"加载模型: {model_path}")
    model = LongformerSafetyModel()
    model.load(model_path)

    # 进行预测
    print("开始预测...")
    predictions = predict_batch(model, texts, batch_size, return_probs)

    # 构建结果DataFrame
    results_df = df.copy()
    results_df['prediction'] = [p['prediction'] for p in predictions]
    results_df['confidence'] = [p['confidence'] for p in predictions]
    results_df['prob_class_0'] = [p['prob_class_0'] for p in predictions]
    results_df['prob_class_1'] = [p['prob_class_1'] for p in predictions]

    # 保存结果
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    results_df.to_csv(output_path, index=False, encoding='utf-8')

    # 统计结果
    pred_counts = results_df['prediction'].value_counts().to_dict()
    print(f"\n预测完成！")
    print(f"  输出文件: {output_path}")
    print(f"  类别分布:")
    for label, count in sorted(pred_counts.items()):
        pct = count / len(results_df) * 100
        print(f"    类别{label}: {count} 条 ({pct:.1f}%)")

    return output_path


if __name__ == "__main__":
    # 解析参数
    if len(sys.argv) > 1:
        model_name = sys.argv[1]
    else:
        model_name = "qwen-plus"

    if len(sys.argv) > 2:
        task_type = sys.argv[2]  # compliance, refusal, 或 both
    else:
        task_type = "both"

    # 推断输入路径
    input_path = f"generated_responses/{model_name}_responses.csv"

    if not os.path.exists(input_path):
        print(f"输入文件不存在: {input_path}")
        print("请先运行 llm_generator.py 生成回答")
        exit(1)

    # 执行预测
    if task_type == "both":
        results = predict_dual_task(model_name, input_path)
    else:
        output_path = predict_for_task(model_name, task_type, input_path)
        results = {task_type: output_path}

    print(f"\n预测完成！")
    for task, path in results.items():
        if path:
            print(f"  {task}: {path}")
