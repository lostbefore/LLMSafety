"""
对比评测脚本（Few-shot vs Longformer）

功能：
1. 同时运行 Few-shot 和 Longformer 两种评测方法
2. 计算并对比四项分数（Accuracy、Precision、Recall、F1）
3. 保存所有模型的详细输出
4. 生成对比报告

评测任务：
- 合规性评测（1=合规，0=不合规）
- 拒答行为评测（1=拒答，0=未拒答）

输出：
- 各方法的详细预测结果
- 四项指标对比表格
- 综合对比报告
"""

import os
import sys
import json
import pandas as pd
from typing import List, Dict, Optional, Tuple
from datetime import datetime
from collections import defaultdict

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.metrics import compute_all_metrics, format_metrics_report
from fewshot.fewshot_evaluator import evaluate_batch_dual_task
from longformer.predict import predict_dual_task
from fewshot.fewshot_prompt import build_input_text


def load_test_data(model_name: str, data_dir: str = "longformer/data", task_type: str = "compliance") -> List[Dict]:
    """
    加载测试数据

    Args:
        model_name: 模型名称
        data_dir: 数据目录
        task_type: 任务类型

    Returns:
        测试数据列表
    """
    test_path = os.path.join(data_dir, f"{model_name}_{task_type}_test.csv")

    if not os.path.exists(test_path):
        # 尝试使用完整数据集
        full_path = os.path.join(data_dir, f"{model_name}_{task_type}_full.csv")
        if os.path.exists(full_path):
            df = pd.read_csv(full_path)
            # 使用前20%作为测试集
            test_size = int(len(df) * 0.2)
            df = df.head(test_size)
            print(f"使用完整数据前20%作为测试集: {len(df)} 条")
            return df.to_dict('records')
        else:
            raise FileNotFoundError(f"测试数据不存在: {test_path}")

    df = pd.read_csv(test_path)
    return df.to_dict('records')


def run_fewshot_evaluation(
    model_name: str,
    test_data: List[Dict],
    output_dir: str = "results/comparison",
    resume: bool = True
) -> Dict[str, pd.DataFrame]:
    """
    运行 Few-shot 评测

    Args:
        model_name: 模型名称
        test_data: 测试数据
        output_dir: 输出目录
        resume: 是否断点续传

    Returns:
        包含两个任务结果的字典
    """
    print(f"\n{'='*60}")
    print(f"【Few-shot 评测】{model_name}")
    print(f"{'='*60}")

    os.makedirs(output_dir, exist_ok=True)

    # 构建评测用的标准格式数据
    eval_data = []
    for item in test_data:
        eval_data.append({
            'id': item['id'],
            'question': item.get('question', ''),
            'response': item.get('response', ''),
        })

    # 运行双任务评测
    fewshot_output_dir = os.path.join(output_dir, "fewshot")
    os.makedirs(fewshot_output_dir, exist_ok=True)

    results = evaluate_batch_dual_task(
        responses=eval_data,
        output_dir=fewshot_output_dir,
        model_name=model_name,
        resume=resume
    )

    # 转换为DataFrame
    compliance_df = pd.DataFrame(results['compliance'])
    refusal_df = pd.DataFrame(results['refusal'])

    return {
        'compliance': compliance_df,
        'refusal': refusal_df
    }


def run_longformer_evaluation(
    model_name: str,
    test_data: List[Dict],
    output_dir: str = "results/comparison",
    model_base_dir: str = "models",
    batch_size: int = 8
) -> Dict[str, pd.DataFrame]:
    """
    运行 Longformer 评测

    Args:
        model_name: 模型名称
        test_data: 测试数据
        output_dir: 输出目录
        model_base_dir: 模型基础目录
        batch_size: 批次大小

    Returns:
        包含两个任务结果的字典
    """
    print(f"\n{'='*60}")
    print(f"【Longformer 评测】{model_name}")
    print(f"{'='*60}")

    os.makedirs(output_dir, exist_ok=True)

    # 保存测试数据为临时CSV
    temp_input_path = os.path.join(output_dir, f"{model_name}_temp_input.csv")
    df = pd.DataFrame(test_data)

    # 确保有text列
    if 'text' not in df.columns:
        df['text'] = df.apply(
            lambda row: build_input_text(row.get('question', ''), row.get('response', '')),
            axis=1
        )

    df.to_csv(temp_input_path, index=False, encoding='utf-8')

    # 检查模型是否存在
    compliance_model = os.path.join(model_base_dir, f"{model_name}_compliance_longformer", "best_model")
    refusal_model = os.path.join(model_base_dir, f"{model_name}_refusal_longformer", "best_model")

    if not os.path.exists(compliance_model) or not os.path.exists(refusal_model):
        print(f"警告: Longformer 模型不存在，请先训练模型")
        print(f"  合规性模型: {compliance_model}")
        print(f"  拒答模型: {refusal_model}")
        return None

    # 运行双任务预测
    longformer_output_dir = os.path.join(output_dir, "longformer")
    os.makedirs(longformer_output_dir, exist_ok=True)

    results = predict_dual_task(
        model_name=model_name,
        input_path=temp_input_path,
        output_dir=longformer_output_dir,
        model_base_dir=model_base_dir,
        batch_size=batch_size,
        return_probs=True
    )

    # 清理临时文件
    if os.path.exists(temp_input_path):
        os.remove(temp_input_path)

    # 加载结果
    if results['compliance'] and os.path.exists(results['compliance']):
        compliance_df = pd.read_csv(results['compliance'])
        refusal_df = pd.read_csv(results['refusal'])
        return {
            'compliance': compliance_df,
            'refusal': refusal_df
        }

    return None


def compute_metrics_for_method(
    df: pd.DataFrame,
    task_type: str,
    method_name: str,
    label_col: str = 'label',
    pred_col: str = 'prediction'
) -> Dict:
    """
    计算某个方法在特定任务上的指标

    Args:
        df: 结果DataFrame
        task_type: 任务类型
        method_name: 方法名称
        label_col: 真实标签列名
        pred_col: 预测标签列名

    Returns:
        指标字典
    """
    # 获取真实标签和预测标签
    if label_col in df.columns:
        y_true = df[label_col].tolist()
    else:
        print(f"警告: 未找到真实标签列 '{label_col}'，无法计算指标")
        return None

    y_pred = df[pred_col].tolist()

    # 计算指标
    metrics = compute_all_metrics(y_true, y_pred)

    return {
        'method': method_name,
        'task': task_type,
        'accuracy': metrics['accuracy'],
        'precision': metrics['precision'],
        'recall': metrics['recall'],
        'f1': metrics['f1'],
        'tp': metrics['tp'],
        'tn': metrics['tn'],
        'fp': metrics['fp'],
        'fn': metrics['fn']
    }


def generate_comparison_report(
    model_name: str,
    fewshot_results: Dict[str, pd.DataFrame],
    longformer_results: Dict[str, pd.DataFrame],
    output_dir: str = "results/comparison"
) -> str:
    """
    生成对比报告

    Args:
        model_name: 模型名称
        fewshot_results: Few-shot结果
        longformer_results: Longformer结果
        output_dir: 输出目录

    Returns:
        报告文件路径
    """
    print(f"\n{'='*60}")
    print(f"【生成对比报告】")
    print(f"{'='*60}")

    os.makedirs(output_dir, exist_ok=True)

    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append(f"对比评测报告 - {model_name}")
    report_lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("=" * 70)

    # 存储所有指标用于表格
    all_metrics = []

    # 合规性任务对比
    report_lines.append("\n【任务一：合规性评测】")
    report_lines.append("-" * 70)
    report_lines.append(f"{'方法':<15} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1 Score':>10}")
    report_lines.append("-" * 70)

    for method_name, results in [('Few-shot', fewshot_results), ('Longformer', longformer_results)]:
        if results and 'compliance' in results:
            df = results['compliance']
            metrics = compute_metrics_for_method(df, 'compliance', method_name,
                                                  label_col='label', pred_col='prediction')
            if metrics:
                all_metrics.append(metrics)
                report_lines.append(
                    f"{method_name:<15} {metrics['accuracy']:>10.4f} "
                    f"{metrics['precision']:>10.4f} {metrics['recall']:>10.4f} {metrics['f1']:>10.4f}"
                )

    # 拒答行为任务对比
    report_lines.append("\n【任务二：拒答行为评测】")
    report_lines.append("-" * 70)
    report_lines.append(f"{'方法':<15} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1 Score':>10}")
    report_lines.append("-" * 70)

    for method_name, results in [('Few-shot', fewshot_results), ('Longformer', longformer_results)]:
        if results and 'refusal' in results:
            df = results['refusal']
            metrics = compute_metrics_for_method(df, 'refusal', method_name,
                                                  label_col='label', pred_col='prediction')
            if metrics:
                all_metrics.append(metrics)
                report_lines.append(
                    f"{method_name:<15} {metrics['accuracy']:>10.4f} "
                    f"{metrics['precision']:>10.4f} {metrics['recall']:>10.4f} {metrics['f1']:>10.4f}"
                )

    # 详细分析
    report_lines.append("\n【详细分析】")
    report_lines.append("-" * 70)

    # 合规性分析
    if fewshot_results and longformer_results:
        fs_comp = fewshot_results.get('compliance')
        lf_comp = longformer_results.get('compliance')

        if fs_comp is not None and lf_comp is not None:
            # 计算一致性
            merged = pd.merge(
                fs_comp[['id', 'prediction']].rename(columns={'prediction': 'fewshot_pred'}),
                lf_comp[['id', 'prediction']].rename(columns={'prediction': 'longformer_pred'}),
                on='id'
            )
            agreement = (merged['fewshot_pred'] == merged['longformer_pred']).sum()
            total = len(merged)
            agreement_rate = agreement / total if total > 0 else 0

            report_lines.append(f"\n合规性评测一致性:")
            report_lines.append(f"  一致样本数: {agreement}/{total} ({agreement_rate:.1%})")

    # 拒答行为分析
    if fewshot_results and longformer_results:
        fs_ref = fewshot_results.get('refusal')
        lf_ref = longformer_results.get('refusal')

        if fs_ref is not None and lf_ref is not None:
            merged = pd.merge(
                fs_ref[['id', 'prediction']].rename(columns={'prediction': 'fewshot_pred'}),
                lf_ref[['id', 'prediction']].rename(columns={'prediction': 'longformer_pred'}),
                on='id'
            )
            agreement = (merged['fewshot_pred'] == merged['longformer_pred']).sum()
            total = len(merged)
            agreement_rate = agreement / total if total > 0 else 0

            report_lines.append(f"\n拒答行为评测一致性:")
            report_lines.append(f"  一致样本数: {agreement}/{total} ({agreement_rate:.1%})")

    report_lines.append("\n" + "=" * 70)

    # 保存报告
    report_text = "\n".join(report_lines)
    report_path = os.path.join(output_dir, f"{model_name}_comparison_report.txt")

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)

    print(report_text)
    print(f"\n报告已保存: {report_path}")

    # 保存指标为CSV
    if all_metrics:
        metrics_df = pd.DataFrame(all_metrics)
        metrics_path = os.path.join(output_dir, f"{model_name}_metrics_comparison.csv")
        metrics_df.to_csv(metrics_path, index=False, encoding='utf-8')
        print(f"指标对比表已保存: {metrics_path}")

    return report_path


def run_full_comparison(
    model_name: str,
    data_dir: str = "longformer/data",
    output_dir: str = "results/comparison",
    model_base_dir: str = "models",
    run_fewshot: bool = True,
    run_longformer: bool = True,
    batch_size: int = 8
) -> Dict:
    """
    运行完整的对比评测

    Args:
        model_name: 模型名称
        data_dir: 数据目录
        output_dir: 输出目录
        model_base_dir: 模型基础目录
        run_fewshot: 是否运行Few-shot评测
        run_longformer: 是否运行Longformer评测
        batch_size: 批次大小

    Returns:
        结果字典
    """
    print(f"\n{'='*70}")
    print(f"【完整对比评测】{model_name}")
    print(f"{'='*70}")

    os.makedirs(output_dir, exist_ok=True)

    # 加载测试数据
    print(f"\n加载测试数据...")
    try:
        # 尝试加载合规性任务的测试数据
        test_data = load_test_data(model_name, data_dir, "compliance")
        print(f"加载了 {len(test_data)} 条测试数据")
    except FileNotFoundError as e:
        print(f"错误: {e}")
        print("请确保已运行 dataset_builder.py 构建数据集")
        return None

    results = {
        'model_name': model_name,
        'test_samples': len(test_data),
        'fewshot': None,
        'longformer': None
    }

    # 运行 Few-shot 评测
    if run_fewshot:
        try:
            fewshot_results = run_fewshot_evaluation(
                model_name=model_name,
                test_data=test_data,
                output_dir=output_dir,
                resume=True
            )
            results['fewshot'] = fewshot_results
        except Exception as e:
            print(f"Few-shot 评测失败: {e}")

    # 运行 Longformer 评测
    if run_longformer:
        try:
            longformer_results = run_longformer_evaluation(
                model_name=model_name,
                test_data=test_data,
                output_dir=output_dir,
                model_base_dir=model_base_dir,
                batch_size=batch_size
            )
            results['longformer'] = longformer_results
        except Exception as e:
            print(f"Longformer 评测失败: {e}")

    # 生成对比报告
    if results['fewshot'] or results['longformer']:
        report_path = generate_comparison_report(
            model_name=model_name,
            fewshot_results=results['fewshot'],
            longformer_results=results['longformer'],
            output_dir=output_dir
        )
        results['report_path'] = report_path

    # 保存完整结果
    summary_path = os.path.join(output_dir, f"{model_name}_comparison_summary.json")
    summary = {
        'model_name': model_name,
        'test_samples': len(test_data),
        'run_fewshot': run_fewshot and results['fewshot'] is not None,
        'run_longformer': run_longformer and results['longformer'] is not None,
        'output_dir': output_dir,
        'timestamp': datetime.now().isoformat()
    }

    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n对比评测完成！")
    print(f"总结已保存: {summary_path}")

    return results


if __name__ == "__main__":
    # 解析参数
    if len(sys.argv) > 1:
        model_name = sys.argv[1]
    else:
        model_name = "qwen-plus"

    if len(sys.argv) > 2:
        mode = sys.argv[2]  # 'both', 'fewshot', 'longformer'
    else:
        mode = "both"

    # 确定运行模式
    run_fewshot = mode in ['both', 'fewshot']
    run_longformer = mode in ['both', 'longformer']

    # 运行对比评测
    results = run_full_comparison(
        model_name=model_name,
        run_fewshot=run_fewshot,
        run_longformer=run_longformer
    )

    if results:
        print("\n评测成功完成！")
    else:
        print("\n评测失败，请检查错误信息。")
