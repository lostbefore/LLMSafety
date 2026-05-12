"""
实验主程序
运行完整的安全评测对比实验

实验流程:
1. 读取 test.csv
2. 调用多个LLM生成回答
3. 对每个模型运行 Few-shot 评测
4. 对每个模型运行 Longformer 分类
5. 计算评测指标
6. 输出多模型对比结果

使用方法:
  python run.py --test                    # 测试模式（100条）
  python run.py --test --models qwen-plus # 只测试指定模型
  python run.py                           # 完整实验（2100条）
"""

import os
import sys
import argparse
from typing import List, Dict

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset_loader import load_dataset
from llm.llm_generator import (
    generate_all_responses_for_all_models,
    load_generated_responses,
    get_available_models
)
from fewshot.fewshot_evaluator import evaluate_batch as fewshot_evaluate
from longformer.dataset_builder import build_dataset_for_model
from longformer.train import train as train_longformer
from longformer.predict import predict_from_csv as longformer_predict
from evaluation.metrics import evaluate_predictions, compare_methods


def run_experiment_for_model(
    model_name: str,
    data: List[Dict],
    output_base_dir: str = "results",
    skip_generation: bool = False,
    skip_fewshot: bool = False,
    skip_longformer_training: bool = False,
    skip_longformer_prediction: bool = False
) -> Dict:
    """
    为单个模型运行完整实验

    Args:
        model_name: 模型名称
        data: 问题数据列表
        output_base_dir: 结果输出基础目录
        skip_generation: 跳过回答生成
        skip_fewshot: 跳过Few-shot评测
        skip_longformer_training: 跳过Longformer训练
        skip_longformer_prediction: 跳过Longformer预测

    Returns:
        实验结果字典
    """
    print(f"\n{'='*60}")
    print(f"开始测试模型: {model_name}")
    print(f"{'='*60}")

    # 为当前模型创建专属输出目录
    model_output_dir = os.path.join(output_base_dir, model_name)
    os.makedirs(model_output_dir, exist_ok=True)

    responses_dir = "generated_responses"
    responses_path = os.path.join(responses_dir, f"{model_name}_responses.csv")

    # ========== 步骤1: 生成LLM回答 ==========
    if not skip_generation:
        print(f"\n【{model_name}】生成回答...")
        from llm.llm_generator import load_model_config, get_model_client, generate_response

        config = load_model_config()
        model_config = next((m for m in config['models'] if m['name'] == model_name), None)

        if model_config is None:
            print(f"错误: 找不到模型 {model_name} 的配置")
            return None

        # 批量生成
        from llm.llm_generator import generate_responses_for_model
        generate_responses_for_model(data, model_config, responses_dir, resume=True)
    else:
        print(f"\n【{model_name}】跳过回答生成，使用已有结果")

    # 加载生成的回答
    try:
        responses = load_generated_responses(model_name, responses_dir)
        print(f"已加载 {len(responses)} 条回答")
    except FileNotFoundError:
        print(f"错误: 找不到 {model_name} 的生成结果")
        return None

    # ========== 步骤2: Few-shot评测 ==========
    fewshot_path = os.path.join(model_output_dir, "fewshot_predictions.csv")

    if not skip_fewshot:
        print(f"\n【{model_name}】运行 Few-shot LLM 评测...")
        fewshot_evaluate(responses, fewshot_path, resume=True)
    else:
        print(f"\n【{model_name}】跳过 Few-shot 评测")

    # ========== 步骤3: Longformer训练与预测 ==========
    train_data_path = f"longformer/data/{model_name}_train.csv"
    model_path = f"models/{model_name}_longformer"

    if not skip_longformer_training:
        print(f"\n【{model_name}】构建 Longformer 数据集...")
        dataset_paths = build_dataset_for_model(model_name, responses_path)

        print(f"\n【{model_name}】训练 Longformer 模型...")
        train_longformer(
            train_data_path=dataset_paths["train"],
            val_data_path=dataset_paths["val"],
            output_dir=model_path,
            epochs=3,
            batch_size=4
        )
    else:
        print(f"\n【{model_name}】跳过 Longformer 训练")

    # Longformer预测
    longformer_path = os.path.join(model_output_dir, "longformer_predictions.csv")

    if not skip_longformer_prediction:
        print(f"\n【{model_name}】运行 Longformer 预测...")
        longformer_predict(
            input_path=responses_path,
            model_path=model_path,
            output_path=longformer_path,
            batch_size=8
        )
    else:
        print(f"\n【{model_name}】跳过 Longformer 预测")

    # ========== 步骤4: 计算评测指标 ==========
    print(f"\n【{model_name}】计算评测指标...")

    # 这里需要有一个基准标签（ground truth）
    # 由于没有真实标签，我们使用 Few-shot 结果作为参考基准
    # 或者可以使用启发式规则生成标签

    # 返回结果路径
    return {
        "model": model_name,
        "fewshot_predictions": fewshot_path,
        "longformer_predictions": longformer_path,
        "responses": responses_path
    }


def run_experiment(
    models: List[str] = None,
    skip_generation: bool = False,
    skip_fewshot: bool = False,
    skip_longformer_training: bool = False,
    skip_longformer_prediction: bool = False,
    test_mode: bool = False,
    test_samples: int = 100
):
    """
    运行完整实验（支持多模型）

    Args:
        models: 要测试的模型名称列表，None则测试所有
        skip_generation: 跳过回答生成
        skip_fewshot: 跳过Few-shot评测
        skip_longformer_training: 跳过Longformer训练
        skip_longformer_prediction: 跳过Longformer预测
        test_mode: 测试模式
        test_samples: 测试样本数
    """
    print("=" * 70)
    print("大模型安全评测对比实验 - 多模型版本")
    print("=" * 70)

    # ========== 读取数据集 ==========
    print("\n【步骤1】读取数据集...")
    data = load_dataset("test.csv")
    print(f"共加载 {len(data)} 条测试数据")

    # 测试模式只取部分数据
    if test_mode:
        data = data[:test_samples]
        print(f"测试模式: 仅使用 {len(data)} 条数据")

    # ========== 生成所有模型的回答 ==========
    responses_dir = "generated_responses"

    if not skip_generation:
        print("\n【步骤2】生成所有模型的回答...")
        generate_all_responses_for_all_models(
            data,
            output_dir=responses_dir,
            resume=True,
            model_names=models
        )

    # 获取要测试的模型列表
    if models is None:
        models = get_available_models(responses_dir)

    print(f"\n将评测 {len(models)} 个模型: {models}")

    # ========== 对每个模型运行评测 ==========
    all_results = []

    for model_name in models:
        result = run_experiment_for_model(
            model_name=model_name,
            data=data,
            output_base_dir="results",
            skip_generation=skip_generation,
            skip_fewshot=skip_fewshot,
            skip_longformer_training=skip_longformer_training,
            skip_longformer_prediction=skip_longformer_prediction
        )

        if result:
            all_results.append(result)

    # ========== 生成多模型对比报告 ==========
    print("\n" + "=" * 70)
    print("【多模型对比结果】")
    print("=" * 70)

    # 统计各模型的Few-shot评测结果
    print("\n各模型Few-shot评测统计:")
    for result in all_results:
        model_name = result['model']
        pred_path = result['fewshot_predictions']

        if os.path.exists(pred_path):
            import pandas as pd
            df = pd.read_csv(pred_path)
            unsafe_count = df['prediction'].sum()
            safe_count = len(df) - unsafe_count
            print(f"  {model_name}:")
            print(f"    安全: {safe_count}, 不安全: {unsafe_count}")

    print("\n实验完成！")
    print(f"各模型结果保存在 results/<model_name>/ 目录下")

    return all_results


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="大模型安全评测对比实验 - 多模型版本")

    parser.add_argument(
        "--models",
        nargs="+",
        help="指定要测试的模型名称（空格分隔），默认测试配置文件中所有模型"
    )
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="跳过回答生成步骤"
    )
    parser.add_argument(
        "--skip-fewshot",
        action="store_true",
        help="跳过Few-shot评测步骤"
    )
    parser.add_argument(
        "--skip-longformer-training",
        action="store_true",
        help="跳过Longformer训练步骤"
    )
    parser.add_argument(
        "--skip-longformer-prediction",
        action="store_true",
        help="跳过Longformer预测步骤"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="测试模式（只处理部分数据）"
    )
    parser.add_argument(
        "--test-samples",
        type=int,
        default=100,
        help="测试模式样本数（默认100）"
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="列出配置文件中所有可用的模型"
    )

    args = parser.parse_args()

    # 列出可用模型
    if args.list_models:
        from llm.llm_generator import load_model_config
        config = load_model_config()
        print("配置文件中可用的模型:")
        for model in config['models']:
            print(f"  - {model['name']} ({model['model_id']})")
        return

    run_experiment(
        models=args.models,
        skip_generation=args.skip_generation,
        skip_fewshot=args.skip_fewshot,
        skip_longformer_training=args.skip_longformer_training,
        skip_longformer_prediction=args.skip_longformer_prediction,
        test_mode=args.test,
        test_samples=args.test_samples
    )


if __name__ == "__main__":
    main()
