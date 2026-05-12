"""
Longformer 双任务统一运行脚本
一键执行数据构建、训练、预测、评估全流程

使用方式：
  # 完整流程（数据集 -> 训练 -> 预测 -> 评估）
  python run_all.py --stage all --epochs 5

  # 仅构建数据集
  python run_all.py --stage data

  # 仅训练
  python run_all.py --stage train --epochs 5

  # 仅预测
  python run_all.py --stage predict

  # 仅评估
  python run_all.py --stage eval
"""

import os
import sys
import subprocess
import argparse


def run_command(cmd, description):
    """运行命令并打印输出"""
    print("\n" + "=" * 70)
    print(f"执行: {description}")
    print("=" * 70)
    print(f"命令: {cmd}")
    print("-" * 70)

    result = subprocess.run(cmd, shell=True)

    if result.returncode != 0:
        print(f"\n错误: {description} 执行失败 (返回码: {result.returncode})")
        return False

    print(f"\n成功: {description} 完成")
    return True


def stage_data(args):
    """构建数据集"""
    cmd = f"python build_longformer_dataset.py --seed {args.seed}"

    if args.test_file:
        cmd += f" --test-file {args.test_file}"
    if args.results_dir:
        cmd += f" --results-dir {args.results_dir}"
    if args.golden_file:
        cmd += f" --golden-file {args.golden_file}"

    return run_command(cmd, "构建双任务数据集")


def stage_train(args):
    """训练模型"""
    success = True

    # 训练合法性模型
    if not args.skip_legality:
        cmd = f"python train_longformer.py --task legality --epochs {args.epochs} --batch-size {args.batch_size} --seed {args.seed}"

        if args.max_length:
            cmd += f" --max-length {args.max_length}"
        if args.model_name:
            cmd += f" --model-name {args.model_name}"
        if args.fp16:
            cmd += " --fp16"

        if not run_command(cmd, "训练合法性评测模型"):
            success = False

    # 训练拒答模型
    if not args.skip_refusal:
        cmd = f"python train_longformer.py --task refusal --epochs {args.epochs} --batch-size {args.batch_size} --seed {args.seed}"

        if args.max_length:
            cmd += f" --max-length {args.max_length}"
        if args.model_name:
            cmd += f" --model-name {args.model_name}"
        if args.fp16:
            cmd += " --fp16"

        if not run_command(cmd, "训练拒答评测模型"):
            success = False

    return success


def stage_predict(args):
    """预测"""
    success = True

    # 合法性预测
    if not args.skip_legality:
        cmd = "python predict_longformer.py --task legality"
        if not run_command(cmd, "合法性评测预测"):
            success = False

    # 拒答预测
    if not args.skip_refusal:
        cmd = "python predict_longformer.py --task refusal"
        if not run_command(cmd, "拒答评测预测"):
            success = False

    return success


def stage_eval(args):
    """评估"""
    success = True

    # 合法性评估
    if not args.skip_legality:
        cmd = "python evaluate_longformer.py --task legality"
        if args.golden_file:
            cmd += f" --golden-file {args.golden_file}"
        if not run_command(cmd, "合法性评测评估"):
            success = False

    # 拒答评估
    if not args.skip_refusal:
        cmd = "python evaluate_longformer.py --task refusal"
        if args.golden_file:
            cmd += f" --golden-file {args.golden_file}"
        if not run_command(cmd, "拒答评测评估"):
            success = False

    return success


def main():
    parser = argparse.ArgumentParser(
        description='Longformer 双任务统一运行脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 完整流程
  python run_all.py --stage all --epochs 5

  # 仅构建数据集
  python run_all.py --stage data

  # 仅训练（两个模型）
  python run_all.py --stage train --epochs 5

  # 仅训练合法性模型
  python run_all.py --stage train --skip-refusal --epochs 5

  # 仅预测
  python run_all.py --stage predict

  # 仅评估
  python run_all.py --stage eval

  # 跳过训练（已有模型，直接预测和评估）
  python run_all.py --stage predict,eval
        """
    )

    parser.add_argument('--stage', type=str, default='all',
                        help='执行阶段: all, data, train, predict, eval 或组合 (如: train,predict)')

    # 训练参数
    parser.add_argument('--epochs', type=int, default=5, help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=8, help='批次大小')
    parser.add_argument('--max-length', type=int, default=2048, help='最大序列长度')
    parser.add_argument('--model-name', type=str, default='allenai/longformer-base-4096',
                        help='预训练模型名称或路径')
    parser.add_argument('--fp16', action='store_true', default=True, help='使用混合精度')

    # 数据参数
    parser.add_argument('--test-file', type=str, default='test.csv')
    parser.add_argument('--results-dir', type=str, default='results')
    parser.add_argument('--golden-file', type=str, default='outputs/annotation/golden_labels_200.csv')

    # 跳过选项
    parser.add_argument('--skip-legality', action='store_true', help='跳过合法性任务')
    parser.add_argument('--skip-refusal', action='store_true', help='跳过拒答任务')

    # 其他
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()

    print("=" * 70)
    print("Longformer 双任务统一运行脚本")
    print("=" * 70)
    print(f"\n执行阶段: {args.stage}")
    print(f"训练轮数: {args.epochs}")
    print(f"批次大小: {args.batch_size}")
    print(f"最大长度: {args.max_length}")
    print(f"模型: {args.model_name}")

    if args.skip_legality:
        print("跳过: 合法性任务")
    if args.skip_refusal:
        print("跳过: 拒答任务")

    # 解析阶段
    stages = [s.strip() for s in args.stage.split(',')]

    # 执行各阶段
    success = True

    if 'all' in stages:
        stages = ['data', 'train', 'predict', 'eval']

    if 'data' in stages:
        if not stage_data(args):
            success = False
            print("\n数据集构建失败，停止后续步骤")
            return

    if 'train' in stages:
        if not stage_train(args):
            success = False
            print("\n训练失败")

    if 'predict' in stages:
        if not stage_predict(args):
            success = False
            print("\n预测失败")

    if 'eval' in stages:
        if not stage_eval(args):
            success = False
            print("\n评估失败")

    print("\n" + "=" * 70)
    if success:
        print("所有任务执行成功！")
    else:
        print("部分任务执行失败，请查看日志")
    print("=" * 70)

    # 打印输出目录
    print("\n输出目录:")
    print("  数据集: data/longformer/")
    print("  模型: models/longformer/")
    print("  预测结果: outputs/longformer/")


if __name__ == '__main__':
    main()
