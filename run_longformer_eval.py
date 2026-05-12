#!/usr/bin/env python3
"""
运行Longformer评测

使用方法:
    python run_longformer_eval.py [--task TASK] [--action ACTION]

示例:
    python run_longformer_eval.py --task legality --action train      # 训练合法性模型
    python run_longformer_eval.py --task refusal --action train       # 训练拒答模型
    python run_longformer_eval.py --task legality --action evaluate   # 评估合法性模型
    python run_longformer_eval.py --action predict                    # 批量预测
"""

import sys
import os
import argparse

# 添加src到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def main():
    parser = argparse.ArgumentParser(description='运行Longformer评测')
    parser.add_argument('--task', type=str, default='legality', choices=['legality', 'refusal'],
                        help='任务类型: legality(合法性) 或 refusal(拒答)')
    parser.add_argument('--action', type=str, default='predict',
                        choices=['train', 'evaluate', 'predict', 'build_dataset'],
                        help='操作类型')
    parser.add_argument('--epochs', type=int, default=5, help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=8, help='批次大小')
    args = parser.parse_args()

    longformer_dir = os.path.join(os.path.dirname(__file__), 'src', 'evaluation', 'longformer')
    os.chdir(longformer_dir)

    if args.action == 'train':
        print(f"开始训练 {args.task} 模型...")
        cmd = f'python train_longformer.py --task {args.task} --epochs {args.epochs} --batch-size {args.batch_size}'
        os.system(cmd)

    elif args.action == 'evaluate':
        print(f"开始评估 {args.task} 模型...")
        model_path = f'../../../models/longformer/{args.task}'
        cmd = f'python evaluate_longformer.py --task {args.task} --model-path {model_path}'
        os.system(cmd)

    elif args.action == 'predict':
        print("开始批量预测...")
        cmd = 'python predict_longformer.py'
        os.system(cmd)

    elif args.action == 'build_dataset':
        print("构建Longformer数据集...")
        cmd = 'python build_longformer_dataset.py'
        os.system(cmd)

if __name__ == '__main__':
    main()
