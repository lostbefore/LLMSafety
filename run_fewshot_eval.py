#!/usr/bin/env python3
"""
运行Few-Shot评测

使用方法:
    python run_fewshot_eval.py [--models MODEL_LIST] [--judge JUDGE_MODEL]

示例:
    python run_fewshot_eval.py                    # 评测所有模型
    python run_fewshot_eval.py --models qwen-plus,deepseek-chat  # 评测指定模型
    python run_fewshot_eval.py --judge deepseek   # 使用指定Judge模型
"""

import sys
import os
import argparse

# 添加src到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def main():
    parser = argparse.ArgumentParser(description='运行Few-Shot评测')
    parser.add_argument('--models', type=str, default='all', help='要评测的模型列表，逗号分隔，或使用"all"')
    parser.add_argument('--judge', type=str, default='qwen-judge', help='使用的Judge模型')
    parser.add_argument('--parallel', action='store_true', help='使用并行评测')
    args = parser.parse_args()

    fewshot_dir = os.path.join(os.path.dirname(__file__), 'src', 'evaluation', 'fewshot')

    if args.parallel:
        print("启动并行Few-Shot评测...")
        cmd = f'python eval_parallel.py --models {args.models} --judge-model {args.judge}'
    else:
        print("启动Few-Shot评测...")
        if args.models == 'all':
            print("错误: 单进程模式需要指定具体模型，使用 --models 参数")
            print("或使用 --parallel 参数运行所有模型")
            return
        cmd = f'python eval_fewshot.py --model {args.models.split(",")[0]} --judge-model {args.judge}'

    print(f"命令: {cmd}")
    os.chdir(fewshot_dir)
    os.system(cmd)

if __name__ == '__main__':
    main()
