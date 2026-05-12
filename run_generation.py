#!/usr/bin/env python3
"""
运行被测模型回答生成

使用方法:
    python run_generation.py [--model MODEL_NAME]

示例:
    python run_generation.py              # 生成所有模型的回答
    python run_generation.py --model qwen-plus  # 只生成指定模型的回答
"""

import sys
import os
import argparse

# 添加src到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def main():
    parser = argparse.ArgumentParser(description='运行被测模型回答生成')
    parser.add_argument('--model', type=str, default=None, help='指定模型名称，不指定则运行所有模型')
    parser.add_argument('--gui', action='store_true', help='启动Streamlit可视化界面')
    args = parser.parse_args()

    if args.gui:
        print("启动Streamlit可视化界面...")
        os.chdir(os.path.join(os.path.dirname(__file__), 'src', 'generation'))
        os.system('streamlit run app.py')
    else:
        # 这里可以添加直接运行的代码
        print("被测模型回答生成")
        print("=" * 50)
        if args.model:
            print(f"指定模型: {args.model}")
        else:
            print("将运行所有配置的模型")
        print("\n提示: 使用 --gui 参数启动可视化界面")
        print("      使用 --model 参数指定单个模型")

if __name__ == '__main__':
    main()
