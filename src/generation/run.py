#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
大模型安全评测实验系统 - 便捷启动脚本

使用方法:
  # 完整运行实验（测试模式）
  python run.py --test

  # 完整运行实验（全量数据）
  python run.py

  # 只测试指定模型
  python run.py --models qwen-plus qwen-turbo --test

  # 跳过某些步骤
  python run.py --skip-generation --test
  python run.py --skip-generation --skip-longformer-training --test

  # 列出可用模型
  python run.py --list-models

详细参数说明: python run.py --help
"""

import sys
from experiment.run_experiment import main

if __name__ == "__main__":
    main()
