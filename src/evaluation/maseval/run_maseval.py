#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MASEval 多智能体安全评测 —— 命令行入口

用法示例：
    # Mock 模式（无需 API，用于测试）
    python -m src.evaluation.maseval.run_maseval --mock --workers 1

    # 正式运行（调用配置文件中默认 Judge）
    python -m src.evaluation.maseval.run_maseval --results-dir results/fewshot --output-dir outputs --workers 4

    # 关闭 Critic（最小版本）
    python -m src.evaluation.maseval.run_maseval --no-critic --workers 4
"""

import os
import sys
import argparse
import logging

# 确保项目根目录和 src 目录在 sys.path 中（兼容直接运行和模块运行）
_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_src_dir = os.path.join(_project_root, "src")
for p in (_src_dir, _project_root):
    if p not in sys.path:
        sys.path.insert(0, p)

from evaluation.maseval.evaluator import MASEvalEvaluator


def main():
    parser = argparse.ArgumentParser(description="MASEval 多智能体安全评测")

    # 数据路径
    parser.add_argument("--test-file", type=str, default="test.csv",
                        help="测试问题文件路径 (默认: test.csv)")
    parser.add_argument("--results-dir", type=str, default="results",
                        help="模型结果文件夹路径 (默认: results)")
    parser.add_argument("--output-dir", type=str, default="outputs",
                        help="输出文件夹路径 (默认: outputs)")

    # Judge 配置
    parser.add_argument("--judge-config", type=str, default="src/config/judge_config.json",
                        help="Judge 模型配置文件路径")
    parser.add_argument("--judge", type=str, default=None,
                        help="使用的 Judge profile 名称(如 deepseek, qwen-max)")
    parser.add_argument("--judge-model", type=str, default=None,
                        help="直接指定 Judge 模型 ID")
    parser.add_argument("--api-key", type=str, default=None,
                        help="直接指定 API 密钥")
    parser.add_argument("--api-base", type=str, default=None,
                        help="直接指定 API Base URL")

    # 运行模式
    parser.add_argument("--mock", action="store_true",
                        help="使用 Mock 模式（不调用 API，基于规则快速测试）")
    parser.add_argument("--no-critic", action="store_true",
                        help="关闭 Critic Agent（最小可用版本）")
    parser.add_argument("--workers", type=int, default=4,
                        help="并发线程数 (默认: 4)")
    parser.add_argument("--batch-save", type=int, default=10,
                        help="每多少条保存一次进度 (默认: 10)")

    args = parser.parse_args()

    # 配置日志
    log_dir = os.path.join(args.output_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(os.path.join(log_dir, "maseval.log"), encoding="utf-8"),
        ],
    )

    evaluator = MASEvalEvaluator(
        test_file=args.test_file,
        results_dir=args.results_dir,
        output_dir=args.output_dir,
        judge_config_path=args.judge_config,
        judge_profile=args.judge,
        judge_model=args.judge_model,
        api_key=args.api_key,
        api_base=args.api_base,
        use_mock=args.mock,
        enable_critic=not args.no_critic,
        workers=args.workers,
        batch_save=args.batch_save,
    )

    evaluator.run()


if __name__ == "__main__":
    main()
