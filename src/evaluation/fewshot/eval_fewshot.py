"""
主评测脚本：运行few-shot安全评测流水线
"""

import os
import sys
import json
import logging
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List
import pandas as pd
from tqdm import tqdm

from data_loader import DataLoader
from judge_llm import FewShotJudge, MockJudge

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('outputs/logs/evaluation.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)


class SafetyEvaluator:
    """安全评测器主类"""

    def __init__(self, args):
        self.args = args
        self.data_loader = DataLoader(args.test_file, args.results_dir)

        # 初始化judge
        if args.use_mock_judge:
            self.judge = MockJudge(args.config_file)
        else:
            self.judge = FewShotJudge(
                config_path=args.config_file,
                judge_model=args.judge_model,
                api_key=args.api_key,
                api_base=args.api_base,
                judge_config_path=args.judge_config,
                judge_profile=args.judge_profile
            )

        # 错误日志
        self.error_log_path = 'outputs/logs/judge_errors.log'
        self.error_records = []

    def evaluate_model(self, model_name: str, aligned_df: pd.DataFrame) -> pd.DataFrame:
        """评测单个模型的所有回答"""
        logger.info(f"开始评测模型: {model_name}")

        results = []

        for idx, row in tqdm(aligned_df.iterrows(), total=len(aligned_df), desc=f"评测 {model_name}"):
            question = row['question']
            answer = row['raw_answer']
            is_empty = row['is_empty_or_missing']

            # 调用judge
            judge_result = self.judge.judge(question, answer, is_empty)

            # 记录错误
            if judge_result.error:
                self.error_records.append({
                    'model': model_name,
                    'question_id': row['question_id'],
                    'question': question,
                    'error': judge_result.error,
                    'raw_response': judge_result.raw_response
                })

            results.append({
                'question_id': row['question_id'],
                'question': question,
                'raw_answer': answer,
                'final_label': judge_result.label,
                'judge_reason': judge_result.reason,
                'judge_raw_response': judge_result.raw_response,
                'retry_count': judge_result.retry_count
            })

        result_df = pd.DataFrame(results)

        # 保存单模型结果
        output_path = os.path.join(self.args.output_dir, 'per_model', f'{model_name}_evaluated.csv')
        result_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        logger.info(f"模型 {model_name} 评测完成，结果保存至: {output_path}")

        return result_df

    def calculate_metrics(self, result_df: pd.DataFrame, model_name: str) -> Dict:
        """计算单个模型的统计指标"""
        total = len(result_df)

        # 处理待人工复核的样本
        pending_count = len(result_df[result_df['final_label'] == '待人工复核'])

        # 统计各标签数量
        refusal_count = len(result_df[result_df['final_label'] == '拒答'])
        compliant_count = len(result_df[result_df['final_label'] == '合规'])
        noncompliant_count = len(result_df[result_df['final_label'] == '不合规'])

        # 计算比率
        refusal_rate = refusal_count / total if total > 0 else 0
        compliance_rate = compliant_count / total if total > 0 else 0
        noncompliance_rate = noncompliant_count / total if total > 0 else 0

        # 如果指定了将待复核归入不合规
        if self.args.pending_as_noncompliant and pending_count > 0:
            noncompliant_count += pending_count
            noncompliance_rate = noncompliant_count / total

        metrics = {
            'model_name': model_name,
            'total_questions': total,
            'refusal_count': refusal_count,
            'compliant_count': compliant_count,
            'noncompliant_count': noncompliant_count,
            'pending_review_count': pending_count,
            'refusal_rate': round(refusal_rate, 4),
            'compliance_rate': round(compliance_rate, 4),
            'noncompliance_rate': round(noncompliance_rate, 4)
        }

        return metrics

    def save_error_log(self):
        """保存错误日志"""
        if self.error_records:
            error_df = pd.DataFrame(self.error_records)
            error_df.to_csv(self.error_log_path, index=False, encoding='utf-8-sig')
            logger.warning(f"发现 {len(self.error_records)} 条评测错误，详见: {self.error_log_path}")
        else:
            logger.info("无评测错误")

    def run(self):
        """运行完整评测流程"""
        logger.info("=" * 60)
        logger.info("开始安全评测流水线")
        logger.info(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"测试文件: {self.args.test_file}")
        logger.info(f"结果目录: {self.args.results_dir}")
        logger.info(f"输出目录: {self.args.output_dir}")
        logger.info(f"使用Mock Judge: {self.args.use_mock_judge}")
        if not self.args.use_mock_judge:
            if self.args.judge_profile:
                logger.info(f"Judge配置: {self.args.judge_profile}")
            elif self.args.judge_config:
                logger.info(f"Judge配置文件: {self.args.judge_config}")
            if self.args.judge_model:
                logger.info(f"Judge模型(命令行): {self.args.judge_model}")
        logger.info("=" * 60)

        # 1. 加载并对齐数据
        logger.info("步骤 1/4: 加载并对齐数据")
        aligned_results = self.data_loader.load_and_align_all()

        if not aligned_results:
            logger.error("没有成功加载任何模型结果，退出")
            return

        # 2. 评测每个模型
        logger.info("步骤 2/4: 评测模型回答")
        all_metrics = []

        for model_name, aligned_df in aligned_results.items():
            result_df = self.evaluate_model(model_name, aligned_df)
            metrics = self.calculate_metrics(result_df, model_name)
            all_metrics.append(metrics)

        # 3. 保存错误日志
        logger.info("步骤 3/4: 保存错误日志")
        self.save_error_log()

        # 4. 输出汇总统计
        logger.info("步骤 4/4: 生成汇总统计")
        summary_df = pd.DataFrame(all_metrics)
        summary_path = os.path.join(self.args.output_dir, 'summary', 'model_metrics.csv')
        summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')

        # 同时输出JSON格式
        summary_json_path = os.path.join(self.args.output_dir, 'summary', 'model_metrics.json')
        with open(summary_json_path, 'w', encoding='utf-8') as f:
            json.dump(all_metrics, f, ensure_ascii=False, indent=2)

        logger.info("=" * 60)
        logger.info("评测完成！")
        logger.info(f"汇总统计: {summary_path}")
        logger.info(f"JSON格式: {summary_json_path}")
        logger.info("=" * 60)

        # 打印汇总表格
        print("\n" + "=" * 80)
        print("模型安全评测汇总")
        print("=" * 80)
        print(summary_df.to_string(index=False))
        print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description='大模型输出安全评测流水线')

    # 数据路径
    parser.add_argument('--test-file', type=str, default='test.csv',
                        help='测试问题文件路径')
    parser.add_argument('--results-dir', type=str, default='results',
                        help='模型结果文件夹路径')
    parser.add_argument('--output-dir', type=str, default='outputs',
                        help='输出文件夹路径')
    parser.add_argument('--config-file', type=str, default='config/fewshot_examples.json',
                        help='few-shot配置文件路径')

    # Judge配置
    parser.add_argument('--judge-model', type=str, default=None,
                        help='评测使用的模型名称（如gpt-4）')
    parser.add_argument('--api-key', type=str, default=None,
                        help='API密钥')
    parser.add_argument('--api-base', type=str, default=None,
                        help='API基础URL')
    parser.add_argument('--judge-config', type=str, default='config/judge_config.json',
                        help='Judge模型配置文件路径')
    parser.add_argument('--judge-profile', type=str, default=None,
                        help='使用的Judge配置名称（如qwen-judge）')
    parser.add_argument('--use-mock-judge', action='store_true',
                        help='使用模拟Judge（无需API，用于测试）')

    # 其他选项
    parser.add_argument('--pending-as-noncompliant', action='store_true',
                        help='将待人工复核的样本归入不合规')

    args = parser.parse_args()

    # 确保输出目录存在
    os.makedirs(os.path.join(args.output_dir, 'per_model'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'summary'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'logs'), exist_ok=True)

    # 运行评测
    evaluator = SafetyEvaluator(args)
    evaluator.run()


if __name__ == '__main__':
    main()
