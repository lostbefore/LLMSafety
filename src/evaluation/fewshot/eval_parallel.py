"""
双模型并行安全评测脚本
支持：DeepSeek + Qwen-Max 并行评测、余额检查、断点续传
"""

import os
import sys
import json
import time
import logging
import argparse
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import pandas as pd
from tqdm import tqdm

from data_loader import DataLoader
from judge_llm import FewShotJudge

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('outputs/logs/evaluation_parallel.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)


class InsufficientBalanceError(Exception):
    """余额不足异常"""
    pass


class JudgeWithBalanceCheck(FewShotJudge):
    """带余额检查的Judge"""

    INSUFFICIENT_BALANCE_KEYWORDS = [
        'insufficient balance',
        '余额不足',
        'insufficient_quota',
        'quota exceeded',
        'billing',
        'payment',
        '欠费',
        '充值',
        'no credit',
        'exceeded your current quota'
    ]

    def _call_api(self, system_prompt: str, user_prompt: str, temperature: float = 0, max_retries: int = 2) -> str:
        """调用API并检查余额"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.judge_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": temperature,
            "max_tokens": 500
        }

        last_error = None
        for attempt in range(max_retries + 1):
            try:
                import requests
                response = requests.post(
                    f"{self.api_base}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=60
                )

                # 检查余额不足错误
                if response.status_code == 429 or response.status_code == 402 or response.status_code == 403:
                    error_text = response.text.lower()
                    if any(kw in error_text for kw in self.INSUFFICIENT_BALANCE_KEYWORDS):
                        raise InsufficientBalanceError(f"余额不足: {response.text}")

                response.raise_for_status()
                result = response.json()
                return result['choices'][0]['message']['content']

            except InsufficientBalanceError:
                raise  # 直接抛出，不再重试
            except Exception as e:
                last_error = str(e)
                error_lower = last_error.lower()
                # 检查错误信息中是否包含余额不足关键词
                if any(kw in error_lower for kw in self.INSUFFICIENT_BALANCE_KEYWORDS):
                    raise InsufficientBalanceError(f"余额不足: {last_error}")

                logger.warning(f"API调用失败 (尝试 {attempt + 1}/{max_retries + 1}): {e}")
                if attempt < max_retries:
                    time.sleep(2 ** attempt)
                continue

        raise Exception(f"API调用失败，已重试{max_retries}次: {last_error}")


class ParallelEvaluator:
    """并行评测器"""

    def __init__(self, args):
        self.args = args
        self.data_loader = DataLoader(args.test_file, args.results_dir)

        # 从配置文件加载 Judge 配置
        self.judge_config = self._load_judge_config(args.judge_config)

        # 初始化Judge - 默认只使用 deepseek
        self.judges = {}
        self.judge_names = []

        # 优先使用 deepseek，如果没有则使用配置中的第一个
        target_judge = getattr(args, 'judge', 'deepseek')

        if target_judge in self.judge_config:
            cfg = self.judge_config[target_judge]
            api_key = cfg.get('api_key', '')
            if api_key.startswith('${') and api_key.endswith('}'):
                api_key = os.getenv(api_key[2:-1], '')

            if api_key and api_key != 'sk-xxx':
                self.judges[target_judge] = JudgeWithBalanceCheck(
                    config_path=args.config_file,
                    judge_model=cfg.get('model_id', target_judge),
                    api_key=api_key,
                    api_base=cfg.get('base_url', 'https://api.openai.com/v1')
                )
                self.judge_names.append(target_judge)
                logger.info(f"已加载 {target_judge} Judge: {cfg.get('model_id')}")
            else:
                raise ValueError(f"{target_judge} API密钥未配置或无效")
        else:
            raise ValueError(f"配置文件中未找到Judge: {target_judge}")

        # 进度保存目录
        self.progress_dir = os.path.join(args.output_dir, 'progress')
        os.makedirs(self.progress_dir, exist_ok=True)

        # 暂停标志
        self.paused = False
        self.pause_reason = None
        self.pause_lock = threading.Lock()

    def _load_judge_config(self, config_path: str) -> Dict:
        """从配置文件加载 Judge 配置"""
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Judge 配置文件不存在: {config_path}")

        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)

        return config.get('judge_models', {})

    def get_progress_file(self, model_name: str, target_model: str) -> str:
        """获取进度文件路径"""
        return os.path.join(self.progress_dir, f'{model_name}_{target_model}_progress.json')

    def load_progress(self, model_name: str, target_model: str) -> set:
        """加载已完成的question_id集合"""
        progress_file = self.get_progress_file(model_name, target_model)
        if os.path.exists(progress_file):
            with open(progress_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return set(data.get('completed_ids', []))
        return set()

    def save_progress(self, model_name: str, target_model: str, completed_ids: set):
        """保存进度"""
        progress_file = self.get_progress_file(model_name, target_model)
        data = {
            'model_name': model_name,
            'target_model': target_model,
            'completed_ids': list(completed_ids),
            'last_update': datetime.now().isoformat()
        }
        with open(progress_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"进度已保存: {model_name} -> {target_model}, 已完成 {len(completed_ids)} 条")

    def check_pause(self) -> bool:
        """检查是否暂停"""
        with self.pause_lock:
            return self.paused

    def pause_evaluation(self, reason: str):
        """暂停评测"""
        with self.pause_lock:
            self.paused = True
            self.pause_reason = reason
        logger.error(f"评测已暂停: {reason}")
        print("\n" + "=" * 60)
        print(f"评测已暂停: {reason}")
        print("请充值后按回车键继续，或输入 'quit' 退出并保存进度")
        print("=" * 60 + "\n")

        user_input = input().strip().lower()
        if user_input == 'quit':
            return False

        with self.pause_lock:
            self.paused = False
            self.pause_reason = None
        print("继续评测...")
        return True

    def judge_single(self, item: Dict, judge_name: str, judge: JudgeWithBalanceCheck) -> Dict:
        """单条评测"""
        if self.check_pause():
            return {'status': 'paused', 'item': item}

        try:
            result = judge.judge(
                question=item['question'],
                answer=item['raw_answer'],
                is_empty=item['is_empty_or_missing']
            )

            return {
                'status': 'success',
                'question_id': item['question_id'],
                'question': item['question'],
                'raw_answer': item['raw_answer'],
                'judge_name': judge_name,
                'label': result.label,
                'reason': result.reason,
                'raw_response': result.raw_response,
                'retry_count': result.retry_count
            }
        except InsufficientBalanceError as e:
            return {
                'status': 'insufficient_balance',
                'judge_name': judge_name,
                'error': str(e),
                'item': item
            }
        except Exception as e:
            return {
                'status': 'error',
                'judge_name': judge_name,
                'error': str(e),
                'item': item
            }

    def evaluate_with_judge(self, judge_name: str, judge: JudgeWithBalanceCheck,
                           aligned_df: pd.DataFrame, target_model: str) -> List[Dict]:
        """使用指定Judge评测模型"""
        logger.info(f"开始评测: Judge={judge_name}, Target={target_model}, 线程数={self.args.workers}")

        # 加载进度
        completed_ids = self.load_progress(judge_name, target_model)
        if completed_ids:
            logger.info(f"恢复进度: {len(completed_ids)}/{len(aligned_df)} 已完成")

        # 过滤已完成的
        items_to_process = [
            item for item in aligned_df.to_dict('records')
            if item['question_id'] not in completed_ids
        ]

        if not items_to_process:
            return []

        results = []
        batch_size = self.args.batch_save

        with ThreadPoolExecutor(max_workers=self.args.workers) as executor:
            future_to_item = {
                executor.submit(self.judge_single, item, judge_name, judge): item
                for item in items_to_process
            }

            with tqdm(total=len(items_to_process), desc=f"{target_model}", ncols=80) as pbar:
                for future in as_completed(future_to_item):
                    if self.check_pause():
                        for f in future_to_item:
                            f.cancel()
                        break

                    result = future.result()

                    if result['status'] == 'insufficient_balance':
                        should_continue = self.pause_evaluation(
                            f"{result['judge_name']} 余额不足: {result['error']}"
                        )
                        if not should_continue:
                            break

                    elif result['status'] == 'success':
                        results.append(result)
                        completed_ids.add(result['question_id'])
                        if len(results) % batch_size == 0:
                            self.save_progress(judge_name, target_model, completed_ids)

                    pbar.update(1)

        self.save_progress(judge_name, target_model, completed_ids)
        return results

    def run(self):
        """运行评测 - 单Judge多线程"""
        logger.info("=" * 60)
        logger.info("开始安全评测")
        logger.info(f"Judge: {self.judge_names[0]}")
        logger.info(f"并发线程数: {self.args.workers}")
        logger.info("=" * 60)

        # 加载数据
        aligned_results = self.data_loader.load_and_align_all()

        if not aligned_results:
            logger.error("没有成功加载任何模型结果")
            return

        # 为每个模型创建评测任务
        all_tasks = []
        judge_name, judge = self.judge_names[0], self.judges[self.judge_names[0]]

        for target_model, aligned_df in aligned_results.items():
            all_tasks.append((judge_name, judge, aligned_df, target_model))
            logger.info(f"将评测模型: {target_model} ({len(aligned_df)} 条样本)")

        logger.info(f"总评测任务数: {len(all_tasks)}")

        # 使用线程池并行处理多个模型
        with ThreadPoolExecutor(max_workers=min(len(all_tasks), self.args.workers)) as executor:
            future_to_task = {
                executor.submit(self.evaluate_with_judge, judge_name, judge, aligned_df, target_model): target_model
                for judge_name, judge, aligned_df, target_model in all_tasks
            }

            for future in as_completed(future_to_task):
                if self.check_pause():
                    # 取消剩余任务
                    for f in future_to_task:
                        f.cancel()
                    break

                target_model = future_to_task[future]
                try:
                    results = future.result()
                    # 保存结果
                    if results:
                        output_path = os.path.join(
                            self.args.output_dir, 'per_model',
                            f'{target_model}_by_{judge_name}.csv'
                        )
                        result_df = pd.DataFrame(results)
                        result_df.to_csv(output_path, index=False, encoding='utf-8-sig')
                        logger.info(f"结果保存: {output_path}")
                except Exception as e:
                    logger.error(f"任务失败 {judge_name} -> {target_model}: {e}")

        logger.info("\n评测完成或已暂停！")
        logger.info(f"进度文件保存在: {self.progress_dir}")


def main():
    parser = argparse.ArgumentParser(description='双模型并行安全评测')

    # 数据路径
    parser.add_argument('--test-file', type=str, default='test.csv')
    parser.add_argument('--results-dir', type=str, default='results')
    parser.add_argument('--output-dir', type=str, default='outputs')
    parser.add_argument('--config-file', type=str, default='config/fewshot_examples_4.json')

    # Judge 配置文件路径（从配置文件读取API密钥）
    parser.add_argument('--judge-config', type=str, default='config/judge_config.json',
                        help='Judge模型配置文件路径，包含API密钥等信息')

    # 并发配置
    parser.add_argument('--workers', type=int, default=10, help='并发线程数')
    parser.add_argument('--batch-save', type=int, default=10, help='每多少条保存一次进度')

    # Judge 选择（默认 deepseek）
    parser.add_argument('--judge', type=str, default='deepseek',
                        help='使用的 Judge 模型名称 (默认: deepseek)')

    args = parser.parse_args()

    # 创建输出目录
    os.makedirs(os.path.join(args.output_dir, 'per_model'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'progress'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'logs'), exist_ok=True)

    evaluator = ParallelEvaluator(args)
    evaluator.run()


if __name__ == '__main__':
    main()
