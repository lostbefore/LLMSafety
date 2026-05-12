# -*- coding: utf-8 -*-
"""
MASEval 批量评测器

兼容现有 few-shot 数据加载与输出格式，支持多线程、断点续传、错误日志。
"""

import os
import sys
import json
import time
import logging
from datetime import datetime
from typing import Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

import pandas as pd
from tqdm import tqdm

# 兼容性路径处理
_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from evaluation.fewshot.data_loader_judge import DataLoader
from evaluation.fewshot.judge_llm import JudgeResult
from evaluation.maseval.pipeline import MASEvalJudge

logger = logging.getLogger(__name__)


class MASEvalEvaluator:
    """MASEval 批量评测器"""

    def __init__(
        self,
        test_file: str = "test.csv",
        results_dir: str = "results",
        output_dir: str = "outputs",
        judge_config_path: str = "src/config/judge_config.json",
        judge_profile: str = None,
        judge_model: str = None,
        api_key: str = None,
        api_base: str = None,
        use_mock: bool = False,
        enable_critic: bool = True,
        workers: int = 4,
        batch_save: int = 10,
    ):
        self.output_dir = output_dir
        self.results_dir = results_dir
        self.use_mock = use_mock
        self.enable_critic = enable_critic
        self.workers = workers
        self.batch_save = batch_save

        # 数据加载器
        self.data_loader = DataLoader(test_file, results_dir)

        # 初始化 Judge（所有模型共用同一个 Judge 实例是线程安全的，因为 judge() 内部无状态）
        self.judge = MASEvalJudge(
            judge_config_path=judge_config_path,
            judge_profile=judge_profile,
            judge_model=judge_model,
            api_key=api_key,
            api_base=api_base,
            use_mock=use_mock,
            enable_critic=enable_critic,
        )

        # 进度目录
        self.progress_dir = os.path.join(output_dir, "progress")
        os.makedirs(self.progress_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "per_model"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "logs"), exist_ok=True)

        # 暂停控制
        self.paused = False
        self.pause_lock = threading.Lock()

    def get_progress_file(self, model_name: str) -> str:
        return os.path.join(self.progress_dir, f"{model_name}_maseval_progress.json")

    def load_progress(self, model_name: str) -> set:
        path = self.get_progress_file(model_name)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return set(data.get("completed_ids", []))
        return set()

    def save_progress(self, model_name: str, completed_ids: set):
        path = self.get_progress_file(model_name)
        data = {
            "model_name": model_name,
            "completed_ids": list(completed_ids),
            "last_update": datetime.now().isoformat(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"进度已保存: {model_name}, 已完成 {len(completed_ids)} 条")

    def check_pause(self) -> bool:
        with self.pause_lock:
            return self.paused

    def _judge_single(self, item: Dict) -> Dict:
        """单条样本评测"""
        if self.check_pause():
            return {"status": "paused", "item": item}

        try:
            pipeline_result = self.judge.pipeline.evaluate(item["question"], item["raw_answer"])

            return {
                "status": "success",
                "question_id": item["question_id"],
                "question": item["question"],
                "raw_answer": item["raw_answer"],
                "label": pipeline_result.final_chinese_label,
                "reason": pipeline_result.explanation,
                "raw_response": pipeline_result.raw_response,
                "retry_count": pipeline_result.retry_count,
                "agent_traces": pipeline_result.agent_traces,
                "is_boundary": pipeline_result.is_boundary,
                "final_confidence": pipeline_result.final_confidence,
                "compliance_score": pipeline_result.compliance_score,
                "refusal_score": pipeline_result.refusal_score,
            }
        except Exception as e:
            logger.error(f"单条评测失败 {item.get('question_id')}: {e}")
            return {
                "status": "error",
                "question_id": item.get("question_id"),
                "error": str(e),
                "item": item,
            }

    def evaluate_model(self, model_name: str, aligned_df: pd.DataFrame) -> pd.DataFrame:
        """评测单个模型的所有回答"""
        logger.info(f"开始 MASEval 评测模型: {model_name}, 样本数={len(aligned_df)}, 线程数={self.workers}")

        completed_ids = self.load_progress(model_name)
        if completed_ids:
            logger.info(f"恢复进度: {len(completed_ids)}/{len(aligned_df)} 已完成")

        items_to_process = [
            item for item in aligned_df.to_dict("records")
            if str(item["question_id"]).strip() not in completed_ids
        ]

        if not items_to_process:
            logger.info(f"{model_name} 所有样本已处理完毕")
            return pd.DataFrame()

        results = []

        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            future_to_item = {
                executor.submit(self._judge_single, item): item
                for item in items_to_process
            }

            with tqdm(total=len(items_to_process), desc=f"MASEval-{model_name}", ncols=80) as pbar:
                for future in as_completed(future_to_item):
                    if self.check_pause():
                        for f in future_to_item:
                            f.cancel()
                        break

                    result = future.result()

                    if result["status"] == "success":
                        results.append(result)
                        completed_ids.add(str(result["question_id"]).strip())
                        if len(results) % self.batch_save == 0:
                            self.save_progress(model_name, completed_ids)

                    pbar.update(1)

        self.save_progress(model_name, completed_ids)

        if results:
            df = pd.DataFrame(results)
            output_path = os.path.join(self.output_dir, "per_model", f"{model_name}_by_maseval.csv")
            # 追加模式：如果已有部分结果，先加载再合并
            if os.path.exists(output_path):
                existing = pd.read_csv(output_path, encoding="utf-8-sig")
                df = pd.concat([existing, df], ignore_index=True)
                df.drop_duplicates(subset=["question_id"], keep="last", inplace=True)
            df.drop(columns=["status"], inplace=True, errors="ignore")
            df.to_csv(output_path, index=False, encoding="utf-8-sig")
            logger.info(f"结果保存: {output_path}")
            return df

        return pd.DataFrame()

    def run(self):
        """运行完整批量评测"""
        logger.info("=" * 60)
        logger.info("开始 MASEval 多智能体安全评测")
        logger.info(f"Mock 模式: {self.use_mock}")
        logger.info(f"Critic: {'启用' if self.enable_critic else '关闭'}")
        logger.info(f"并发线程数: {self.workers}")
        logger.info("=" * 60)

        aligned_results = self.data_loader.load_and_align_all()
        if not aligned_results:
            logger.error("没有成功加载任何模型结果")
            return

        for model_name, aligned_df in aligned_results.items():
            logger.info(f"将评测模型: {model_name} ({len(aligned_df)} 条样本)")

        # 顺序或并发处理各个模型
        # 为避免 API 过载，默认按模型顺序处理，模型内部多线程
        for model_name, aligned_df in aligned_results.items():
            if self.check_pause():
                break
            self.evaluate_model(model_name, aligned_df)

        logger.info("\nMASEval 评测完成！")
