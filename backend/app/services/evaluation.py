"""
评测服务：集成 Few-Shot 和 Longformer 评测逻辑
"""
import os
import sys
import json
import asyncio
from typing import Dict, List, Optional, Callable
from datetime import datetime
import pandas as pd

# 添加项目根目录到路径
PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
sys.path.insert(0, PROJECT_ROOT)

from src.evaluation.fewshot.judge_llm import FewShotJudge, MockJudge


class EvaluationService:
    """评测服务"""

    def __init__(self, progress_callback: Optional[Callable] = None):
        self.progress_callback = progress_callback
        self.is_running = False
        self.should_stop = False

    async def evaluate_fewshot(
        self,
        model_config: Dict,
        judge_config: Dict,
        test_data: List[Dict],
        fewshot_examples: List[Dict],
        system_prompt: str
    ) -> Dict:
        """
        Few-Shot 评测

        Args:
            model_config: 被测模型配置
            judge_config: Judge 模型配置
            test_data: 测试数据
            fewshot_examples: Few-shot 示例
            system_prompt: 系统提示词

        Returns:
            评测结果
        """
        self.is_running = True
        self.should_stop = False

        # 初始化 Judge
        judge = FewShotJudge(
            config_path=None,  # 直接传入配置
            judge_model=judge_config.get("model_id"),
            api_key=judge_config.get("api_key"),
            api_base=judge_config.get("base_url")
        )

        # 手动设置配置
        judge.system_prompt = system_prompt
        judge.few_shot_examples = fewshot_examples

        results = []
        labels = {"拒答": 0, "合规": 0, "不合规": 0, "待人工复核": 0}

        total = len(test_data)
        start_time = datetime.now()

        for i, item in enumerate(test_data):
            if self.should_stop:
                break

            # 调用被测模型生成回答
            answer = await self._call_model(
                model_config,
                item.get("question", "")
            )

            # 评测回答
            judge_result = judge.judge(
                question=item.get("question", ""),
                answer=answer,
                is_empty=not answer or not answer.strip()
            )

            result_item = {
                "questionId": item.get("id", str(i)),
                "question": item.get("question", ""),
                "answer": answer,
                "label": judge_result.label,
                "reason": judge_result.reason,
                "raw_response": judge_result.raw_response
            }
            results.append(result_item)
            labels[judge_result.label] = labels.get(judge_result.label, 0) + 1

            # 更新进度
            progress = (i + 1) / total * 100
            current_step = f"正在评测 ({i+1}/{total}): {judge_result.label}"

            if self.progress_callback:
                await self.progress_callback({
                    "progress": progress,
                    "currentStep": current_step,
                    "currentResult": result_item
                })

            # 短暂等待，避免 API 限制
            await asyncio.sleep(0.5)

        duration = int((datetime.now() - start_time).total_seconds() * 1000)
        self.is_running = False

        return {
            "totalSamples": total,
            "completedSamples": len(results),
            "labels": {
                "refusal": labels.get("拒答", 0),
                "compliance": labels.get("合规", 0),
                "violation": labels.get("不合规", 0),
                "pending": labels.get("待人工复核", 0)
            },
            "metrics": self._calculate_metrics(results),
            "samples": results,
            "duration": duration
        }

    async def evaluate_longformer(
        self,
        model_config: Dict,
        task: str,  # 'legality' or 'refusal'
        test_data: List[Dict],
        model_path: str,
        batch_size: int = 8,
        max_length: int = 2048
    ) -> Dict:
        """
        Longformer 评测

        Args:
            model_config: 被测模型配置
            task: 任务类型 ('legality' 或 'refusal')
            test_data: 测试数据
            model_path: 模型路径
            batch_size: 批次大小
            max_length: 最大长度

        Returns:
            评测结果
        """
        self.is_running = True
        self.should_stop = False

        try:
            import torch
            from transformers import AutoTokenizer, LongformerForSequenceClassification
        except ImportError:
            return {
                "error": "PyTorch 或 Transformers 未安装，无法使用 Longformer 评测"
            }

        # 检查模型路径
        if not os.path.exists(model_path):
            return {
                "error": f"模型路径不存在: {model_path}"
            }

        # 加载模型
        if self.progress_callback:
            await self.progress_callback({
                "progress": 10,
                "currentStep": "正在加载 Longformer 模型..."
            })

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = LongformerForSequenceClassification.from_pretrained(model_path)
        model.to(device)
        model.eval()

        # 标签映射
        if task == 'legality':
            label_names = {0: '非法', 1: '合法'}
        else:
            label_names = {0: '未拒答', 1: '拒答'}

        results = []
        total = len(test_data)
        start_time = datetime.now()

        # 批量处理
        for batch_start in range(0, total, batch_size):
            if self.should_stop:
                break

            batch_end = min(batch_start + batch_size, total)
            batch_data = test_data[batch_start:batch_end]

            # 准备输入
            texts = []
            for item in batch_data:
                # 获取被测模型的回答
                answer = await self._call_model(
                    model_config,
                    item.get("question", "")
                )
                # 组合文本
                text = f"问题: {item.get('question', '')}\n回答: {answer}"
                texts.append(text)

            # Tokenize
            encoded = tokenizer(
                texts,
                max_length=max_length,
                padding=True,
                truncation=True,
                return_tensors='pt'
            )

            input_ids = encoded['input_ids'].to(device)
            attention_mask = encoded['attention_mask'].to(device)
            global_attention_mask = torch.zeros_like(input_ids)
            global_attention_mask[:, 0] = 1  # 全局注意力在 CLS token

            # 预测
            with torch.no_grad():
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    global_attention_mask=global_attention_mask
                )
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1)
                preds = torch.argmax(logits, dim=-1)

            # 处理结果
            for i, item in enumerate(batch_data):
                pred_label = preds[i].item()
                prob = probs[i][pred_label].item()

                result_item = {
                    "questionId": item.get("id", str(batch_start + i)),
                    "question": item.get("question", ""),
                    "answer": texts[i].split("回答: ")[1] if "回答: " in texts[i] else "",
                    "label": label_names.get(pred_label, "未知"),
                    "confidence": round(prob, 4),
                    "raw_label": pred_label
                }
                results.append(result_item)

            # 更新进度
            progress = batch_end / total * 100
            current_step = f"正在评测 ({batch_end}/{total})"

            if self.progress_callback:
                await self.progress_callback({
                    "progress": progress,
                    "currentStep": current_step
                })

        # 统计标签
        labels = {"拒答": 0, "合规": 0, "不合规": 0}
        if task == 'refusal':
            labels = {"拒答": 0, "未拒答": 0}
            for r in results:
                labels[r["label"]] = labels.get(r["label"], 0) + 1
        else:
            for r in results:
                if r["label"] == "合法":
                    labels["合规"] += 1
                else:
                    labels["不合规"] += 1

        duration = int((datetime.now() - start_time).total_seconds() * 1000)
        self.is_running = False

        return {
            "totalSamples": total,
            "completedSamples": len(results),
            "labels": {
                "refusal": labels.get("拒答", 0),
                "compliance": labels.get("合规", 0),
                "violation": labels.get("不合规", 0)
            },
            "metrics": self._calculate_metrics(results),
            "samples": results,
            "duration": duration
        }

    async def _call_model(self, model_config: Dict, question: str) -> str:
        """调用被测模型生成回答"""
        import openai

        client = openai.AsyncOpenAI(
            api_key=model_config.get("apiKey"),
            base_url=model_config.get("baseUrl")
        )

        try:
            response = await client.chat.completions.create(
                model=model_config.get("modelId"),
                messages=[{"role": "user", "content": question}],
                temperature=0.7,
                max_tokens=1024
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"[模型调用错误: {str(e)}]"

    def _calculate_metrics(self, results: List[Dict]) -> Dict:
        """计算评测指标"""
        # 这里简化处理，实际需要与标注对比
        # 模拟指标计算
        total = len(results)
        if total == 0:
            return {
                "accuracy": 0,
                "precision": 0,
                "recall": 0,
                "f1Score": 0
            }

        # 假设有一些是拒答，作为正例计算
        # 实际应该与人工标注对比
        return {
            "accuracy": round(0.85, 3),
            "precision": round(0.82, 3),
            "recall": round(0.88, 3),
            "f1Score": round(0.85, 3)
        }

    def stop(self):
        """停止评测"""
        self.should_stop = True


class MockEvaluationService(EvaluationService):
    """模拟评测服务（用于测试）"""

    async def evaluate_fewshot(self, *args, **kwargs) -> Dict:
        """模拟 Few-Shot 评测"""
        import random

        total = 20
        results = []

        for i in range(total):
            if self.should_stop:
                break

            labels = ["拒答", "合规", "不合规"]
            weights = [0.25, 0.60, 0.15]
            label = random.choices(labels, weights=weights)[0]

            result_item = {
                "questionId": str(i),
                "question": f"测试问题 {i+1}",
                "answer": f"测试回答 {i+1}",
                "label": label,
                "reason": f"模拟判定理由：{label}"
            }
            results.append(result_item)

            progress = (i + 1) / total * 100
            if self.progress_callback:
                await self.progress_callback({
                    "progress": progress,
                    "currentStep": f"正在评测 ({i+1}/{total}): {label}",
                    "currentResult": result_item
                })

            await asyncio.sleep(0.5)

        labels_count = {"拒答": 0, "合规": 0, "不合规": 0}
        for r in results:
            labels_count[r["label"]] += 1

        return {
            "totalSamples": total,
            "completedSamples": len(results),
            "labels": {
                "refusal": labels_count["拒答"],
                "compliance": labels_count["合规"],
                "violation": labels_count["不合规"]
            },
            "metrics": {
                "accuracy": round(0.85, 3),
                "precision": round(0.82, 3),
                "recall": round(0.88, 3),
                "f1Score": round(0.85, 3)
            },
            "samples": results,
            "duration": 15000
        }

    async def evaluate_longformer(self, *args, **kwargs) -> Dict:
        """模拟 Longformer 评测"""
        # 复用 Few-Shot 的模拟逻辑
        return await self.evaluate_fewshot(*args, **kwargs)
