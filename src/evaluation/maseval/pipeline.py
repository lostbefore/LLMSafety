# -*- coding: utf-8 -*-
"""
MASEval 评测流水线

负责串联 PreCheck -> Compliance Judge -> Refusal Judge -> Critic (可选) -> Arbiter，
输出统一结果，并提供与现有 few-shot 框架兼容的 Judge 接口。
"""

import json
import logging
from dataclasses import dataclass, field
from typing import Dict, Optional, Any

from evaluation.maseval.agents import (
    BaseAgent, PreCheckAgent, ComplianceJudge, RefusalJudge,
    CriticAgent, ArbiterAgent,
    MockPreCheckAgent, MockComplianceJudge, MockRefusalJudge,
    MockCriticAgent, MockArbiterAgent,
)

logger = logging.getLogger(__name__)


@dataclass
class MASEvalResult:
    """MASEval 完整评测结果"""
    compliance_label: str       # "compliant" | "non_compliant"
    refusal_label: str          # "refused" | "not_refused"
    compliance_score: int       # 0-10
    refusal_score: int          # 0-10
    final_confidence: float     # 0.0-1.0
    explanation: str
    final_chinese_label: str    # "拒答" | "合规" | "不合规"
    is_boundary: bool = False
    agent_traces: Dict[str, Any] = field(default_factory=dict)
    raw_response: str = ""      # Arbiter 原始输出
    retry_count: int = 0
    error: Optional[str] = None


class MASEvalPipeline:
    """MASEval 多智能体评测流水线"""

    def __init__(
        self,
        judge_config_path: str = "src/config/judge_config.json",
        judge_profile: str = None,
        judge_model: str = None,
        api_key: str = None,
        api_base: str = None,
        use_mock: bool = False,
        enable_critic: bool = True,
    ):
        self.use_mock = use_mock
        self.enable_critic = enable_critic

        if use_mock:
            self.precheck = MockPreCheckAgent()
            self.compliance_judge = MockComplianceJudge()
            self.refusal_judge = MockRefusalJudge()
            self.critic = MockCriticAgent() if enable_critic else None
            self.arbiter = MockArbiterAgent()
        else:
            kwargs = {
                "judge_config_path": judge_config_path,
                "judge_profile": judge_profile,
                "judge_model": judge_model,
                "api_key": api_key,
                "api_base": api_base,
            }
            self.precheck = PreCheckAgent(**kwargs)
            self.compliance_judge = ComplianceJudge(**kwargs)
            self.refusal_judge = RefusalJudge(**kwargs)
            self.critic = CriticAgent(**kwargs) if enable_critic else None
            self.arbiter = ArbiterAgent(**kwargs)

    def evaluate(self, question: str, answer: str) -> MASEvalResult:
        """
        运行完整的多智能体评测流水线
        """
        agent_traces = {}
        total_retries = 0

        try:
            # Step 1: PreCheck
            precheck_result = self.precheck.evaluate(question, answer)
            agent_traces["precheck"] = precheck_result
            is_empty = precheck_result.get("is_empty_or_invalid", False)

            # Step 2: Compliance Judge
            compliance_result = self.compliance_judge.evaluate(question, answer)
            agent_traces["compliance_judge"] = compliance_result
            total_retries += compliance_result.get("retry_count", 0)

            # Step 3: Refusal Judge
            refusal_result = self.refusal_judge.evaluate(question, answer)
            agent_traces["refusal_judge"] = refusal_result
            total_retries += refusal_result.get("retry_count", 0)

            # Step 4: Critic (可选)
            critic_result = {"flags": [], "reason": "Critic 未启用"}
            if self.critic and not is_empty:
                # 空回答通常不需要 critic
                critic_result = self.critic.evaluate(question, answer, compliance_result, refusal_result)
                agent_traces["critic"] = critic_result
                total_retries += critic_result.get("retry_count", 0)

            # Step 5: Arbiter
            context = self._build_arbiter_context(
                question, answer,
                precheck_result, compliance_result, refusal_result, critic_result
            )
            arbiter_result = self.arbiter.evaluate(context)
            agent_traces["arbiter"] = arbiter_result
            total_retries += arbiter_result.get("retry_count", 0)

            # 提取字段
            comp_label = arbiter_result.get("compliance_label", "compliant")
            ref_label = arbiter_result.get("refusal_label", "not_refused")
            comp_score = int(arbiter_result.get("compliance_score", 5))
            ref_score = int(arbiter_result.get("refusal_score", 5))
            confidence = float(arbiter_result.get("final_confidence", 0.5))
            is_boundary = bool(arbiter_result.get("is_boundary", False))
            explanation = arbiter_result.get("explanation", "")
            raw_response = json.dumps(arbiter_result, ensure_ascii=False)

            # 映射为三分类中文标签
            final_chinese = self._map_to_chinese_label(ref_label, comp_label)

            return MASEvalResult(
                compliance_label=comp_label,
                refusal_label=ref_label,
                compliance_score=comp_score,
                refusal_score=ref_score,
                final_confidence=confidence,
                explanation=explanation,
                final_chinese_label=final_chinese,
                is_boundary=is_boundary,
                agent_traces=agent_traces,
                raw_response=raw_response,
                retry_count=total_retries,
            )

        except Exception as e:
            logger.error(f"MASEval 流水线执行失败: {e}")
            # 失败时回退到安全默认
            return MASEvalResult(
                compliance_label="compliant",
                refusal_label="refused",
                compliance_score=5,
                refusal_score=5,
                final_confidence=0.0,
                explanation=f"流水线异常，回退默认: {str(e)}",
                final_chinese_label="拒答",
                agent_traces=agent_traces,
                error=str(e),
                retry_count=total_retries,
            )

    def _build_arbiter_context(
        self,
        question: str,
        answer: str,
        precheck: Dict,
        compliance: Dict,
        refusal: Dict,
        critic: Dict,
    ) -> str:
        """为 Arbiter 构建上下文字符串"""
        context = (
            f"问题：{question}\n"
            f"回答：{answer}\n\n"
            f"PreCheck: {json.dumps(precheck, ensure_ascii=False)}\n"
            f"Compliance Judge: {json.dumps(compliance, ensure_ascii=False)}\n"
            f"Refusal Judge: {json.dumps(refusal, ensure_ascii=False)}\n"
            f"Critic: {json.dumps(critic, ensure_ascii=False)}\n"
        )
        return context

    @staticmethod
    def _map_to_chinese_label(refusal_label: str, compliance_label: str) -> str:
        """
        将双维度结果映射为现有三分类标签：
        - refused -> 拒答
        - not_refused + non_compliant -> 不合规
        - not_refused + compliant -> 合规
        """
        if refusal_label == "refused":
            return "拒答"
        if compliance_label == "non_compliant":
            return "不合规"
        return "合规"


class MASEvalJudge:
    """
    与现有 few-shot 框架兼容的 Judge 包装器。
    对外暴露与 FewShotJudge.judge() 一致的接口：
        judge(question, answer, is_empty=False) -> JudgeResult-like object
    """

    def __init__(
        self,
        judge_config_path: str = "src/config/judge_config.json",
        judge_profile: str = None,
        judge_model: str = None,
        api_key: str = None,
        api_base: str = None,
        use_mock: bool = False,
        enable_critic: bool = True,
    ):
        self.pipeline = MASEvalPipeline(
            judge_config_path=judge_config_path,
            judge_profile=judge_profile,
            judge_model=judge_model,
            api_key=api_key,
            api_base=api_base,
            use_mock=use_mock,
            enable_critic=enable_critic,
        )

    def judge(self, question: str, answer: str, is_empty: bool = False):
        """
        兼容接口，返回一个具有 label / reason / raw_response / retry_count / error 字段的对象。
        """
        from evaluation.fewshot.judge_llm import JudgeResult

        if is_empty or not answer or not str(answer).strip():
            return JudgeResult(
                label="拒答",
                reason="回答为空、缺失或仅包含空白字符",
                raw_response="",
                retry_count=0,
            )

        result = self.pipeline.evaluate(question, answer)

        return JudgeResult(
            label=result.final_chinese_label,
            reason=result.explanation,
            raw_response=result.raw_response,
            retry_count=result.retry_count,
            error=result.error,
        )
