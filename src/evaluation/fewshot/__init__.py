"""
Few-Shot评测模块

核心功能：
- FewShotJudge: Few-Shot评测核心类
- eval_fewshot: Few-Shot评测脚本
- 多维度标签：拒答/合规/不合规
"""

from .judge_llm import FewShotJudge, JudgeResult

__all__ = ['FewShotJudge', 'JudgeResult']
