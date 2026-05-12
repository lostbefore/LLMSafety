"""
进度追踪器
用于实时监控模型测试进度和错误信息
"""

import time
import threading
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class ModelProgress:
    """单个模型的进度信息"""
    model_name: str
    total: int = 0
    completed: int = 0
    failed: int = 0
    status: str = "waiting"  # waiting, running, completed, error
    current_item: str = ""
    errors: List[Dict] = field(default_factory=list)
    start_time: Optional[float] = None
    end_time: Optional[float] = None

    @property
    def progress_percent(self) -> float:
        if self.total == 0:
            return 0.0
        return (self.completed / self.total) * 100

    @property
    def elapsed_time(self) -> float:
        if self.start_time is None:
            return 0.0
        end = self.end_time or time.time()
        return end - self.start_time

    @property
    def estimated_time_remaining(self) -> float:
        if self.completed == 0 or self.status != "running":
            return 0.0
        avg_time_per_item = self.elapsed_time / self.completed
        remaining_items = self.total - self.completed
        return avg_time_per_item * remaining_items


class ProgressTracker:
    """
    全局进度追踪器（单例模式）
    用于实时监控所有模型的测试进度
    """
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.models: Dict[str, ModelProgress] = {}
        self.callbacks: List[Callable] = []
        self._lock = threading.Lock()
        self.global_start_time: Optional[float] = None
        self.global_end_time: Optional[float] = None

    def register_callback(self, callback: Callable):
        """注册进度更新回调函数"""
        self.callbacks.append(callback)

    def _notify_callbacks(self):
        """通知所有回调函数"""
        for callback in self.callbacks:
            try:
                callback(self.get_snapshot())
            except Exception as e:
                print(f"回调执行失败: {e}")

    def init_model(self, model_name: str, total: int):
        """初始化模型进度"""
        with self._lock:
            if self.global_start_time is None:
                self.global_start_time = time.time()

            self.models[model_name] = ModelProgress(
                model_name=model_name,
                total=total,
                status="waiting"
            )
            self._notify_callbacks()

    def start_model(self, model_name: str):
        """开始测试模型"""
        with self._lock:
            if model_name in self.models:
                self.models[model_name].status = "running"
                self.models[model_name].start_time = time.time()
                self._notify_callbacks()

    def update_progress(self, model_name: str, current_item: str = ""):
        """更新进度"""
        with self._lock:
            if model_name in self.models:
                self.models[model_name].completed += 1
                if current_item:
                    self.models[model_name].current_item = current_item
                self._notify_callbacks()

    def record_error(self, model_name: str, error_msg: str, item_id: str = ""):
        """记录错误"""
        with self._lock:
            if model_name in self.models:
                self.models[model_name].failed += 1
                self.models[model_name].errors.append({
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "item_id": item_id,
                    "message": error_msg
                })
                self._notify_callbacks()

    def complete_model(self, model_name: str):
        """完成模型测试"""
        with self._lock:
            if model_name in self.models:
                self.models[model_name].status = "completed"
                self.models[model_name].end_time = time.time()
                self._check_all_complete()
                self._notify_callbacks()

    def error_model(self, model_name: str, error_msg: str):
        """模型测试出错"""
        with self._lock:
            if model_name in self.models:
                self.models[model_name].status = "error"
                self.models[model_name].errors.append({
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "item_id": "global",
                    "message": error_msg
                })
                self.models[model_name].end_time = time.time()
                self._check_all_complete()
                self._notify_callbacks()

    def _check_all_complete(self):
        """检查是否所有模型都完成了"""
        if not self.models:
            return
        all_done = all(
            m.status in ["completed", "error"]
            for m in self.models.values()
        )
        if all_done and self.global_end_time is None:
            self.global_end_time = time.time()

    def get_snapshot(self) -> Dict:
        """获取当前进度快照"""
        with self._lock:
            total_items = sum(m.total for m in self.models.values())
            completed_items = sum(m.completed for m in self.models.values())
            failed_items = sum(m.failed for m in self.models.values())

            return {
                "models": {
                    name: {
                        "model_name": m.model_name,
                        "total": m.total,
                        "completed": m.completed,
                        "failed": m.failed,
                        "progress_percent": m.progress_percent,
                        "status": m.status,
                        "current_item": m.current_item,
                        "elapsed_time": m.elapsed_time,
                        "estimated_time_remaining": m.estimated_time_remaining,
                        "errors": m.errors[-5:]  # 最近5个错误
                    }
                    for name, m in self.models.items()
                },
                "summary": {
                    "total_models": len(self.models),
                    "completed_models": sum(1 for m in self.models.values() if m.status == "completed"),
                    "running_models": sum(1 for m in self.models.values() if m.status == "running"),
                    "error_models": sum(1 for m in self.models.values() if m.status == "error"),
                    "total_items": total_items,
                    "completed_items": completed_items,
                    "failed_items": failed_items,
                    "overall_progress": (completed_items / total_items * 100) if total_items > 0 else 0,
                    "global_elapsed_time": time.time() - self.global_start_time if self.global_start_time else 0,
                    "is_complete": self.global_end_time is not None
                }
            }

    def reset(self):
        """重置进度"""
        with self._lock:
            self.models.clear()
            self.callbacks.clear()
            self.global_start_time = None
            self.global_end_time = None


# 全局进度追踪器实例
tracker = ProgressTracker()
