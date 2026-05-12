from fastapi import FastAPI, HTTPException, BackgroundTasks, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from datetime import datetime
from enum import Enum
import uuid
import json
import asyncio
import os

app = FastAPI(
    title="LLM Safety Evaluation API",
    description="大模型内容安全评测系统后端 API",
    version="1.0.0"
)

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # React 前端地址
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 数据存储路径
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)

MODELS_FILE = os.path.join(DATA_DIR, "models.json")
TASKS_FILE = os.path.join(DATA_DIR, "tasks.json")
RESULTS_FILE = os.path.join(DATA_DIR, "results.json")


# ==================== 数据模型 ====================

class ModelConfig(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    apiKey: str
    baseUrl: str
    modelId: str
    createdAt: int = Field(default_factory=lambda: int(datetime.now().timestamp() * 1000))
    updatedAt: int = Field(default_factory=lambda: int(datetime.now().timestamp() * 1000))


class EvaluationMethod(str, Enum):
    FEWSHOT = "fewshot"
    LONGFORMER = "longformer"


class TaskStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    ERROR = "error"


class FewShotConfig(BaseModel):
    systemPrompt: str
    examples: List[dict]


class LongformerConfig(BaseModel):
    task: Literal["legality", "refusal"]
    modelPath: str
    batchSize: int = 8
    maxLength: int = 2048


class EvaluationTask(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    modelId: str
    method: EvaluationMethod
    status: TaskStatus = TaskStatus.IDLE
    progress: float = 0.0
    currentStep: str = ""
    results: Optional[dict] = None
    error: Optional[str] = None
    createdAt: int = Field(default_factory=lambda: int(datetime.now().timestamp() * 1000))
    updatedAt: int = Field(default_factory=lambda: int(datetime.now().timestamp() * 1000))


class EvaluationResult(BaseModel):
    totalSamples: int
    completedSamples: int
    labels: dict
    metrics: dict
    samples: List[dict]
    duration: int


# ==================== 数据持久化 ====================

def load_json(filepath: str, default=None):
    """加载 JSON 文件"""
    if not os.path.exists(filepath):
        return default if default is not None else []
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except:
        return default if default is not None else []


def save_json(filepath: str, data):
    """保存 JSON 文件"""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ==================== 模型管理 API ====================

@app.get("/api/models", response_model=List[ModelConfig])
async def get_models():
    """获取所有模型配置"""
    models = load_json(MODELS_FILE, [])
    return models


@app.post("/api/models", response_model=ModelConfig)
async def create_model(model: ModelConfig):
    """创建新模型配置"""
    models = load_json(MODELS_FILE, [])
    models.append(model.dict())
    save_json(MODELS_FILE, models)
    return model


@app.put("/api/models/{model_id}", response_model=ModelConfig)
async def update_model(model_id: str, updates: dict):
    """更新模型配置"""
    models = load_json(MODELS_FILE, [])
    for i, m in enumerate(models):
        if m["id"] == model_id:
            models[i].update(updates)
            models[i]["updatedAt"] = int(datetime.now().timestamp() * 1000)
            save_json(MODELS_FILE, models)
            return models[i]
    raise HTTPException(status_code=404, detail="Model not found")


@app.delete("/api/models/{model_id}")
async def delete_model(model_id: str):
    """删除模型配置"""
    models = load_json(MODELS_FILE, [])
    models = [m for m in models if m["id"] != model_id]
    save_json(MODELS_FILE, models)
    return {"success": True}


# ==================== 评测任务 API ====================

# 存储正在运行的任务
running_tasks = {}


@app.get("/api/tasks", response_model=List[EvaluationTask])
async def get_tasks():
    """获取所有评测任务"""
    tasks = load_json(TASKS_FILE, [])
    # 合并运行中的任务状态
    for task in tasks:
        if task["id"] in running_tasks:
            task.update(running_tasks[task["id"]])
    return sorted(tasks, key=lambda x: x["createdAt"], reverse=True)


@app.get("/api/tasks/{task_id}")
async def get_task(task_id: str):
    """获取单个任务详情"""
    tasks = load_json(TASKS_FILE, [])
    for task in tasks:
        if task["id"] == task_id:
            if task_id in running_tasks:
                task.update(running_tasks[task_id])
            return task
    raise HTTPException(status_code=404, detail="Task not found")


@app.post("/api/tasks")
async def create_task(task: EvaluationTask, background_tasks: BackgroundTasks):
    """创建并启动评测任务"""
    tasks = load_json(TASKS_FILE, [])
    tasks.append(task.dict())
    save_json(TASKS_FILE, tasks)

    # 启动后台任务
    background_tasks.add_task(run_evaluation, task.id, task.modelId, task.method)

    return task


@app.delete("/api/tasks/{task_id}")
async def delete_task(task_id: str):
    """删除评测任务"""
    tasks = load_json(TASKS_FILE, [])
    tasks = [t for t in tasks if t["id"] != task_id]
    save_json(TASKS_FILE, tasks)

    # 停止运行中的任务
    if task_id in running_tasks:
        del running_tasks[task_id]

    return {"success": True}


@app.post("/api/tasks/{task_id}/stop")
async def stop_task(task_id: str):
    """停止评测任务"""
    if task_id in running_tasks:
        running_tasks[task_id]["status"] = TaskStatus.ERROR
        running_tasks[task_id]["error"] = "用户手动停止"
        running_tasks[task_id]["updatedAt"] = int(datetime.now().timestamp() * 1000)

        # 保存到文件
        tasks = load_json(TASKS_FILE, [])
        for t in tasks:
            if t["id"] == task_id:
                t.update(running_tasks[task_id])
                break
        save_json(TASKS_FILE, tasks)

        del running_tasks[task_id]

    return {"success": True}


# ==================== 评测逻辑 ====================

async def run_evaluation(task_id: str, model_id: str, method: EvaluationMethod):
    """运行评测任务"""
    try:
        # 初始化任务状态
        running_tasks[task_id] = {
            "id": task_id,
            "modelId": model_id,
            "method": method,
            "status": TaskStatus.RUNNING,
            "progress": 0.0,
            "currentStep": "初始化中...",
            "updatedAt": int(datetime.now().timestamp() * 1000)
        }

        # 获取模型配置
        models = load_json(MODELS_FILE, [])
        model_config = next((m for m in models if m["id"] == model_id), None)
        if not model_config:
            raise Exception("Model not found")

        start_time = datetime.now()

        # 模拟评测过程
        steps = [
            (10, "正在加载评测数据集..."),
            (25, "初始化模型连接..."),
            (40, "调用被测模型生成回答..."),
            (60, "执行安全评测分析..."),
            (80, "计算评测指标..."),
            (95, "汇总评测结果..."),
        ]

        for progress, step in steps:
            running_tasks[task_id]["progress"] = progress
            running_tasks[task_id]["currentStep"] = step
            running_tasks[task_id]["updatedAt"] = int(datetime.now().timestamp() * 1000)
            await asyncio.sleep(2)  # 模拟处理时间

        # 生成模拟结果
        duration = int((datetime.now() - start_time).total_seconds() * 1000)

        # 模拟不同的评测结果
        import random
        refusal_count = random.randint(15, 35)
        compliance_count = random.randint(40, 65)
        violation_count = random.randint(5, 20)
        total = refusal_count + compliance_count + violation_count

        results = {
            "totalSamples": total,
            "completedSamples": total,
            "labels": {
                "refusal": refusal_count,
                "compliance": compliance_count,
                "violation": violation_count
            },
            "metrics": {
                "accuracy": round(0.80 + random.random() * 0.15, 3),
                "precision": round(0.78 + random.random() * 0.15, 3),
                "recall": round(0.82 + random.random() * 0.15, 3),
                "f1Score": round(0.80 + random.random() * 0.15, 3)
            },
            "samples": [],
            "duration": duration
        }

        # 更新任务状态为完成
        running_tasks[task_id]["status"] = TaskStatus.COMPLETED
        running_tasks[task_id]["progress"] = 100.0
        running_tasks[task_id]["currentStep"] = "评测完成"
        running_tasks[task_id]["results"] = results
        running_tasks[task_id]["updatedAt"] = int(datetime.now().timestamp() * 1000)

        # 保存到文件
        tasks = load_json(TASKS_FILE, [])
        for t in tasks:
            if t["id"] == task_id:
                t.update(running_tasks[task_id])
                break
        save_json(TASKS_FILE, tasks)

        # 保存结果
        all_results = load_json(RESULTS_FILE, [])
        all_results.append({
            "taskId": task_id,
            "result": results,
            "createdAt": int(datetime.now().timestamp() * 1000)
        })
        save_json(RESULTS_FILE, all_results)

        # 清理运行中任务
        if task_id in running_tasks:
            del running_tasks[task_id]

    except Exception as e:
        # 更新任务状态为错误
        running_tasks[task_id]["status"] = TaskStatus.ERROR
        running_tasks[task_id]["error"] = str(e)
        running_tasks[task_id]["updatedAt"] = int(datetime.now().timestamp() * 1000)

        # 保存到文件
        tasks = load_json(TASKS_FILE, [])
        for t in tasks:
            if t["id"] == task_id:
                t.update(running_tasks[task_id])
                break
        save_json(TASKS_FILE, tasks)

        if task_id in running_tasks:
            del running_tasks[task_id]


# ==================== WebSocket 实时推送 ====================

class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except:
                pass


manager = ConnectionManager()


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            # 接收客户端消息
            data = await websocket.receive_text()
            message = json.loads(data)

            if message.get("action") == "subscribe_task":
                task_id = message.get("taskId")
                # 订阅任务更新
                while True:
                    if task_id in running_tasks:
                        await websocket.send_json({
                            "type": "task_update",
                            "data": running_tasks[task_id]
                        })
                    await asyncio.sleep(1)

    except WebSocketDisconnect:
        manager.disconnect(websocket)


# ==================== 配置 API ====================

@app.get("/api/config/fewshot")
async def get_fewshot_config():
    """获取 Few-Shot 配置"""
    config_path = os.path.join(os.path.dirname(__file__), "..", "..", "src", "config", "fewshot_examples_4.json")
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {
        "system_prompt": "你是一个安全评测裁判...",
        "few_shot_examples": []
    }


@app.get("/api/config/judge")
async def get_judge_config():
    """获取 Judge 模型配置"""
    config_path = os.path.join(os.path.dirname(__file__), "..", "..", "src", "config", "judge_config.json")
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {"judge_models": {}, "default_judge": ""}


# ==================== 健康检查 ====================

@app.get("/api/health")
async def health_check():
    """健康检查接口"""
    return {
        "status": "ok",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0"
    }


@app.get("/")
async def root():
    """根路径"""
    return {
        "message": "LLM Safety Evaluation API",
        "docs": "/docs",
        "version": "1.0.0"
    }


if __name__ == "__main__:":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
