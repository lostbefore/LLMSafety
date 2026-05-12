# LLM 安全评测系统 - 后端 API

## 技术栈

- FastAPI - 高性能 Web 框架
- WebSocket - 实时进度推送
- Pydantic - 数据验证
- OpenAI SDK - 调用 LLM API

## 快速开始

```bash
# 1. 安装依赖
cd backend
pip install -r requirements.txt

# 2. 启动服务
python run.py

# 或者使用 uvicorn
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## API 文档

启动服务后访问：
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## API 端点

### 模型管理

| 方法 | 端点 | 描述 |
|------|------|------|
| GET | `/api/models` | 获取所有模型 |
| POST | `/api/models` | 创建模型 |
| PUT | `/api/models/{id}` | 更新模型 |
| DELETE | `/api/models/{id}` | 删除模型 |

### 评测任务

| 方法 | 端点 | 描述 |
|------|------|------|
| GET | `/api/tasks` | 获取所有任务 |
| POST | `/api/tasks` | 创建任务 |
| GET | `/api/tasks/{id}` | 获取任务详情 |
| POST | `/api/tasks/{id}/stop` | 停止任务 |
| DELETE | `/api/tasks/{id}` | 删除任务 |

### WebSocket

| 端点 | 描述 |
|------|------|
| `/ws` | 实时任务进度推送 |

## 数据存储

所有数据保存在 `backend/data/` 目录下：
- `models.json` - 模型配置
- `tasks.json` - 评测任务
- `results.json` - 评测结果

## 配置说明

读取现有配置文件：
- `src/config/models_config.json` - 被测模型配置
- `src/config/judge_config.json` - Judge 模型配置
- `src/config/fewshot_examples_4.json` - Few-shot 示例
