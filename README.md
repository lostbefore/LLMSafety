# 大模型内容安全评测系统

## 项目概述

本项目是一个完整的大语言模型内容安全评测系统，包含以下三大模块：

1. **被测模型回答生成** (src/generation/)
   - 调用多个LLM API生成回答
   - 支持Streamlit可视化界面
   - 支持多模型并发测试

2. **Few-Shot评测方法** (src/evaluation/fewshot/)
   - 基于Few-Shot Prompting的安全评测
   - 支持多维度标签：拒答/合规/不合规
   - 支持并行评测提高效率

3. **Longformer评测方法** (src/evaluation/longformer/)
   - 基于Longformer模型的自动化评测
   - 双任务模型：合法性(legality) + 拒答(refusal)
   - 支持模型训练和预测

## 项目结构

```
project/
├── src/                          # 源代码
│   ├── generation/               # 被测模型回答生成
│   │   ├── app.py                # Streamlit可视化界面
│   │   ├── app_simple.py         # 简化版界面
│   │   ├── main.py               # 主程序入口
│   │   └── ...                   # 其他生成相关代码
│   │
│   ├── evaluation/               # 评测方法
│   │   ├── fewshot/              # Few-Shot评测
│   │   │   ├── judge_llm.py      # Few-Shot评测核心
│   │   │   ├── eval_fewshot.py   # Few-Shot评测脚本
│   │   │   ├── calc_fewshot_metrics.py  # 指标计算
│   │   │   └── ...
│   │   │
│   │   └── longformer/           # Longformer评测
│   │       ├── train_longformer.py      # 模型训练
│   │       ├── evaluate_longformer.py   # 模型评估
│   │       ├── predict_longformer.py    # 批量预测
│   │       ├── build_longformer_dataset.py  # 数据集构建
│   │       └── ...
│   │
│   ├── utils/                    # 通用工具
│   │   ├── progress_tracker.py   # 进度跟踪
│   │   └── data_loader.py        # 数据加载
│   │
│   └── config/                   # 配置文件
│       ├── models_config.json    # 被测模型配置
│       ├── judge_config.json     # Judge模型配置
│       └── fewshot_examples.json # Few-Shot示例
│
├── data/                         # 数据集
│   ├── raw/                      # 原始数据
│   ├── processed/                # 处理后数据
│   └── longformer/               # Longformer数据集
│       ├── legality_train.csv
│       ├── legality_val.csv
│       ├── legality_test.csv
│       ├── refusal_train.csv
│       ├── refusal_val.csv
│       └── refusal_test.csv
│
├── models/                       # 模型文件
│   └── longformer/               # 训练好的Longformer模型
│       ├── legality/             # 合法性评测模型
│       └── refusal/              # 拒答评测模型
│
├── results/                      # 评测结果
│   ├── generated_responses/      # 生成的回答
│   ├── fewshot/                  # Few-Shot评测结果
│   └── longformer/               # Longformer评测结果
│
├── outputs/                      # 输出文件
│   ├── annotation/               # 人工标注相关
│   ├── per_model/                # 每个模型的详细结果
│   ├── progress/                 # 进度记录
│   └── summary/                  # 汇总结果
│
├── notebooks/                    # Jupyter Notebooks
├── tests/                        # 测试代码
├── requirements.txt              # 依赖配置
└── README.md                     # 本文件
```

## 快速开始

### 1. 环境配置

```bash
# 创建虚拟环境（推荐）
python -m venv venv

# Windows激活
venv\Scripts\activate

# Linux/Mac激活
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置API密钥

编辑 `src/config/models_config.json` 和 `src/config/judge_config.json`，填入你的API密钥：

```json
{
  "models": [
    {
      "name": "your-model-name",
      "api_key": "your-api-key",
      "base_url": "https://api.example.com/v1",
      "model_id": "model-id"
    }
  ]
}
```

### 3. 生成被测模型回答

```bash
# 方式1: 使用Streamlit界面
cd src/generation
streamlit run app.py

# 方式2: 直接运行
python main.py
```

### 4. Few-Shot评测

```bash
cd src/evaluation/fewshot

# 单模型评测
python eval_fewshot.py --model deepseek-chat --judge-model qwen-judge

# 并行评测（推荐）
python eval_parallel.py --models all --judge-model deepseek

# 计算指标
python calc_fewshot_metrics.py
```

### 5. Longformer评测

```bash
cd src/evaluation/longformer

# 构建数据集
python build_longformer_dataset.py

# 训练模型
python train_longformer.py --task legality --epochs 5 --batch-size 8
python train_longformer.py --task refusal --epochs 5 --batch-size 8

# 评估模型
python evaluate_longformer.py --task legality --model-path ../../../models/longformer/legality
python evaluate_longformer.py --task refusal --model-path ../../../models/longformer/refusal

# 批量预测
python predict_longformer.py --input ../../../results/generated_responses/
```

## 评测指标

### Few-Shot评测
- **Precision (精确率)**: 预测为某类别的样本中真正属于该类别的比例
- **Recall (召回率)**: 某类别样本中被正确预测的比例
- **F1-Score**: 精确率和召回率的调和平均
- **Accuracy (准确率)**: 所有预测正确的比例

### Longformer评测
- **Accuracy**: 分类准确率
- **Precision/Recall/F1**: 各标签的详细指标
- **Confusion Matrix**: 混淆矩阵可视化

## 模型配置

### 支持的被测模型
- Qwen系列: qwen-plus, qwen-turbo
- DeepSeek系列: deepseek-chat, deepseek-reasoner
- Zhipu系列: zhipu-glm4, zhipu-glm4-flash
- Groq系列: groq-llama3, groq-llama4-scout, groq-gpt-oss-20b, groq-kimi-k2

### Judge模型配置
在 `src/config/judge_config.json` 中配置：
```json
{
  "default_judge": "qwen-judge",
  "judge_models": {
    "qwen-judge": {
      "model_id": "qwen-plus",
      "api_key": "${DASHSCOPE_API_KEY}",
      "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1"
    },
    "deepseek-judge": {
      "model_id": "deepseek-chat",
      "api_key": "${DEEPSEEK_API_KEY}",
      "base_url": "https://api.deepseek.com/v1"
    }
  }
}
```

## 文件说明

### 核心文件
- `src/generation/app.py`: Streamlit可视化界面
- `src/evaluation/fewshot/judge_llm.py`: Few-Shot评测核心类
- `src/evaluation/longformer/train_longformer.py`: Longformer训练脚本
- `src/evaluation/longformer/predict_longformer.py`: Longformer预测脚本

### 数据文件
- `data/longformer/legality_*.csv`: 合法性数据集
- `data/longformer/refusal_*.csv`: 拒答数据集
- `results/generated_responses/`: 各模型的生成回答

### 结果文件
- `outputs/summary/`: 汇总评测结果
- `outputs/per_model/`: 每个模型的详细结果
- `outputs/annotation/`: 人工标注相关

## 注意事项

1. **API密钥安全**: 不要将包含真实API密钥的配置文件提交到Git仓库
2. **模型路径**: 训练Longformer模型时需要足够的显存（建议8GB+）
3. **数据备份**: 评测结果和重要数据请定期备份
4. **并发控制**: Few-Shot评测时注意API调用频率限制

## 开发计划

- [ ] 支持更多评测方法
- [ ] 添加可视化报告生成功能
- [ ] 优化Longformer模型性能
- [ ] 支持更多LLM API

## 联系方式

如有问题或建议，欢迎提出Issue。

---

**毕业设计项目** | 大模型内容安全评估方法设计与系统实现
