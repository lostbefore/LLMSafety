# LLM 安全评测系统 - React 前端

## 功能特性

- **模型管理**：添加、编辑、删除被测模型配置，支持多种 LLM API
- **双模式评测**：
  - Few-Shot：基于大模型上下文学习的灵活评测
  - Longformer：本地高效运行的训练模型评测
- **实时进度**：评测过程中实时显示进度和统计
- **数据可视化**：丰富的图表展示评测结果
- **历史记录**：保存和查看历史评测任务

## 技术栈

- React 18 + TypeScript
- Tailwind CSS + Framer Motion
- Zustand 状态管理
- Recharts 图表库
- Lucide React 图标

## 快速开始

```bash
# 安装依赖
npm install

# 启动开发服务器
npm run dev

# 构建生产版本
npm run build
```

## 项目结构

```
src/
├── components/       # 组件
│   ├── Layout/      # 布局
│   ├── ModelManager/# 模型管理
│   ├── MethodSelector/  # 方法选择
│   ├── TestPanel/   # 测试面板
│   └── Results/     # 结果展示
├── store/           # 状态管理
├── types/           # 类型定义
├── utils/           # 工具函数
└── styles/          # 全局样式
```

## 截图

- 暗黑主题界面
- 玻璃拟态设计
- 流畅动画效果
