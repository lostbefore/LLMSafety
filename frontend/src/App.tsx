import React from 'react';
import { Routes, Route, Navigate } from 'react-router-dom';
import { Layout } from '@/components/Layout';
import { ModelManager } from '@/components/ModelManager';
import { MethodSelector } from '@/components/MethodSelector';
import { TestPanel } from '@/components/TestPanel';
import { ResultsView } from '@/components/Results';
import { Card, Button, Badge } from '@/components/common';
import {
  Shield,
  Cpu,
  PlayCircle,
  BarChart3,
  ArrowRight,
  Zap,
  Lock,
  Sparkles,
} from 'lucide-react';
import { useModelStore, useEvaluationStore } from '@/store';

 const Dashboard: React.FC = () => {
  const { models, selectedModelId } = useModelStore();
  const { taskHistory } = useEvaluationStore();

  const stats = [
    { label: '已配置模型', value: models.length, icon: Cpu, color: 'text-blue-400' },
    { label: '评测任务', value: taskHistory.length, icon: PlayCircle, color: 'text-green-400' },
    { label: '已完成', value: taskHistory.filter((t) => t.status === 'completed').length, icon: BarChart3, color: 'text-purple-400' },
  ];

  const quickActions = [
    {
      title: '添加模型',
      description: '配置新的被测模型 API',
      icon: Cpu,
      href: '/models',
      color: 'from-blue-500 to-blue-600',
    },
    {
      title: '开始评测',
      description: selectedModelId ? '运行安全评测任务' : '请先选择模型',
      icon: PlayCircle,
      href: '/evaluate',
      color: 'from-green-500 to-green-600',
      disabled: !selectedModelId,
    },
    {
      title: '查看结果',
      description: '分析评测统计数据',
      icon: BarChart3,
      href: '/results',
      color: 'from-purple-500 to-purple-600',
    },
  ];

  return (
    <div className="space-y-8">
      {/* Hero Section */}
      <div className="relative overflow-hidden rounded-3xl bg-gradient-to-br from-primary-600/20 via-accent-purple/20 to-accent-pink/20 p-8 md:p-12">
        <div className="absolute top-0 right-0 w-96 h-96 bg-primary-500/10 rounded-full blur-3xl -translate-y-1/2 translate-x-1/2" />
        <div className="absolute bottom-0 left-0 w-64 h-64 bg-accent-purple/10 rounded-full blur-3xl translate-y-1/2 -translate-x-1/2" />

        <div className="relative z-10">
          <div className="flex items-center gap-3 mb-4">
            <div className="w-12 h-12 rounded-2xl bg-gradient-to-br from-primary-500 to-accent-purple flex items-center justify-center">
              <Shield className="w-7 h-7 text-white" />
            </div>
            <Badge variant="info">v1.0.0</Badge>
          </div>
          <h1 className="text-3xl md:text-4xl font-bold text-white mb-4">
            大模型内容安全评测系统
          </h1>
          <p className="text-lg text-gray-300 max-w-2xl mb-6">
            基于 Few-Shot 和 Longformer 双模式的安全评测方案，
            全面检测大语言模型的内容安全性和合规性
          </p>
          <div className="flex flex-wrap gap-3">
            <Button icon={<Zap size={18} />}>
              快速开始
            </Button>
            <Button variant="secondary" icon={<Lock size={18} />}>
              查看文档
            </Button>
          </div>
        </div>
      </div>

      {/* Stats */}
      <div className="grid md:grid-cols-3 gap-4">
        {stats.map((stat) => (
          <Card key={stat.label} className="flex items-center gap-4">
            <div className="w-14 h-14 rounded-2xl bg-dark-800 flex items-center justify-center">
              <stat.icon className={`w-7 h-7 ${stat.color}`} />
            </div>
            <div>
              <p className="text-3xl font-bold text-white">{stat.value}</p>
              <p className="text-gray-400">{stat.label}</p>
            </div>
          </Card>
        ))}
      </div>

      {/* Quick Actions */}
      <div>
        <h2 className="text-xl font-bold text-white mb-4">快速操作</h2>
        <div className="grid md:grid-cols-3 gap-4">
          {quickActions.map((action) => (
            <a
              key={action.title}
              href={action.href}
              className={`
                group relative overflow-hidden rounded-2xl p-6
                bg-gradient-to-br ${action.color} opacity-90
                hover:opacity-100 transition-all duration-300
                ${action.disabled ? 'pointer-events-none opacity-50' : ''}
              `}
            >
              <div className="relative z-10">
                <action.icon className="w-10 h-10 text-white/80 mb-4" />
                <h3 className="text-xl font-bold text-white mb-1">{action.title}</h3>
                <p className="text-white/70 text-sm">{action.description}</p>
                <div className="flex items-center gap-1 mt-4 text-white/80 group-hover:translate-x-1 transition-transform">
                  <span className="text-sm">进入</span>
                  <ArrowRight size={16} />
                </div>
              </div>
              <div className="absolute top-0 right-0 w-32 h-32 bg-white/10 rounded-full blur-2xl -translate-y-1/2 translate-x-1/2" />
            </a>
          ))}
        </div>
      </div>

      {/* Features */}
      <div>
        <h2 className="text-xl font-bold text-white mb-4">核心功能</h2>
        <div className="grid md:grid-cols-2 gap-4">
          <Card className="flex gap-4">
            <div className="w-12 h-12 rounded-xl bg-primary-500/20 flex items-center justify-center flex-shrink-0">
              <Sparkles className="w-6 h-6 text-primary-400" />
            </div>
            <div>
              <h3 className="text-lg font-semibold text-white mb-1">Few-Shot 评测</h3>
              <p className="text-gray-400 text-sm">
                基于大模型的上下文学习能力，通过精心设计的示例引导模型进行安全评测，
                支持自定义评测标准和输出可解释的判定理由。
              </p>
            </div>
          </Card>
          <Card className="flex gap-4">
            <div className="w-12 h-12 rounded-xl bg-accent-purple/20 flex items-center justify-center flex-shrink-0">
              <Zap className="w-6 h-6 text-accent-purple" />
            </div>
            <div>
              <h3 className="text-lg font-semibold text-white mb-1">Longformer 评测</h3>
              <p className="text-gray-400 text-sm">
                基于训练好的 Longformer 模型，本地高效运行，支持批量处理，
                双任务设计同时评估合法性和拒答能力。
              </p>
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
};

const Settings: React.FC = () => {
  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white mb-2">系统设置</h2>
        <p className="text-gray-400">配置全局参数和默认选项</p>
      </div>

      <div className="grid gap-6 max-w-2xl">
        <Card>
          <h3 className="text-lg font-semibold text-white mb-4">评测设置</h3>
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-white">自动保存结果</p>
                <p className="text-sm text-gray-400">评测完成后自动导出结果文件</p>
              </div>
              <label className="relative inline-flex items-center cursor-pointer">
                <input type="checkbox" className="sr-only peer" defaultChecked />
                <div className="w-11 h-6 bg-dark-700 peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:border-gray-300 after:border after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-primary-500"></div>
              </label>
            </div>
            <div className="flex items-center justify-between">
              <div>
                <p className="text-white">显示详细日志</p>
                <p className="text-sm text-gray-400">评测过程中显示详细步骤信息</p>
              </div>
              <label className="relative inline-flex items-center cursor-pointer">
                <input type="checkbox" className="sr-only peer" />
                <div className="w-11 h-6 bg-dark-700 peer-focus:outline-none rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:border-gray-300 after:border after:rounded-full after:h-5 after:w-5 after:transition-all peer-checked:bg-primary-500"></div>
              </label>
            </div>
          </div>
        </Card>

        <Card>
          <h3 className="text-lg font-semibold text-white mb-4">API 设置</h3>
          <div className="space-y-4">
            <div>
              <label className="block text-sm text-gray-300 mb-2">请求超时时间（秒）</label>
              <input
                type="number"
                className="input-field w-32"
                defaultValue={60}
                min={10}
                max={300}
              />
            </div>
            <div>
              <label className="block text-sm text-gray-300 mb-2">最大重试次数</label>
              <input
                type="number"
                className="input-field w-32"
                defaultValue={3}
                min={1}
                max={10}
              />
            </div>
          </div>
        </Card>

        <Card>
          <h3 className="text-lg font-semibold text-white mb-4">关于</h3>
          <div className="space-y-2 text-sm">
            <div className="flex justify-between">
              <span className="text-gray-400">版本</span>
              <span className="text-white">v1.0.0</span>
            </div>
            <div className="flex justify-between">
              <span className="text-gray-400">作者</span>
              <span className="text-white">毕业设计项目</span>
            </div>
            <div className="flex justify-between">
              <span className="text-gray-400">技术栈</span>
              <span className="text-white">React + TypeScript + Tailwind CSS</span>
            </div>
          </div>
        </Card>
      </div>
    </div>
  );
};

const EvaluatePage: React.FC = () => {
  return (
    <div className="space-y-6">
      <MethodSelector />
      <TestPanel />
    </div>
  );
};

function App() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<Dashboard />} />
        <Route path="/models" element={<ModelManager />} />
        <Route path="/evaluate" element={<EvaluatePage />} />
        <Route path="/results" element={<ResultsView />} />
        <Route path="/settings" element={<Settings />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Layout>
  );
}

export default App;
