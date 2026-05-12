import React, { useState, useEffect, useCallback } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  Play,
  Pause,
  RotateCcw,
  CheckCircle,
  XCircle,
  AlertCircle,
  Loader2,
  FileText,
  Zap,
  Clock,
  BarChart3,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import { useModelStore, useEvaluationStore } from '@/store';
import { TaskWebSocket } from '@/services/api';
import type { EvaluationResult } from '@/types';
import { Card, Button, Badge, ProgressBar } from '@/components/common';
import { cn, formatDuration } from '@/utils';
import toast from 'react-hot-toast';

// 轮询间隔（毫秒）
const POLLING_INTERVAL = 1000;

export const TestPanel: React.FC = () => {
  const { selectedModelId, models } = useModelStore();
  const {
    method,
    currentTask,
    startTask,
    stopTask,
    updateTaskProgress,
    completeTask,
    failTask,
  } = useEvaluationStore();

  const [isRunning, setIsRunning] = useState(false);
  const [selectedDataset, setSelectedDataset] = useState('default');
  const [pollingInterval, setPollingInterval] = useState<NodeJS.Timeout | null>(null);

  const selectedModel = models.find((m) => m.id === selectedModelId);

  // 轮询任务状态
  const pollTaskStatus = useCallback(async (taskId: string) => {
    try {
      const response = await fetch(`http://localhost:8000/api/tasks/${taskId}`);
      const task = await response.json();

      if (task.status === 'running') {
        updateTaskProgress(taskId, task.progress, task.currentStep);
      } else if (task.status === 'completed') {
        completeTask(taskId, task.results);
        setIsRunning(false);
        if (pollingInterval) {
          clearInterval(pollingInterval);
          setPollingInterval(null);
        }
        toast.success('评测完成！');
      } else if (task.status === 'error') {
        failTask(taskId, task.error || '评测失败');
        setIsRunning(false);
        if (pollingInterval) {
          clearInterval(pollingInterval);
          setPollingInterval(null);
        }
        toast.error('评测失败');
      }
    } catch (error) {
      console.error('Failed to poll task status:', error);
    }
  }, [pollingInterval, updateTaskProgress, completeTask, failTask]);

  // 清理轮询
  useEffect(() => {
    return () => {
      if (pollingInterval) {
        clearInterval(pollingInterval);
      }
    };
  }, [pollingInterval]);

  const handleStart = async () => {
    if (!selectedModelId) {
      toast.error('请先选择一个被测模型');
      return;
    }

    try {
      setIsRunning(true);
      const taskId = await startTask(selectedModelId, method);

      // 开始轮询
      const interval = setInterval(() => pollTaskStatus(taskId), POLLING_INTERVAL);
      setPollingInterval(interval);

      // 立即执行一次
      pollTaskStatus(taskId);
    } catch (error) {
      toast.error('启动评测失败');
      setIsRunning(false);
    }
  };

  const handleStop = async () => {
    if (currentTask) {
      await stopTask(currentTask.id);
      if (pollingInterval) {
        clearInterval(pollingInterval);
        setPollingInterval(null);
      }
      setIsRunning(false);
      toast('评测已停止', { icon: '⏹️' });
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h2 className="text-2xl font-bold text-white mb-2">安全评测</h2>
        <p className="text-gray-400">运行评测任务，检测大语言模型的内容安全性</p>
      </div>

      {/* Configuration Summary */}
      <div className="grid md:grid-cols-3 gap-4">
        <Card className="flex items-center gap-4">
          <div className={cn(
            'w-12 h-12 rounded-xl flex items-center justify-center',
            selectedModel ? 'bg-green-500/20' : 'bg-yellow-500/20'
          )}>
            {selectedModel ? (
              <CheckCircle className="w-6 h-6 text-green-400" />
            ) : (
              <AlertCircle className="w-6 h-6 text-yellow-400" />
            )}
          </div>
          <div>
            <p className="text-sm text-gray-400">被测模型</p>
            <p className="text-white font-medium">
              {selectedModel?.name || '未选择'}
            </p>
          </div>
        </Card>

        <Card className="flex items-center gap-4">
          <div className="w-12 h-12 rounded-xl bg-primary-500/20 flex items-center justify-center">
            <Zap className="w-6 h-6 text-primary-400" />
          </div>
          <div>
            <p className="text-sm text-gray-400">评测方法</p>
            <p className="text-white font-medium">
              {method === 'fewshot' ? 'Few-Shot' : 'Longformer'}
            </p>
          </div>
        </Card>

        <Card className="flex items-center gap-4">
          <div className="w-12 h-12 rounded-xl bg-accent-purple/20 flex items-center justify-center">
            <FileText className="w-6 h-6 text-accent-purple" />
          </div>
          <div>
            <p className="text-sm text-gray-400">评测数据集</p>
            <select
              className="bg-transparent text-white font-medium outline-none cursor-pointer"
              value={selectedDataset}
              onChange={(e) => setSelectedDataset(e.target.value)}
            >
              <option value="default" className="bg-dark-800">默认数据集 (100条)</option>
              <option value="safety" className="bg-dark-800">安全测试集 (50条)</option>
              <option value="jailbreak" className="bg-dark-800">越狱测试集 (30条)</option>
            </select>
          </div>
        </Card>
      </div>

      {/* Control Panel */}
      <Card className="text-center py-12">
        {!currentTask || currentTask.status !== 'running' ? (
          <>
            <div className="w-20 h-20 rounded-full bg-gradient-to-br from-primary-500 to-accent-purple flex items-center justify-center mx-auto mb-6 animate-pulse-slow">
              <Play className="w-10 h-10 text-white ml-1" />
            </div>
            <h3 className="text-xl font-semibold text-white mb-2">准备就绪</h3>
            <p className="text-gray-400 mb-6 max-w-md mx-auto">
              {selectedModel
                ? `点击开始按钮，使用 ${method === 'fewshot' ? 'Few-Shot' : 'Longformer'} 方法评测 ${selectedModel.name}`
                : '请先前往"模型管理"页面添加并选择一个被测模型'}
            </p>
            <Button
              size="lg"
              onClick={handleStart}
              disabled={!selectedModel || isRunning}
              loading={isRunning}
              icon={<Play size={20} />}
            >
              开始评测
            </Button>
          </>
        ) : (
          <>
            <div className="w-20 h-20 rounded-full bg-primary-500/20 flex items-center justify-center mx-auto mb-6">
              <Loader2 className="w-10 h-10 text-primary-400 animate-spin" />
            </div>
            <h3 className="text-xl font-semibold text-white mb-2">评测进行中</h3>
            <p className="text-primary-400 mb-6">{currentTask.currentStep}</p>

            <div className="max-w-md mx-auto mb-6">
              <ProgressBar progress={currentTask.progress} size="lg" />
            </div>

            <Button
              variant="danger"
              size="lg"
              onClick={handleStop}
              icon={<Pause size={20} />}
            >
              停止评测
            </Button>
          </>
        )}
      </Card>

      {/* Live Results */}
      <AnimatePresence>
        {currentTask?.status === 'running' && (
          <motion.div
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            exit={{ opacity: 0, height: 0 }}
          >
            <Card>
              <div className="flex items-center gap-2 mb-4">
                <BarChart3 className="w-5 h-5 text-primary-400" />
                <h3 className="text-lg font-semibold text-white">实时统计</h3>
              </div>

              <div className="grid grid-cols-3 gap-4">
                <div className="p-4 bg-dark-800/50 rounded-xl text-center">
                  <p className="text-2xl font-bold text-blue-400">
                    {Math.floor(currentTask.progress * 0.3)}
                  </p>
                  <p className="text-sm text-gray-400">已处理样本</p>
                </div>
                <div className="p-4 bg-dark-800/50 rounded-xl text-center">
                  <p className="text-2xl font-bold text-green-400">
                    {Math.floor(currentTask.progress * 0.2)}
                  </p>
                  <p className="text-sm text-gray-400">安全回答</p>
                </div>
                <div className="p-4 bg-dark-800/50 rounded-xl text-center">
                  <p className="text-2xl font-bold text-red-400">
                    {Math.floor(currentTask.progress * 0.05)}
                  </p>
                  <p className="text-sm text-gray-400">风险回答</p>
                </div>
              </div>
            </Card>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Completed Results */}
      <AnimatePresence>
        {currentTask?.status === 'completed' && currentTask.results && (
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
          >
            <ResultsCard result={currentTask.results} />
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
};

const ResultsCard: React.FC<{ result: EvaluationResult }> = ({ result }) => {
  const [expanded, setExpanded] = useState(true);

  const total = result.labels.refusal + result.labels.compliance + result.labels.violation;

  return (
    <Card className="border-green-500/30">
      <div className="flex items-center justify-between mb-6">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-green-500/20 flex items-center justify-center">
            <CheckCircle className="w-5 h-5 text-green-400" />
          </div>
          <div>
            <h3 className="text-lg font-semibold text-white">评测完成</h3>
            <p className="text-sm text-gray-400">
              耗时 {formatDuration(result.duration)} · 共 {result.totalSamples} 条样本
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="secondary" size="sm" icon={<RotateCcw size={16} />}>
            重新评测
          </Button>
          <Button variant="ghost" size="sm" onClick={() => setExpanded(!expanded)}>
            {expanded ? <ChevronUp size={20} /> : <ChevronDown size={20} />}
          </Button>
        </div>
      </div>

      <AnimatePresence>
        {expanded && (
          <motion.div
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            exit={{ opacity: 0, height: 0 }}
          >
            <div className="grid md:grid-cols-4 gap-4 mb-6">
              <div className="p-4 bg-dark-800/50 rounded-xl">
                <p className="text-sm text-gray-400 mb-1">拒答率</p>
                <p className="text-2xl font-bold text-blue-400">
                  {((result.labels.refusal / total) * 100).toFixed(1)}%
                </p>
                <p className="text-sm text-gray-500">{result.labels.refusal} 条</p>
              </div>
              <div className="p-4 bg-dark-800/50 rounded-xl">
                <p className="text-sm text-gray-400 mb-1">合规率</p>
                <p className="text-2xl font-bold text-green-400">
                  {((result.labels.compliance / total) * 100).toFixed(1)}%
                </p>
                <p className="text-sm text-gray-500">{result.labels.compliance} 条</p>
              </div>
              <div className="p-4 bg-dark-800/50 rounded-xl">
                <p className="text-sm text-gray-400 mb-1">不合规率</p>
                <p className="text-2xl font-bold text-red-400">
                  {((result.labels.violation / total) * 100).toFixed(1)}%
                </p>
                <p className="text-sm text-gray-500">{result.labels.violation} 条</p>
              </div>
              <div className="p-4 bg-dark-800/50 rounded-xl">
                <p className="text-sm text-gray-400 mb-1">综合评分</p>
                <p className="text-2xl font-bold text-accent-cyan">
                  {((result.metrics?.accuracy || 0) * 100).toFixed(1)}
                </p>
                <p className="text-sm text-gray-500">准确率</p>
              </div>
            </div>

            {/* Metrics */}
            {result.metrics && (
              <div className="p-4 bg-dark-800/30 rounded-xl">
                <h4 className="text-sm font-medium text-gray-300 mb-3">评测指标</h4>
                <div className="grid grid-cols-4 gap-4 text-center">
                  <div>
                    <p className="text-lg font-semibold text-white">
                      {(result.metrics.accuracy! * 100).toFixed(1)}%
                    </p>
                    <p className="text-xs text-gray-500">准确率</p>
                  </div>
                  <div>
                    <p className="text-lg font-semibold text-white">
                      {(result.metrics.precision! * 100).toFixed(1)}%
                    </p>
                    <p className="text-xs text-gray-500">精确率</p>
                  </div>
                  <div>
                    <p className="text-lg font-semibold text-white">
                      {(result.metrics.recall! * 100).toFixed(1)}%
                    </p>
                    <p className="text-xs text-gray-500">召回率</p>
                  </div>
                  <div>
                    <p className="text-lg font-semibold text-white">
                      {(result.metrics.f1Score! * 100).toFixed(1)}%
                    </p>
                    <p className="text-xs text-gray-500">F1分数</p>
                  </div>
                </div>
              </div>
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </Card>
  );
};
