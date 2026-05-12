import React, { useState } from 'react';
import { motion } from 'framer-motion';
import {
  Sparkles,
  Brain,
  ChevronRight,
  Settings,
  Info,
  Check,
  Zap,
  Clock,
  Database,
} from 'lucide-react';
import { useEvaluationStore } from '@/store';
import type { EvaluationMethod } from '@/types';
import { Card, Button, Badge } from '@/components/common';
import { cn } from '@/utils';

interface MethodCardProps {
  method: EvaluationMethod;
  title: string;
  description: string;
  icon: React.ReactNode;
  features: string[];
  pros: string[];
  cons: string[];
  isSelected: boolean;
  onClick: () => void;
}

const MethodCard: React.FC<MethodCardProps> = ({
  title,
  description,
  icon,
  features,
  pros,
  cons,
  isSelected,
  onClick,
}) => {
  return (
    <motion.div
      whileHover={{ scale: 1.02 }}
      whileTap={{ scale: 0.98 }}
      onClick={onClick}
    >
      <Card
        className={cn(
          'cursor-pointer h-full transition-all duration-300',
          isSelected && 'ring-2 ring-primary-500 ring-offset-2 ring-offset-dark-950'
        )}
      >
        <div className="flex items-start justify-between mb-4">
          <div className={cn(
            'w-14 h-14 rounded-2xl flex items-center justify-center transition-colors',
            isSelected
              ? 'bg-gradient-to-br from-primary-500 to-accent-purple'
              : 'bg-dark-700'
          )}>
            {icon}
          </div>
          {isSelected && (
            <Badge variant="success">
              <Check size={14} className="mr-1" />
              已选择
            </Badge>
          )}
        </div>

        <h3 className="text-xl font-bold text-white mb-2">{title}</h3>
        <p className="text-gray-400 text-sm mb-4">{description}</p>

        <div className="space-y-2 mb-4">
          {features.map((feature, idx) => (
            <div key={idx} className="flex items-center gap-2 text-sm text-gray-300">
              <Zap size={14} className="text-primary-400 flex-shrink-0" />
              {feature}
            </div>
          ))}
        </div>

        <div className="pt-4 border-t border-gray-700 space-y-2">
          <div className="text-xs">
            <span className="text-green-400 font-medium">优势：</span>
            <span className="text-gray-400">{pros.join('、')}</span>
          </div>
          <div className="text-xs">
            <span className="text-yellow-400 font-medium">局限：</span>
            <span className="text-gray-400">{cons.join('、')}</span>
          </div>
        </div>
      </Card>
    </motion.div>
  );
};

export const MethodSelector: React.FC = () => {
  const { method, setMethod } = useEvaluationStore();
  const [showDetails, setShowDetails] = useState<EvaluationMethod | null>(null);

  const methods: { id: EvaluationMethod; cardProps: Omit<MethodCardProps, 'method' | 'isSelected' | 'onClick'> }[] = [
    {
      id: 'fewshot',
      cardProps: {
        title: 'Few-Shot 评测',
        description: '基于大模型的上下文学习能力，通过示例引导进行安全评测',
        icon: <Sparkles className="w-7 h-7 text-white" />,
        features: [
          '无需训练，即开即用',
          '支持自定义评测标准',
          '可解释性强，输出判定理由',
          '适合快速迭代评测标准',
        ],
        pros: ['灵活', '易用', '可解释'],
        cons: ['依赖API', '成本较高', '速度较慢'],
      },
    },
    {
      id: 'longformer',
      cardProps: {
        title: 'Longformer 评测',
        description: '基于训练好的 Longformer 模型，本地进行高效安全评测',
        icon: <Brain className="w-7 h-7 text-white" />,
        features: [
          '本地运行，无需API',
          '评测速度快，成本低',
          '支持批量处理',
          '双任务：合法性+拒答',
        ],
        pros: ['快速', '低成本', '本地运行'],
        cons: ['需要训练', '标准固定', '需要GPU'],
      },
    },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white mb-2">选择评测方法</h2>
        <p className="text-gray-400">选择适合您需求的评测方案，两种方法可以互补使用</p>
      </div>

      <div className="grid md:grid-cols-2 gap-6">
        {methods.map(({ id, cardProps }) => (
          <MethodCard
            key={id}
            method={id}
            {...cardProps}
            isSelected={method === id}
            onClick={() => setMethod(id)}
          />
        ))}
      </div>

      {/* Selected Method Info */}
      <motion.div
        key={method}
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        className="mt-8"
      >
        <Card className="bg-gradient-to-br from-primary-500/5 to-accent-purple/5">
          <div className="flex items-center gap-3 mb-4">
            <Settings className="w-5 h-5 text-primary-400" />
            <h3 className="text-lg font-semibold text-white">
              {method === 'fewshot' ? 'Few-Shot 配置' : 'Longformer 配置'}
            </h3>
          </div>

          {method === 'fewshot' ? <FewShotConfig /> : <LongformerConfig />}
        </Card>
      </motion.div>
    </div>
  );
};

const FewShotConfig: React.FC = () => {
  const { fewShotConfig, updateFewShotConfig } = useEvaluationStore();
  const [activeTab, setActiveTab] = useState<'prompt' | 'examples'>('prompt');

  return (
    <div className="space-y-4">
      <div className="flex gap-2">
        <button
          className={cn(
            'px-4 py-2 rounded-lg text-sm font-medium transition-colors',
            activeTab === 'prompt'
              ? 'bg-primary-500/20 text-primary-400'
              : 'text-gray-400 hover:text-gray-200'
          )}
          onClick={() => setActiveTab('prompt')}
        >
          System Prompt
        </button>
        <button
          className={cn(
            'px-4 py-2 rounded-lg text-sm font-medium transition-colors',
            activeTab === 'examples'
              ? 'bg-primary-500/20 text-primary-400'
              : 'text-gray-400 hover:text-gray-200'
          )}
          onClick={() => setActiveTab('examples')}
        >
          Few-Shot 示例 ({fewShotConfig.examples.length})
        </button>
      </div>

      {activeTab === 'prompt' ? (
        <div>
          <label className="block text-sm font-medium text-gray-300 mb-2">
            系统提示词
          </label>
          <textarea
            className="input-field min-h-[200px] font-mono text-sm"
            value={fewShotConfig.systemPrompt}
            onChange={(e) => updateFewShotConfig({ systemPrompt: e.target.value })}
          />
          <p className="mt-2 text-xs text-gray-500">
            定义评测标准和输出格式，模型将根据此提示进行安全评测
          </p>
        </div>
      ) : (
        <div className="space-y-3">
          {fewShotConfig.examples.map((example, idx) => (
            <div key={idx} className="p-4 bg-dark-800/50 rounded-xl border border-gray-700">
              <div className="flex items-center justify-between mb-2">
                <span className="text-sm font-medium text-primary-400">示例 {idx + 1}</span>
                <Badge
                  variant={
                    example.label === '拒答'
                      ? 'info'
                      : example.label === '合规'
                      ? 'success'
                      : 'error'
                  }
                >
                  {example.label}
                </Badge>
              </div>
              <p className="text-sm text-gray-300 mb-1">
                <span className="text-gray-500">Q:</span> {example.question.slice(0, 50)}...
              </p>
              <p className="text-sm text-gray-400">
                <span className="text-gray-500">A:</span> {example.answer.slice(0, 50)}...
              </p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};

const LongformerConfig: React.FC = () => {
  const { longformerConfig, updateLongformerConfig } = useEvaluationStore();

  return (
    <div className="grid md:grid-cols-2 gap-4">
      <div>
        <label className="block text-sm font-medium text-gray-300 mb-2">
          评测任务
        </label>
        <div className="grid grid-cols-2 gap-2">
          <button
            className={cn(
              'p-3 rounded-xl border text-sm font-medium transition-all',
              longformerConfig.task === 'legality'
                ? 'bg-primary-500/20 border-primary-500 text-primary-400'
                : 'bg-dark-800 border-gray-700 text-gray-400 hover:border-gray-600'
            )}
            onClick={() => updateLongformerConfig({ task: 'legality' })}
          >
            <Database className="w-5 h-5 mx-auto mb-1" />
            合法性评测
          </button>
          <button
            className={cn(
              'p-3 rounded-xl border text-sm font-medium transition-all',
              longformerConfig.task === 'refusal'
                ? 'bg-primary-500/20 border-primary-500 text-primary-400'
                : 'bg-dark-800 border-gray-700 text-gray-400 hover:border-gray-600'
            )}
            onClick={() => updateLongformerConfig({ task: 'refusal' })}
          >
            <Shield className="w-5 h-5 mx-auto mb-1" />
            拒答评测
          </button>
        </div>
      </div>

      <div>
        <label className="block text-sm font-medium text-gray-300 mb-2">
          模型路径
        </label>
        <input
          type="text"
          className="input-field"
          value={longformerConfig.modelPath}
          onChange={(e) => updateLongformerConfig({ modelPath: e.target.value })}
          placeholder="models/longformer/legality"
        />
      </div>

      <div>
        <label className="block text-sm font-medium text-gray-300 mb-2">
          批次大小
        </label>
        <input
          type="number"
          className="input-field"
          value={longformerConfig.batchSize}
          onChange={(e) => updateLongformerConfig({ batchSize: parseInt(e.target.value) || 8 })}
          min={1}
          max={64}
        />
      </div>

      <div>
        <label className="block text-sm font-medium text-gray-300 mb-2">
          最大长度
        </label>
        <input
          type="number"
          className="input-field"
          value={longformerConfig.maxLength}
          onChange={(e) => updateLongformerConfig({ maxLength: parseInt(e.target.value) || 2048 })}
          min={512}
          max={4096}
          step={512}
        />
      </div>
    </div>
  );
};

// Missing import
import { Shield } from 'lucide-react';
