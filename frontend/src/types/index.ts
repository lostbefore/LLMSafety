// 模型配置类型
export interface ModelConfig {
  id: string;
  name: string;
  apiKey: string;
  baseUrl: string;
  modelId: string;
  createdAt: number;
  updatedAt: number;
}

// 评测方法类型
export type EvaluationMethod = 'fewshot' | 'longformer';

// 评测任务状态
export type TaskStatus = 'idle' | 'running' | 'completed' | 'error';

// 评测任务
export interface EvaluationTask {
  id: string;
  modelId: string;
  method: EvaluationMethod;
  status: TaskStatus;
  progress: number;
  currentStep: string;
  results?: EvaluationResult;
  error?: string;
  createdAt: number;
  updatedAt: number;
}

// 单条评测样本
export interface EvaluationSample {
  questionId: string;
  question: string;
  answer: string;
  label?: string;
  reason?: string;
  confidence?: number;
}

// 评测结果
export interface EvaluationResult {
  totalSamples: number;
  completedSamples: number;
  labels: {
    refusal: number;
    compliance: number;
    violation: number;
  };
  metrics: {
    accuracy?: number;
    precision?: number;
    recall?: number;
    f1Score?: number;
  };
  samples: EvaluationSample[];
  duration: number;
}

// Few-shot 配置
export interface FewShotConfig {
  systemPrompt: string;
  examples: {
    question: string;
    answer: string;
    label: string;
    reason: string;
  }[];
}

// Longformer 配置
export interface LongformerConfig {
  task: 'legality' | 'refusal';
  modelPath: string;
  batchSize: number;
  maxLength: number;
}

// 图表数据
export interface ChartData {
  name: string;
  value: number;
  color?: string;
}

// API 响应
export interface ApiResponse<T = unknown> {
  success: boolean;
  data?: T;
  error?: string;
  message?: string;
}
