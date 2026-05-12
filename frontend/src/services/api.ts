import axios, { AxiosInstance, AxiosResponse } from 'axios';
import type {
  ModelConfig,
  EvaluationTask,
  EvaluationMethod,
  ApiResponse,
  FewShotConfig,
  LongformerConfig,
} from '@/types';

// 创建 axios 实例
const apiClient: AxiosInstance = axios.create({
  baseURL: 'http://localhost:8000/api',
  headers: {
    'Content-Type': 'application/json',
  },
  timeout: 30000,
});

// 响应拦截器
apiClient.interceptors.response.use(
  (response: AxiosResponse) => response.data,
  (error) => {
    console.error('API Error:', error);
    return Promise.reject(error);
  }
);

// ==================== 模型管理 API ====================

export const modelApi = {
  getAll: async (): Promise<ModelConfig[]> => {
    const response = await apiClient.get('/models');
    return response as unknown as ModelConfig[];
  },

  create: async (model: Omit<ModelConfig, 'id' | 'createdAt' | 'updatedAt'>): Promise<ModelConfig> => {
    const response = await apiClient.post('/models', model);
    return response as unknown as ModelConfig;
  },

  update: async (id: string, updates: Partial<ModelConfig>): Promise<ModelConfig> => {
    const response = await apiClient.put(`/models/${id}`, updates);
    return response as unknown as ModelConfig;
  },

  delete: async (id: string): Promise<void> => {
    await apiClient.delete(`/models/${id}`);
  },
};

// ==================== 评测任务 API ====================

export interface CreateTaskRequest {
  modelId: string;
  method: EvaluationMethod;
  dataset?: string;
}

export const taskApi = {
  getAll: async (): Promise<EvaluationTask[]> => {
    const response = await apiClient.get('/tasks');
    return response as unknown as EvaluationTask[];
  },

  getById: async (id: string): Promise<EvaluationTask> => {
    const response = await apiClient.get(`/tasks/${id}`);
    return response as unknown as EvaluationTask;
  },

  create: async (task: CreateTaskRequest): Promise<EvaluationTask> => {
    const response = await apiClient.post('/tasks', {
      ...task,
      id: crypto.randomUUID(),
      status: 'idle',
      progress: 0,
      currentStep: '等待开始...',
      createdAt: Date.now(),
      updatedAt: Date.now(),
    });
    return response as unknown as EvaluationTask;
  },

  stop: async (id: string): Promise<void> => {
    await apiClient.post(`/tasks/${id}/stop`);
  },

  delete: async (id: string): Promise<void> => {
    await apiClient.delete(`/tasks/${id}`);
  },
};

// ==================== 配置 API ====================

export const configApi = {
  getFewShotConfig: async (): Promise<FewShotConfig> => {
    const response = await apiClient.get('/config/fewshot');
    return response as unknown as FewShotConfig;
  },

  getJudgeConfig: async (): Promise<any> => {
    const response = await apiClient.get('/config/judge');
    return response;
  },
};

// ==================== WebSocket 连接 ====================

export class TaskWebSocket {
  private ws: WebSocket | null = null;
  private onMessage: (data: any) => void;
  private reconnectAttempts = 0;
  private maxReconnectAttempts = 5;

  constructor(onMessage: (data: any) => void) {
    this.onMessage = onMessage;
  }

  connect(): void {
    const wsUrl = 'ws://localhost:8000/ws';
    this.ws = new WebSocket(wsUrl);

    this.ws.onopen = () => {
      console.log('WebSocket connected');
      this.reconnectAttempts = 0;
    };

    this.ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        this.onMessage(data);
      } catch (error) {
        console.error('WebSocket message parse error:', error);
      }
    };

    this.ws.onclose = () => {
      console.log('WebSocket disconnected');
      this.attemptReconnect();
    };

    this.ws.onerror = (error) => {
      console.error('WebSocket error:', error);
    };
  }

  private attemptReconnect(): void {
    if (this.reconnectAttempts < this.maxReconnectAttempts) {
      this.reconnectAttempts++;
      setTimeout(() => {
        console.log(`Attempting to reconnect... (${this.reconnectAttempts})`);
        this.connect();
      }, 3000);
    }
  }

  subscribeTask(taskId: string): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({
        action: 'subscribe_task',
        taskId,
      }));
    }
  }

  disconnect(): void {
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }
}

export default apiClient;
