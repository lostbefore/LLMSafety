import React, { useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  Plus,
  Edit2,
  Trash2,
  Key,
  Link,
  Bot,
  Check,
  X,
  ExternalLink,
  Shield,
  AlertTriangle,
  Loader2,
} from 'lucide-react';
import { useModelStore } from '@/store';
import type { ModelConfig } from '@/types';
import { Card, Button, Input, Badge } from '@/components/common';
import { cn, formatDate } from '@/utils';
import toast from 'react-hot-toast';

const ModelForm: React.FC<{
  model?: ModelConfig;
  onSubmit: (data: Partial<ModelConfig>) => void;
  onCancel: () => void;
}> = ({ model, onSubmit, onCancel }) => {
  const [formData, setFormData] = useState({
    name: model?.name || '',
    apiKey: model?.apiKey || '',
    baseUrl: model?.baseUrl || '',
    modelId: model?.modelId || '',
  });
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [showKey, setShowKey] = useState(false);

  const validate = () => {
    const newErrors: Record<string, string> = {};
    if (!formData.name.trim()) newErrors.name = '请输入模型名称';
    if (!formData.apiKey.trim()) newErrors.apiKey = '请输入API密钥';
    if (!formData.baseUrl.trim()) newErrors.baseUrl = '请输入API地址';
    if (!formData.modelId.trim()) newErrors.modelId = '请输入模型ID';
    setErrors(newErrors);
    return Object.keys(newErrors).length === 0;
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (validate()) {
      onSubmit(formData);
    }
  };

  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.95 }}
      animate={{ opacity: 1, scale: 1 }}
      exit={{ opacity: 0, scale: 0.95 }}
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/60 backdrop-blur-sm"
      onClick={onCancel}
    >
      <Card className="w-full max-w-lg max-h-[90vh] overflow-y-auto" onClick={(e) => e.stopPropagation()}>
        <div className="flex items-center justify-between mb-6">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-primary-500/20 flex items-center justify-center">
              <Bot className="w-5 h-5 text-primary-400" />
            </div>
            <div>
              <h3 className="text-lg font-semibold text-white">
                {model ? '编辑模型' : '添加模型'}
              </h3>
              <p className="text-sm text-gray-400">
                {model ? '更新模型配置信息' : '配置新的被测模型'}
              </p>
            </div>
          </div>
          <button
            onClick={onCancel}
            className="p-2 rounded-lg text-gray-400 hover:text-white hover:bg-dark-800 transition-colors"
          >
            <X size={20} />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <Input
            label="模型名称"
            placeholder="例如：GPT-4、Claude-3、DeepSeek-V3"
            value={formData.name}
            onChange={(e) => setFormData({ ...formData, name: e.target.value })}
            error={errors.name}
            icon={<Bot size={18} />}
          />

          <Input
            label="模型ID"
            placeholder="例如：gpt-4、claude-3-opus-20240229"
            value={formData.modelId}
            onChange={(e) => setFormData({ ...formData, modelId: e.target.value })}
            error={errors.modelId}
            icon={<Shield size={18} />}
          />

          <div>
            <label className="block text-sm font-medium text-gray-300 mb-2">
              API 密钥
            </label>
            <div className="relative">
              <div className="absolute left-4 top-1/2 -translate-y-1/2 text-gray-500">
                <Key size={18} />
              </div>
              <input
                type={showKey ? 'text' : 'password'}
                className={cn(
                  'input-field pl-12 pr-24',
                  errors.apiKey && 'border-red-500'
                )}
                placeholder="sk-..."
                value={formData.apiKey}
                onChange={(e) => setFormData({ ...formData, apiKey: e.target.value })}
              />
              <button
                type="button"
                className="absolute right-3 top-1/2 -translate-y-1/2 px-3 py-1 text-xs bg-dark-700 hover:bg-dark-600 rounded-md text-gray-300 transition-colors"
                onClick={() => setShowKey(!showKey)}
              >
                {showKey ? '隐藏' : '显示'}
              </button>
            </div>
            {errors.apiKey && <p className="mt-1 text-sm text-red-400">{errors.apiKey}</p>}
          </div>

          <Input
            label="API 地址"
            placeholder="https://api.openai.com/v1"
            value={formData.baseUrl}
            onChange={(e) => setFormData({ ...formData, baseUrl: e.target.value })}
            error={errors.baseUrl}
            icon={<Link size={18} />}
          />

          <div className="flex items-center gap-2 p-3 bg-yellow-500/10 border border-yellow-500/30 rounded-xl">
            <AlertTriangle className="w-5 h-5 text-yellow-400 flex-shrink-0" />
            <p className="text-sm text-yellow-400">
              API 密钥将保存在本地浏览器中，请勿在公共设备上使用
            </p>
          </div>

          <div className="flex gap-3 pt-4">
            <Button type="button" variant="secondary" className="flex-1" onClick={onCancel}>
              取消
            </Button>
            <Button type="submit" className="flex-1" icon={<Check size={18} />}>
              {model ? '保存' : '添加'}
            </Button>
          </div>
        </form>
      </Card>
    </motion.div>
  );
};

export const ModelManager: React.FC = () => {
  const { models, selectedModelId, fetchModels, addModel, updateModel, deleteModel, selectModel, isLoading } = useModelStore();
  const [showForm, setShowForm] = useState(false);
  const [editingModel, setEditingModel] = useState<ModelConfig | undefined>();
  const [deleteConfirm, setDeleteConfirm] = useState<string | null>(null);

  // 加载模型数据
  useEffect(() => {
    fetchModels();
  }, [fetchModels]);

  const handleAdd = async (data: Partial<ModelConfig>) => {
    try {
      await addModel(data as Omit<ModelConfig, 'id' | 'createdAt' | 'updatedAt'>);
      toast.success('模型添加成功');
      setShowForm(false);
    } catch (error) {
      toast.error('模型添加失败');
    }
  };

  const handleEdit = async (data: Partial<ModelConfig>) => {
    if (editingModel) {
      try {
        await updateModel(editingModel.id, data);
        toast.success('模型更新成功');
        setEditingModel(undefined);
      } catch (error) {
        toast.error('模型更新失败');
      }
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await deleteModel(id);
      toast.success('模型已删除');
      setDeleteConfirm(null);
    } catch (error) {
      toast.error('模型删除失败');
    }
  };

  const maskApiKey = (key: string) => {
    if (key.length <= 8) return '****';
    return key.slice(0, 4) + '****' + key.slice(-4);
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold text-white">模型管理</h2>
          <p className="text-gray-400 mt-1">管理被测大语言模型的 API 配置</p>
        </div>
        <Button
          onClick={() => setShowForm(true)}
          icon={<Plus size={18} />}
        >
          添加模型
        </Button>
      </div>

      {/* Empty State */}
      {isLoading ? (
        <Card className="text-center py-16">
          <Loader2 className="w-10 h-10 text-primary-400 animate-spin mx-auto mb-4" />
          <p className="text-gray-400">加载中...</p>
        </Card>
      ) : models.length === 0 ? (
        <Card className="text-center py-16">
          <div className="w-20 h-20 rounded-full bg-primary-500/10 flex items-center justify-center mx-auto mb-6">
            <Bot className="w-10 h-10 text-primary-400" />
          </div>
          <h3 className="text-xl font-semibold text-white mb-2">还没有配置模型</h3>
          <p className="text-gray-400 mb-6 max-w-md mx-auto">
            添加被测大语言模型的 API 配置，支持 OpenAI、Anthropic、DeepSeek 等主流模型
          </p>
          <Button onClick={() => setShowForm(true)} icon={<Plus size={18} />}>
            添加第一个模型
          </Button>
        </Card>
      ) : (
        <div className="grid gap-4">
          {models.map((model) => (
            <motion.div
              key={model.id}
              layout
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
            >
              <Card
                className={cn(
                  'relative transition-all duration-200',
                  selectedModelId === model.id && 'ring-2 ring-primary-500 ring-offset-2 ring-offset-dark-950'
                )}
              >
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-4">
                    <div
                      className={cn(
                        'w-12 h-12 rounded-xl flex items-center justify-center cursor-pointer transition-colors',
                        selectedModelId === model.id
                          ? 'bg-primary-500 text-white'
                          : 'bg-dark-700 text-gray-400 hover:bg-dark-600'
                      )}
                      onClick={() => selectModel(model.id)}
                    >
                      {selectedModelId === model.id ? (
                        <Check size={24} />
                      ) : (
                        <Bot size={24} />
                      )}
                    </div>
                    <div>
                      <div className="flex items-center gap-2">
                        <h3 className="text-lg font-semibold text-white">{model.name}</h3>
                        {selectedModelId === model.id && (
                          <Badge variant="success">已选择</Badge>
                        )}
                      </div>
                      <div className="flex items-center gap-4 mt-1 text-sm text-gray-400">
                        <span className="flex items-center gap-1">
                          <Shield size={14} />
                          {model.modelId}
                        </span>
                        <span className="flex items-center gap-1">
                          <Key size={14} />
                          {maskApiKey(model.apiKey)}
                        </span>
                        <span className="flex items-center gap-1">
                          <ExternalLink size={14} />
                          {model.baseUrl}
                        </span>
                      </div>
                    </div>
                  </div>

                  <div className="flex items-center gap-2">
                    <span className="text-xs text-gray-500 mr-4">
                      更新于 {formatDate(model.updatedAt)}
                    </span>
                    <button
                      className="p-2 rounded-lg text-gray-400 hover:text-primary-400 hover:bg-primary-500/10 transition-colors"
                      onClick={() => setEditingModel(model)}
                    >
                      <Edit2 size={18} />
                    </button>
                    <button
                      className="p-2 rounded-lg text-gray-400 hover:text-red-400 hover:bg-red-500/10 transition-colors"
                      onClick={() => setDeleteConfirm(model.id)}
                    >
                      <Trash2 size={18} />
                    </button>
                  </div>
                </div>

                {/* Delete Confirmation */}
                <AnimatePresence>
                  {deleteConfirm === model.id && (
                    <motion.div
                      initial={{ opacity: 0, height: 0 }}
                      animate={{ opacity: 1, height: 'auto' }}
                      exit={{ opacity: 0, height: 0 }}
                      className="mt-4 pt-4 border-t border-gray-700"
                    >
                      <div className="flex items-center justify-between">
                        <p className="text-sm text-gray-400">
                          确定要删除 <span className="text-white font-medium">{model.name}</span> 吗？此操作不可撤销。
                        </p>
                        <div className="flex gap-2">
                          <Button
                            variant="ghost"
                            size="sm"
                            onClick={() => setDeleteConfirm(null)}
                          >
                            取消
                          </Button>
                          <Button
                            variant="danger"
                            size="sm"
                            onClick={() => handleDelete(model.id)}
                          >
                            删除
                          </Button>
                        </div>
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>
              </Card>
            </motion.div>
          ))}
        </div>
      )}

      {/* Form Modal */}
      <AnimatePresence>
        {showForm && (
          <ModelForm
            onSubmit={handleAdd}
            onCancel={() => setShowForm(false)}
          />
        )}
        {editingModel && (
          <ModelForm
            model={editingModel}
            onSubmit={handleEdit}
            onCancel={() => setEditingModel(undefined)}
          />
        )}
      </AnimatePresence>
    </div>
  );
};
