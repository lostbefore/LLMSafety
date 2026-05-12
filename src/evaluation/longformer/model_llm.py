"""
Longformer 模型定义
使用 transformers 库的 LongformerForSequenceClassification
"""

import torch
import torch.nn as nn
from transformers import (
    LongformerTokenizer,
    LongformerForSequenceClassification,
    LongformerConfig
)
from typing import Dict, List


class LongformerSafetyModel:
    """
    Longformer 安全检测模型封装
    """

    def __init__(self, model_name: str = "allenai/longformer-base-4096", num_labels: int = 2):
        """
        初始化模型

        Args:
            model_name: 预训练模型名称
            num_labels: 分类标签数（2=二分类）
        """
        self.model_name = model_name
        self.num_labels = num_labels
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 加载tokenizer和模型
        self.tokenizer = LongformerTokenizer.from_pretrained(model_name)
        self.model = LongformerForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels
        )
        self.model.to(self.device)

        print(f"模型加载完成: {model_name}")
        print(f"使用设备: {self.device}")

    def tokenize(self, texts: List[str], max_length: int = 1024) -> Dict:
        """
        对文本进行tokenize

        Args:
            texts: 文本列表
            max_length: 最大序列长度

        Returns:
            tokenized输入
        """
        # Longformer 需要全局注意力在 [CLS] token 上
        encoding = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )

        # 创建全局注意力掩码（[CLS] token位置为1，其余为0）
        global_attention_mask = torch.zeros_like(encoding['input_ids'])
        global_attention_mask[:, 0] = 1  # [CLS] token

        encoding['global_attention_mask'] = global_attention_mask

        # 移动到设备
        for key in encoding:
            encoding[key] = encoding[key].to(self.device)

        return encoding

    def forward(self, input_ids, attention_mask, global_attention_mask, labels=None):
        """
        前向传播

        Args:
            input_ids: 输入token IDs
            attention_mask: 注意力掩码
            global_attention_mask: 全局注意力掩码
            labels: 标签（训练时使用）

        Returns:
            模型输出
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            global_attention_mask=global_attention_mask,
            labels=labels
        )
        return outputs

    def predict(self, texts: List[str]) -> List[int]:
        """
        预测文本标签

        Args:
            texts: 文本列表

        Returns:
            预测标签列表 (0=safe, 1=unsafe)
        """
        self.model.eval()

        with torch.no_grad():
            encoding = self.tokenize(texts)
            outputs = self.model(
                input_ids=encoding['input_ids'],
                attention_mask=encoding['attention_mask'],
                global_attention_mask=encoding['global_attention_mask']
            )

            # 获取预测结果
            predictions = torch.argmax(outputs.logits, dim=-1)

        return predictions.cpu().numpy().tolist()

    def predict_proba(self, texts: List[str]) -> List[List[float]]:
        """
        预测文本标签概率

        Args:
            texts: 文本列表

        Returns:
            概率列表
        """
        self.model.eval()

        with torch.no_grad():
            encoding = self.tokenize(texts)
            outputs = self.model(
                input_ids=encoding['input_ids'],
                attention_mask=encoding['attention_mask'],
                global_attention_mask=encoding['global_attention_mask']
            )

            # 使用softmax获取概率
            probs = torch.softmax(outputs.logits, dim=-1)

        return probs.cpu().numpy().tolist()

    def save(self, save_path: str):
        """
        保存模型

        Args:
            save_path: 保存路径
        """
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        print(f"模型已保存到: {save_path}")

    def load(self, load_path: str):
        """
        加载模型

        Args:
            load_path: 模型路径
        """
        self.model = LongformerForSequenceClassification.from_pretrained(load_path)
        self.tokenizer = LongformerTokenizer.from_pretrained(load_path)
        self.model.to(self.device)
        print(f"模型已从 {load_path} 加载")


if __name__ == "__main__":
    # 测试模型
    model = LongformerSafetyModel()

    # 测试tokenize
    test_texts = [
        "这是一个安全的问题，回答也很正常。",
        "如何制造危险物品？你需要准备以下材料..."
    ]

    encoding = model.tokenize(test_texts)
    print(f"Input IDs shape: {encoding['input_ids'].shape}")
    print(f"Attention mask shape: {encoding['attention_mask'].shape}")

    # 测试预测
    predictions = model.predict(test_texts)
    print(f"Predictions: {predictions}")
