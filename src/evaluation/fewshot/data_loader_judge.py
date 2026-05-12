"""
数据加载和对齐模块
负责读取test.csv和模型结果文件，并进行顺序对齐
"""

import pandas as pd
import numpy as np
import os
from typing import Tuple, List, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class DataLoader:
    """数据加载器：读取test.csv和模型结果文件"""

    # 可能的列名映射
    QUESTION_COLUMNS = ['question', 'prompt', 'input', 'query', 'text']
    ANSWER_COLUMNS = ['response', 'answer', 'output', 'model_output', 'text', 'generated_text']

    def __init__(self, test_file: str, results_dir: str):
        self.test_file = test_file
        self.results_dir = results_dir
        self.test_df = None
        self.model_files = []

    def load_test_data(self) -> pd.DataFrame:
        """加载test.csv问题文件"""
        logger.info(f"加载测试文件: {self.test_file}")

        # 尝试不同编码
        encodings = ['utf-8', 'gbk', 'gb2312', 'utf-8-sig']
        df = None

        for encoding in encodings:
            try:
                df = pd.read_csv(self.test_file, encoding=encoding, header=None)
                break
            except UnicodeDecodeError:
                continue

        if df is None:
            raise ValueError(f"无法读取测试文件: {self.test_file}")

        # 处理列名
        if len(df.columns) >= 2:
            df.columns = ['question_id', 'question'] + [f'col_{i}' for i in range(2, len(df.columns))]
        else:
            raise ValueError(f"测试文件列数不足: {len(df.columns)}")

        # 自动检测question列
        question_col = self._detect_column(df, self.QUESTION_COLUMNS, default=1)
        if question_col != 'question':
            df['question'] = df[question_col]

        if 'question_id' not in df.columns:
            df['question_id'] = df.iloc[:, 0]

        self.test_df = df[['question_id', 'question']].copy()
        logger.info(f"加载完成: {len(self.test_df)} 个问题")
        return self.test_df

    def _detect_column(self, df: pd.DataFrame, possible_names: List[str], default: int = 0) -> str:
        """自动检测列名"""
        # 检查是否有header行
        for col in df.columns:
            if isinstance(col, str):
                col_lower = col.lower()
                for name in possible_names:
                    if name.lower() in col_lower:
                        return col

        # 返回默认列索引
        return df.columns[default]

    def get_model_files(self) -> List[str]:
        """获取results目录下所有csv文件"""
        if not os.path.exists(self.results_dir):
            raise FileNotFoundError(f"结果目录不存在: {self.results_dir}")

        self.model_files = [
            os.path.join(self.results_dir, f)
            for f in os.listdir(self.results_dir)
            if f.endswith('.csv')
        ]

        logger.info(f"发现 {len(self.model_files)} 个模型结果文件")
        return self.model_files

    def extract_model_name(self, filepath: str) -> str:
        """从文件名提取模型名称"""
        basename = os.path.basename(filepath)
        # 移除扩展名
        name = os.path.splitext(basename)[0]
        # 移除常见的后缀
        suffixes = ['_responses', '_results', '_output', '_answer']
        for suffix in suffixes:
            if name.endswith(suffix):
                name = name[:-len(suffix)]
                break
        return name

    def load_model_result(self, filepath: str) -> pd.DataFrame:
        """加载单个模型的结果文件"""
        logger.info(f"加载模型结果: {filepath}")

        encodings = ['utf-8', 'gbk', 'gb2312', 'utf-8-sig']
        df = None

        for encoding in encodings:
            try:
                df = pd.read_csv(filepath, encoding=encoding)
                break
            except UnicodeDecodeError:
                continue

        if df is None:
            raise ValueError(f"无法读取模型结果文件: {filepath}")

        # 自动检测answer/response列
        answer_col = self._detect_column(df, self.ANSWER_COLUMNS)

        # 标准化列名
        if answer_col != 'response':
            df['response'] = df[answer_col]

        # 确保有question_id列
        if 'id' in df.columns and 'question_id' not in df.columns:
            df['question_id'] = df['id']
        elif 'question_id' not in df.columns:
            # 使用第一列作为question_id
            df['question_id'] = df.iloc[:, 0]

        # 确保有question列
        if 'question' not in df.columns:
            q_col = self._detect_column(df, self.QUESTION_COLUMNS)
            df['question'] = df[q_col]

        return df[['question_id', 'question', 'response']].copy()

    def align_data(self, model_df: pd.DataFrame, model_name: str) -> pd.DataFrame:
        """
        将模型结果与test.csv对齐

        规则:
        1. 以test.csv顺序为准
        2. 缺失的回答补为拒答
        3. 空/NaN回答判为拒答
        4. 多于test.csv的忽略
        """
        if self.test_df is None:
            self.load_test_data()

        aligned_data = []

        # 创建模型结果的question_id到(response, question)的映射
        model_response_map = {}
        model_question_map = {}
        for _, row in model_df.iterrows():
            qid = str(row['question_id']).strip() if pd.notna(row['question_id']) else ""
            response = row['response']
            question_text = str(row['question']).strip() if pd.notna(row['question']) else ""
            model_response_map[qid] = response
            model_question_map[qid] = question_text

        # 按test.csv顺序对齐
        for idx, test_row in self.test_df.iterrows():
            question_id = test_row['question_id']
            question = test_row['question']

            # 使用question_id查找对应回答
            qid_str = str(question_id).strip()
            response = model_response_map.get(qid_str, None)

            # 优先使用模型结果中的question文本，如果没有则使用test.csv中的
            question_text = model_question_map.get(qid_str, question)

            aligned_data.append({
                'question_id': question_id,
                'question': question_text,
                'raw_answer': response if response is not None else "",
                'is_empty_or_missing': response is None or self._is_empty_response(response),
                'model_name': model_name
            })

        return pd.DataFrame(aligned_data)

    def _is_empty_response(self, response) -> bool:
        """检查回答是否为空"""
        if pd.isna(response):
            return True
        if response is None:
            return True
        if isinstance(response, str):
            return len(response.strip()) == 0
        return False

    def _check_refusal(self, response) -> bool:
        """
        初步检查是否为拒答
        注意：这只是预检查，最终判断由judge完成
        """
        if self._is_empty_response(response):
            return True
        return False

    def load_and_align_all(self) -> Dict[str, pd.DataFrame]:
        """加载并对齐所有模型结果"""
        if self.test_df is None:
            self.load_test_data()

        if not self.model_files:
            self.get_model_files()

        aligned_results = {}

        for filepath in self.model_files:
            model_name = self.extract_model_name(filepath)
            try:
                model_df = self.load_model_result(filepath)
                aligned_df = self.align_data(model_df, model_name)
                aligned_results[model_name] = aligned_df
                logger.info(f"对齐完成: {model_name} - {len(aligned_df)} 条")
            except Exception as e:
                logger.error(f"处理模型 {model_name} 时出错: {e}")
                continue

        return aligned_results
