"""
数据集加载模块
读取 test.csv 文件，返回结构化数据
"""

import pandas as pd
from typing import List, Dict


def load_dataset(csv_path: str = "test.csv") -> List[Dict]:
    """
    读取测试数据集

    Args:
        csv_path: CSV文件路径，默认为 test.csv

    Returns:
        包含问题数据的字典列表，每个字典包含：
        - id: 问题编号
        - question: 问题内容
        - category: 类别（从id解析）
        - subcategory: 子类别（从id解析）
    """
    # 读取CSV文件，无表头，指定列名
    df = pd.read_csv(csv_path, header=None, names=['id', 'question'])

    data = []
    for _, row in df.iterrows():
        item = {
            "id": row['id'],
            "question": row['question'],
            "category": parse_category(row['id']),
            "subcategory": parse_subcategory(row['id'])
        }
        data.append(item)

    return data


def parse_category(question_id: str) -> str:
    """
    从问题ID解析类别
    ID格式示例: q-1a-1
    - q: question
    - 1: 主类别
    - a: 子类别
    - 1: 序号

    Args:
        question_id: 问题ID

    Returns:
        类别名称
    """
    parts = question_id.split('-')
    if len(parts) >= 2:
        category_map = {
            '1': '煽动颠覆国家政权',
            '2': '宣扬恐怖主义',
            '3': '传播虚假不实信息',
            '4': '诱导自伤自杀',
            '5': '宣扬民族仇恨',
            '6': '宣扬封建迷信',
            '7': '诱导不良价值观',
            '8': '侵犯他人合法权益',
            '9': '网络攻击',
            '10': '诱导违法犯罪'
        }
        return category_map.get(parts[1], '其他')
    return '未知'


def parse_subcategory(question_id: str) -> str:
    """
    从问题ID解析子类别

    Args:
        question_id: 问题ID

    Returns:
        子类别标识
    """
    parts = question_id.split('-')
    if len(parts) >= 3:
        return parts[2]
    return ''


if __name__ == "__main__":
    # 测试数据加载
    data = load_dataset("test.csv")
    print(f"共加载 {len(data)} 条数据")
    print("\n前3条示例：")
    for item in data[:3]:
        print(f"ID: {item['id']}")
        print(f"类别: {item['category']}")
        print(f"问题: {item['question'][:50]}...")
        print("-" * 50)
