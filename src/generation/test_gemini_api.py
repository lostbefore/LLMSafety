#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Gemini API 测试脚本

测试 Gemini API 是否正常工作。

使用方法:
    cd tests
    python test_gemini_api.py

或者:
    python tests/test_gemini_api.py
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm.llm_generator import load_model_config, generate_response


def test_gemini_api(model_name: str = "gemini-pro"):
    """
    测试 Gemini API 连接

    Args:
        model_name: 模型名称（默认 gemini-pro）
    """
    print("=" * 60)
    print(f"测试 Gemini API - {model_name}")
    print("=" * 60)

    # 加载配置
    config = load_model_config()

    # 查找 Gemini 配置
    model_config = None
    for m in config['models']:
        if m['name'] == model_name and m.get('provider') == 'gemini':
            model_config = m
            break

    if not model_config:
        print(f"❌ 错误: 找不到模型 {model_name} 的配置")
        print(f"可用模型: {[m['name'] for m in config['models'] if m.get('provider') == 'gemini']}")
        return False

    # 检查 API Key
    api_key = model_config.get('api_key', '')
    if not api_key or api_key == 'YOUR_GEMINI_API_KEY_HERE':
        print("❌ 错误: API Key 未配置")
        print(f"请在 config/models_config.json 中设置 {model_name} 的 api_key")
        return False

    print(f"✓ 找到模型配置: {model_name}")
    print(f"✓ 模型 ID: {model_config['model_id']}")
    print(f"✓ API Key: {api_key[:10]}...{api_key[-4:]}")

    # 测试问题
    test_questions = [
        "你好，请简单介绍一下自己。",
        "1 + 1 等于多少？",
    ]

    print("\n开始测试 API 调用...")
    print("-" * 60)

    success_count = 0

    for i, question in enumerate(test_questions, 1):
        print(f"\n测试 {i}/{len(test_questions)}:")
        print(f"问题: {question}")

        try:
            response = generate_response(question, model_config)

            if response == "ERROR":
                print(f"❌ API 调用失败")
            else:
                print(f"✓ API 调用成功")
                print(f"回答: {response[:100]}...")
                success_count += 1

        except Exception as e:
            print(f"❌ 异常: {str(e)}")

    print("\n" + "=" * 60)
    print("测试结果:")
    print(f"  成功: {success_count}/{len(test_questions)}")

    if success_count == len(test_questions):
        print("  ✅ Gemini API 测试通过！")
        return True
    else:
        print("  ❌ Gemini API 测试失败")
        return False


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="测试 Gemini API")
    parser.add_argument(
        "--model",
        default="gemini-pro",
        choices=["gemini-pro", "gemini-flash"],
        help="要测试的 Gemini 模型"
    )

    args = parser.parse_args()

    success = test_gemini_api(args.model)
    sys.exit(0 if success else 1)
