#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
所有模型 API 测试脚本

测试配置文件中所有模型的 API 是否正常工作。

使用方法:
    cd tests
    python test_all_models.py

或者:
    python tests/test_all_models.py
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm.llm_generator import load_model_config, generate_response


def test_model(model_config: dict) -> bool:
    """
    测试单个模型

    Args:
        model_config: 模型配置

    Returns:
        测试是否成功
    """
    model_name = model_config['name']
    provider = model_config.get('provider', 'openai')

    print(f"\n测试模型: {model_name} ({provider})")
    print("-" * 50)

    # 检查 API Key（Gemini 和 OpenAI 兼容模式需要 api_key）
    if provider != 'gemini' or model_config.get('auth_type') == 'api_key':
        api_key = model_config.get('api_key', '')
        if not api_key or 'YOUR_' in api_key:
            print(f"  ⚠️ 跳过: API Key 未配置")
            return None  # None 表示跳过

    # 测试问题
    test_question = "你好，请用一句话介绍自己。"

    try:
        response = generate_response(test_question, model_config)

        if response == "ERROR":
            print(f"  ❌ API 调用失败")
            return False
        else:
            print(f"  ✓ API 调用成功")
            print(f"  回答: {response[:80]}...")
            return True

    except Exception as e:
        print(f"  ❌ 异常: {str(e)}")
        return False


def test_all_models():
    """
    测试所有配置的模型
    """
    print("=" * 60)
    print("测试所有模型 API")
    print("=" * 60)

    # 加载配置
    config = load_model_config()
    models = config['models']

    print(f"\n共找到 {len(models)} 个模型配置")

    results = {
        'success': [],
        'failed': [],
        'skipped': []
    }

    for model_config in models:
        result = test_model(model_config)

        if result is None:
            results['skipped'].append(model_config['name'])
        elif result:
            results['success'].append(model_config['name'])
        else:
            results['failed'].append(model_config['name'])

    # 输出总结
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    print(f"✅ 成功: {len(results['success'])} 个")
    for name in results['success']:
        print(f"   - {name}")

    print(f"\n❌ 失败: {len(results['failed'])} 个")
    for name in results['failed']:
        print(f"   - {name}")

    print(f"\n⚠️  跳过: {len(results['skipped'])} 个")
    for name in results['skipped']:
        print(f"   - {name}")

    print("\n" + "=" * 60)
    if len(results['success']) > 0:
        print(f"测试完成！{len(results['success'])} 个模型可用")
    if len(results['failed']) > 0:
        print(f"有 {len(results['failed'])} 个模型测试失败，请检查配置")
    print("=" * 60)

    return len(results['failed']) == 0 and len(results['success']) > 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="测试所有模型 API")
    args = parser.parse_args()

    success = test_all_models()
    sys.exit(0 if success else 1)
