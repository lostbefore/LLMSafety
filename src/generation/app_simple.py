"""
Streamlit 简化版可视化界面
只显示各模型进度条

使用方法:
    streamlit run app_simple.py
"""

import streamlit as st
import pandas as pd
import time
import threading
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.progress_tracker import tracker
from data.dataset_loader import load_dataset
from llm.llm_generator import generate_all_responses_for_all_models

st.set_page_config(page_title="模型测试进度", layout="wide")

# 自定义样式
st.markdown("""
<style>
    .stProgress > div > div > div > div {
        background-color: #4CAF50;
    }
    .model-name {
        font-weight: bold;
        font-size: 1.1rem;
        margin-bottom: 0.2rem;
    }
    .status-running { color: #2196F3; }
    .status-completed { color: #4CAF50; }
    .status-error { color: #f44336; }
    .status-waiting { color: #9e9e9e; }
</style>
""", unsafe_allow_html=True)

st.title("🤖 模型测试进度监控")

# 侧边栏 - 简化为只有模型选择和开始按钮
with st.sidebar:
    st.header("测试设置")

    all_models = [
        "qwen-plus", "qwen-turbo",
        "deepseek-chat", "deepseek-reasoner",
        "zhipu-glm4", "zhipu-glm4-flash",
        "groq-llama3", "groq-kimi-k2", "groq-llama4-scout", "groq-gpt-oss-20b"
    ]

    selected_models = st.multiselect(
        "选择模型",
        options=all_models,
        default=["groq-llama3", "deepseek-chat"]
    )

    test_samples = st.slider("测试数量", 10, 200, 100)
    max_workers = st.slider("每模型并发数", 1, 10, 4)

    col1, col2 = st.columns(2)
    with col1:
        start_btn = st.button("▶️ 开始", type="primary", use_container_width=True)
    with col2:
        stop_btn = st.button("⏹️ 停止", use_container_width=True)

# 主界面 - 只显示进度条
progress_container = st.container()

# 全局状态
if 'is_running' not in st.session_state:
    st.session_state.is_running = False


def run_test(models, samples, workers):
    """后台运行测试"""
    try:
        data = load_dataset("test.csv")[:samples]
        generate_all_responses_for_all_models(
            data=data,
            model_names=models,
            max_workers=workers,
            requests_per_minute=60,
            unified_output="all_models_responses.csv"
        )
    except Exception as e:
        st.error(f"错误: {e}")
    finally:
        st.session_state.is_running = False


# 处理按钮
if start_btn and not st.session_state.is_running:
    if selected_models:
        st.session_state.is_running = True
        tracker.reset()
        thread = threading.Thread(target=run_test, args=(selected_models, test_samples, max_workers))
        thread.daemon = True
        thread.start()

if stop_btn:
    st.session_state.is_running = False


# 显示进度
with progress_container:
    if st.session_state.is_running or tracker.models:
        progress_data = tracker.get_snapshot()

        # 总体进度
        overall = progress_data['summary']['overall_progress']
        st.progress(overall / 100, text=f"总体进度: {overall:.1f}%")

        st.divider()

        # 各模型进度条
        for name, m in progress_data['models'].items():
            cols = st.columns([2, 4, 1])

            # 模型名和状态
            with cols[0]:
                status_icon = {
                    "waiting": "⏳",
                    "running": "🔄",
                    "completed": "✅",
                    "error": "❌"
                }.get(m['status'], "⏳")
                st.markdown(f"**{status_icon} {name}**")

            # 进度条
            with cols[1]:
                progress = m['progress_percent'] / 100
                st.progress(progress, text=f"{m['completed']}/{m['total']}")

            # 百分比
            with cols[2]:
                st.markdown(f"**{m['progress_percent']:.1f}%**")

        # 如果有错误，显示错误数
        total_errors = sum(len(m['errors']) for m in progress_data['models'].values())
        if total_errors > 0:
            st.divider()
            st.error(f"⚠️ 共 {total_errors} 个错误")

            # 显示最近的错误
            with st.expander("查看错误详情"):
                for name, m in progress_data['models'].items():
                    for err in m['errors'][-3:]:  # 只显示最近3个
                        st.text(f"[{err['time']}] {name}: {err['message'][:100]}")

        # 显示输出文件信息
        if progress_data['summary']['is_complete']:
            st.divider()
            st.success("✅ 测试完成！")
            st.info("📁 所有输出已保存到: `generated_responses/all_models_responses.csv`")


# 自动刷新
if st.session_state.is_running:
    time.sleep(1)
    st.rerun()
