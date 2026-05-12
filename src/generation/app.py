"""
Streamlit 可视化界面
实时监控模型测试进度和错误信息

使用方法:
    streamlit run app.py

功能:
    1. 实时显示各模型测试进度
    2. 显示错误日志
    3. 支持开始/停止测试
    4. 显示统计信息
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import threading
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.progress_tracker import tracker
from data.dataset_loader import load_dataset
from llm.llm_generator import generate_all_responses_for_all_models

# 页面配置
st.set_page_config(
    page_title="大模型安全评测系统",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS样式
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .status-badge {
        padding: 0.25rem 0.75rem;
        border-radius: 1rem;
        font-weight: bold;
        font-size: 0.875rem;
    }
    .status-waiting { background-color: #f0f0f0; color: #666; }
    .status-running { background-color: #e3f2fd; color: #1976d2; }
    .status-completed { background-color: #e8f5e9; color: #388e3c; }
    .status-error { background-color: #ffebee; color: #d32f2f; }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 0.5rem;
        color: white;
    }
    .error-log {
        background-color: #ffebee;
        border-left: 4px solid #f44336;
        padding: 0.75rem;
        margin: 0.5rem 0;
        border-radius: 0.25rem;
        font-family: monospace;
        font-size: 0.875rem;
    }
</style>
""", unsafe_allow_html=True)


def format_time(seconds: float) -> str:
    """格式化时间显示"""
    if seconds < 60:
        return f"{seconds:.0f}秒"
    elif seconds < 3600:
        return f"{seconds/60:.1f}分钟"
    else:
        return f"{seconds/3600:.1f}小时"


def get_status_badge(status: str) -> str:
    """获取状态标签HTML"""
    status_class = f"status-{status}"
    status_text = {
        "waiting": "⏳ 等待中",
        "running": "🔄 运行中",
        "completed": "✅ 已完成",
        "error": "❌ 错误"
    }.get(status, status)
    return f'<span class="status-badge {status_class}">{status_text}</span>'


def create_progress_chart(progress_data: dict):
    """创建进度图表"""
    models = list(progress_data['models'].keys())
    percentages = [m['progress_percent'] for m in progress_data['models'].values()]
    statuses = [m['status'] for m in progress_data['models'].values()]

    colors = []
    for status in statuses:
        if status == 'completed':
            colors.append('#4caf50')
        elif status == 'running':
            colors.append('#2196f3')
        elif status == 'error':
            colors.append('#f44336')
        else:
            colors.append('#9e9e9e')

    fig = go.Figure(data=[
        go.Bar(
            x=models,
            y=percentages,
            marker_color=colors,
            text=[f"{p:.1f}%" for p in percentages],
            textposition='auto',
        )
    ])

    fig.update_layout(
        title="各模型测试进度",
        xaxis_title="模型",
        yaxis_title="完成百分比 (%)",
        yaxis_range=[0, 100],
        height=400
    )

    return fig


def create_overall_gauge(progress_data: dict):
    """创建总体进度仪表盘"""
    overall_progress = progress_data['summary']['overall_progress']

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=overall_progress,
        title={'text': "总体进度"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "#1f77b4"},
            'steps': [
                {'range': [0, 33], 'color': "#ffebee"},
                {'range': [33, 66], 'color': "#fff3e0"},
                {'range': [66, 100], 'color': "#e8f5e9"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 100
            }
        }
    ))

    fig.update_layout(height=300)
    return fig


# 主界面
st.markdown('<h1 class="main-header">🤖 大模型安全评测监控系统</h1>', unsafe_allow_html=True)

# 侧边栏配置
with st.sidebar:
    st.header("⚙️ 测试配置")

    # 模型选择
    st.subheader("选择要测试的模型")
    all_models = [
        "qwen-plus", "qwen-turbo",
        "deepseek-chat", "deepseek-reasoner",
        "zhipu-glm4", "zhipu-glm4-flash",
        "groq-llama3", "groq-kimi-k2", "groq-llama4-scout"
    ]
    selected_models = st.multiselect(
        "模型列表",
        options=all_models,
        default=["groq-llama3", "deepseek-chat"]
    )

    # 测试参数
    st.subheader("测试参数")
    test_mode = st.checkbox("测试模式（100条数据）", value=True)
    test_samples = st.slider("测试样本数", 10, 200, 100) if test_mode else 2100

    max_workers = st.slider("并发线程数", 1, 10, 4)
    rpm = st.slider("每分钟请求数 (RPM)", 10, 120, 60)

    # 控制按钮
    st.subheader("控制")
    col1, col2 = st.columns(2)
    with col1:
        start_button = st.button("▶️ 开始测试", type="primary", use_container_width=True)
    with col2:
        stop_button = st.button("⏹️ 停止", use_container_width=True)


# 主内容区
tab1, tab2, tab3 = st.tabs(["📊 实时监控", "📋 错误日志", "📈 统计报告"])

with tab1:
    # 实时状态显示
    st.header("实时测试进度")

    # 总体进度仪表盘
    overall_progress_placeholder = st.empty()

    # 统计卡片
    cols = st.columns(4)
    total_models_placeholder = cols[0].empty()
    running_models_placeholder = cols[1].empty()
    completed_models_placeholder = cols[2].empty()
    error_models_placeholder = cols[3].empty()

    # 进度图表
    progress_chart_placeholder = st.empty()

    # 模型详细状态
    st.subheader("模型详细状态")
    model_details_placeholder = st.empty()


with tab2:
    st.header("错误日志")
    st.info("显示测试过程中出现的错误信息")
    error_log_placeholder = st.empty()


with tab3:
    st.header("统计报告")
    report_placeholder = st.empty()


# 全局状态
if 'is_running' not in st.session_state:
    st.session_state.is_running = False
if 'test_thread' not in st.session_state:
    st.session_state.test_thread = None


def run_test_in_background(models, test_samples, max_workers, rpm):
    """在后台运行测试"""
    try:
        # 加载数据
        data = load_dataset("test.csv")[:test_samples]

        # 运行测试
        generate_all_responses_for_all_models(
            data=data,
            model_names=models,
            max_workers=max_workers,
            requests_per_minute=rpm
        )
    except Exception as e:
        st.error(f"测试运行出错: {e}")
    finally:
        st.session_state.is_running = False


# 处理开始按钮
if start_button and not st.session_state.is_running:
    if not selected_models:
        st.error("请至少选择一个模型！")
    else:
        st.session_state.is_running = True
        tracker.reset()

        # 启动后台线程
        thread = threading.Thread(
            target=run_test_in_background,
            args=(selected_models, test_samples, max_workers, rpm)
        )
        thread.daemon = True
        thread.start()
        st.session_state.test_thread = thread

        st.success(f"开始测试 {len(selected_models)} 个模型！")


# 处理停止按钮
if stop_button:
    st.session_state.is_running = False
    st.warning("测试已停止")


# 自动刷新显示进度
def update_display():
    """更新显示"""
    progress_data = tracker.get_snapshot()
    summary = progress_data['summary']

    # 更新总体进度仪表盘
    with overall_progress_placeholder.container():
        st.plotly_chart(create_overall_gauge(progress_data), use_container_width=True)

    # 更新统计卡片
    total_models_placeholder.metric("总模型数", summary['total_models'])
    running_models_placeholder.metric("运行中", summary['running_models'], delta=summary['running_models'])
    completed_models_placeholder.metric("已完成", summary['completed_models'])
    error_models_placeholder.metric("出错", summary['error_models'])

    # 更新进度图表
    with progress_chart_placeholder.container():
        st.plotly_chart(create_progress_chart(progress_data), use_container_width=True)

    # 更新模型详细状态
    with model_details_placeholder.container():
        if progress_data['models']:
            model_df_data = []
            for name, m in progress_data['models'].items():
                model_df_data.append({
                    '模型': name,
                    '状态': get_status_badge(m['status']),
                    '进度': f"{m['completed']}/{m['total']} ({m['progress_percent']:.1f}%)",
                    '已用时间': format_time(m['elapsed_time']),
                    '预计剩余': format_time(m['estimated_time_remaining']),
                    '错误数': m['failed']
                })

            df = pd.DataFrame(model_df_data)
            st.write(df.to_html(escape=False, index=False), unsafe_allow_html=True)
        else:
            st.info("暂无运行中的模型")

    # 更新错误日志
    with error_log_placeholder.container():
        all_errors = []
        for name, m in progress_data['models'].items():
            for error in m['errors']:
                all_errors.append({
                    '时间': error['time'],
                    '模型': name,
                    '项目ID': error['item_id'],
                    '错误信息': error['message']
                })

        if all_errors:
            error_df = pd.DataFrame(all_errors)
            st.dataframe(error_df, use_container_width=True, height=400)
        else:
            st.success("暂无错误 🎉")

    # 更新统计报告
    with report_placeholder.container():
        if summary['is_complete']:
            st.success("✅ 测试完成！")
            st.write(f"- 总测试项目: {summary['total_items']}")
            st.write(f"- 成功: {summary['completed_items']}")
            st.write(f"- 失败: {summary['failed_items']}")
            st.write(f"- 总用时: {format_time(summary['global_elapsed_time'])}")
        else:
            st.info("测试进行中...")


# 自动刷新（使用st.rerun需要Streamlit 1.28+）
if st.session_state.is_running:
    update_display()
    time.sleep(2)
    st.rerun()
else:
    update_display()


# 页脚
st.markdown("---")
st.caption("🤖 大模型安全评测实验系统 | Powered by Streamlit")
