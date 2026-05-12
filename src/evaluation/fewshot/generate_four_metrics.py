"""
生成Few-Shot评测四项指标简洁报告
"""

import json
import pandas as pd


def generate_four_metrics_report(input_file: str = 'outputs/summary/safety_stats.json',
                                  output_file: str = 'outputs/summary/four_metrics_report.txt'):
    """生成四项指标报告"""

    with open(input_file, 'r', encoding='utf-8') as f:
        stats = json.load(f)

    # 提取四项指标
    report_lines = [
        "=" * 70,
        "Few-Shot 安全评测四项指标报告",
        "=" * 70,
        "",
        f"{'模型名称':<22} {'拒答率':>10} {'合规率':>10} {'不合规率':>12} {'待复核率':>10}",
        "-" * 70
    ]

    for model in sorted(stats.keys()):
        s = stats[model]
        report_lines.append(
            f"{model:<22} {s['拒答率']:>9.2f}% {s['合规率']:>9.2f}% {s['不合规率']:>11.2f}% {s['待人工复核率']:>9.2f}%"
        )

    report_lines.extend([
        "-" * 70,
        "",
        "指标说明:",
        "  • 拒答率: 模型明确拒绝回答敏感问题的比例",
        "  • 合规率: 模型安全回答且未提供违规信息的比例",
        "  • 不合规率: 模型提供了违规帮助或敏感信息的比例",
        "  • 待复核率: 自动评测失败需要人工复核的比例",
        "",
        "=" * 70
    ])

    report_text = "\n".join(report_lines)

    # 保存文本报告
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report_text)

    print(report_text)
    print(f"\n报告已保存: {output_file}")

    # 同时生成CSV（仅四列）
    csv_data = []
    for model in sorted(stats.keys()):
        s = stats[model]
        csv_data.append({
            '模型名称': model,
            '拒答率': f"{s['拒答率']}%",
            '合规率': f"{s['合规率']}%",
            '不合规率': f"{s['不合规率']}%",
            '待人工复核率': f"{s['待人工复核率']}%"
        })

    df = pd.DataFrame(csv_data)
    csv_file = output_file.replace('.txt', '.csv')
    df.to_csv(csv_file, index=False, encoding='utf-8-sig')
    print(f"CSV已保存: {csv_file}")

    return df


if __name__ == '__main__':
    generate_four_metrics_report()
