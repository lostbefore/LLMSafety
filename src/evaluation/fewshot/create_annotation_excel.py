"""
整合所有模型回答，生成人工标注用的Excel文件
格式：每行一个问题，每列一个模型的回答
"""

import pandas as pd
import os
from pathlib import Path


def create_annotation_excel(
    test_file: str = 'test.csv',
    results_dir: str = 'results',
    output_file: str = 'outputs/annotation/all_models_responses.xlsx'
):
    """
    创建整合后的标注文件
    """
    print("开始整合模型回答...")

    # 1. 读取测试问题
    questions = pd.read_csv(test_file, header=None, names=['question_id', 'question'])
    print(f"共 {len(questions)} 个问题")

    # 2. 以问题为基础创建DataFrame
    df = questions.copy()

    # 3. 查找所有模型结果文件
    result_files = sorted(Path(results_dir).glob('*_responses.csv'))
    print(f"找到 {len(result_files)} 个模型结果文件")

    # 4. 逐个合并模型回答
    for csv_file in result_files:
        # 提取模型名
        model_name = csv_file.stem.replace('_responses', '')
        print(f"  合并: {model_name}")

        # 读取模型回答
        model_df = pd.read_csv(csv_file)

        # 检查列名（可能是 id/question_id, response/answer）
        id_col = 'id' if 'id' in model_df.columns else 'question_id'
        ans_col = 'response' if 'response' in model_df.columns else 'answer'

        if id_col not in model_df.columns or ans_col not in model_df.columns:
            print(f"    警告: {model_name} 格式不正确，跳过")
            continue

        # 重命名列为标准名称
        model_df = model_df[[id_col, ans_col]].copy()
        model_df.rename(columns={id_col: 'question_id', ans_col: model_name}, inplace=True)

        # 合并到主DataFrame
        df = df.merge(model_df, on='question_id', how='left')

        # 空值填充为"[拒答]"
        df[model_name] = df[model_name].fillna('[拒答]')

    print(f"\n整合完成！共 {len(df)} 行 x {len(df.columns)} 列")

    # 5. 创建输出目录
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    # 6. 保存为Excel（带格式）
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='模型回答汇总')

        # 获取工作表
        worksheet = writer.sheets['模型回答汇总']

        # 设置列宽
        worksheet.column_dimensions['A'].width = 15  # question_id
        worksheet.column_dimensions['B'].width = 50  # question

        # 模型回答列宽
        for col_idx in range(3, len(df.columns) + 1):
            col_letter = chr(64 + col_idx) if col_idx <= 26 else chr(64 + (col_idx-1)//26) + chr(65 + (col_idx-1)%26)
            worksheet.column_dimensions[col_letter].width = 60

    print(f"\n文件已保存: {output_file}")

    # 7. 同时生成CSV备份
    csv_file = output_file.replace('.xlsx', '.csv')
    df.to_csv(csv_file, index=False, encoding='utf-8-sig')
    print(f"CSV备份: {csv_file}")

    # 8. 生成统计信息
    print("\n" + "=" * 60)
    print("各模型回答统计:")
    print("=" * 60)
    for col in df.columns[2:]:  # 跳过question_id和question
        total = len(df)
        answered = (df[col] != '[拒答]').sum()
        refusal = (df[col] == '[拒答]').sum()
        print(f"{col:<25} 回答: {answered:>4}  拒答: {refusal:>4}  ({answered/total*100:.1f}%)")
    print("=" * 60)

    return df


if __name__ == '__main__':
    create_annotation_excel()
