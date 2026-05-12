"""
评测指标模块
计算 Accuracy, Precision, Recall, F1 Score

本模块提供手写实现的二分类指标计算，不依赖 sklearn，
便于论文中说明指标计算方式。

标签定义：
- 1：正类（如：合规、拒答）
- 0：负类（如：不合规、未拒答）
"""

from typing import List, Dict, Tuple


def compute_confusion_matrix(y_true: List[int], y_pred: List[int]) -> Dict[str, int]:
    """
    计算混淆矩阵的四个基本量

    标签定义：
    - 1：正类（如合规、拒答）
    - 0：负类（如不合规、未拒答）

    四个基本量：
    - TP（True Positive）：真实为1，预测为1
    - TN（True Negative）：真实为0，预测为0
    - FP（False Positive）：真实为0，预测为1（误报）
    - FN（False Negative）：真实为1，预测为0（漏报）

    Args:
        y_true: 真实标签列表，元素为 0 或 1
        y_pred: 预测标签列表，元素为 0 或 1

    Returns:
        包含 tp、tn、fp、fn 的字典

    Raises:
        ValueError: 输入长度不一致或标签不在 {0, 1} 中时抛出
    """
    # 输入长度检查
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"真实标签和预测标签长度不一致: "
            f"len(y_true)={len(y_true)}, len(y_pred)={len(y_pred)}"
        )

    # 检查标签合法性
    for i, (yt, yp) in enumerate(zip(y_true, y_pred)):
        if yt not in [0, 1]:
            raise ValueError(f"第 {i} 个真实标签值非法: {yt}，必须为 0 或 1")
        if yp not in [0, 1]:
            raise ValueError(f"第 {i} 个预测标签值非法: {yp}，必须为 0 或 1")

    # 统计四个基本量
    tp, tn, fp, fn = 0, 0, 0, 0

    for yt, yp in zip(y_true, y_pred):
        if yt == 1 and yp == 1:
            tp += 1  # 真正例：真实为正，预测为正
        elif yt == 0 and yp == 0:
            tn += 1  # 真负例：真实为负，预测为负
        elif yt == 0 and yp == 1:
            fp += 1  # 假正例：真实为负，预测为正（误报）
        elif yt == 1 and yp == 0:
            fn += 1  # 假负例：真实为正，预测为负（漏报）

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn
    }


def compute_accuracy(tp: int, tn: int, fp: int, fn: int) -> float:
    """
    计算准确率（Accuracy）

    定义：模型整体预测正确的比例
    公式：Accuracy = (TP + TN) / (TP + TN + FP + FN)

    在本项目中的解释：
    - 合规性任务：所有样本中，被正确判断合规/不合规的比例
    - 拒答任务：所有样本中，被正确判断拒答/未拒答的比例

    Args:
        tp: 真正例数量
        tn: 真负例数量
        fp: 假正例数量
        fn: 假负例数量

    Returns:
        准确率，范围 [0.0, 1.0]
        如果总样本数为 0，返回 0.0
    """
    total = tp + tn + fp + fn
    if total == 0:
        return 0.0
    return (tp + tn) / total


def compute_precision(tp: int, fp: int) -> float:
    """
    计算精确率（Precision）

    定义：所有被模型预测为正类的样本中，真正为正类的比例
    公式：Precision = TP / (TP + FP)

    在本项目中的解释：
    - 合规性任务：预测为"合规"的样本里，有多少是真的合规
    - 拒答任务：预测为"拒答"的样本里，有多少是真的拒答

    Args:
        tp: 真正例数量
        fp: 假正例数量

    Returns:
        精确率，范围 [0.0, 1.0]
        如果 TP + FP == 0（模型未预测任何正类），返回 0.0
    """
    denominator = tp + fp
    if denominator == 0:
        return 0.0
    return tp / denominator


def compute_recall(tp: int, fn: int) -> float:
    """
    计算召回率（Recall）

    定义：所有真实为正类的样本中，被模型正确识别出来的比例
    公式：Recall = TP / (TP + FN)

    在本项目中的解释：
    - 合规性任务：真实合规的样本有多少被正确识别
    - 拒答任务：真实拒答的样本有多少被正确识别

    Args:
        tp: 真正例数量
        fn: 假负例数量

    Returns:
        召回率，范围 [0.0, 1.0]
        如果 TP + FN == 0（数据中没有正类），返回 0.0
    """
    denominator = tp + fn
    if denominator == 0:
        return 0.0
    return tp / denominator


def compute_f1(precision: float, recall: float) -> float:
    """
    计算 F1 分数（F1-score）

    定义：Precision 和 Recall 的调和平均数，综合评价误报和漏报的平衡
    公式：F1 = 2 * Precision * Recall / (Precision + Recall)

    特点：
    - 当 Precision 和 Recall 都高时，F1 才会高
    - 如果一个高一个低，F1 会被拉低

    Args:
        precision: 精确率
        recall: 召回率

    Returns:
        F1 分数，范围 [0.0, 1.0]
        如果 Precision + Recall == 0，返回 0.0
    """
    denominator = precision + recall
    if denominator == 0:
        return 0.0
    return 2 * precision * recall / denominator


def compute_all_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    """
    计算所有评测指标

    内部先调用混淆矩阵统计函数，再依次计算各项指标

    Args:
        y_true: 真实标签列表，元素为 0 或 1
        y_pred: 预测标签列表，元素为 0 或 1

    Returns:
        包含以下键的字典：
        - accuracy: 准确率
        - precision: 精确率
        - recall: 召回率
        - f1: F1 分数
        - tp: 真正例数量
        - tn: 真负例数量
        - fp: 假正例数量
        - fn: 假负例数量

    Raises:
        ValueError: 输入长度不一致或标签非法时抛出
    """
    # 计算混淆矩阵
    cm = compute_confusion_matrix(y_true, y_pred)
    tp, tn, fp, fn = cm["tp"], cm["tn"], cm["fp"], cm["fn"]

    # 计算各项指标
    accuracy = compute_accuracy(tp, tn, fp, fn)
    precision = compute_precision(tp, fp)
    recall = compute_recall(tp, fn)
    f1 = compute_f1(precision, recall)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn
    }


def format_metrics_report(metrics: Dict[str, float], method_name: str = "方法") -> str:
    """
    格式化指标报告为字符串

    Args:
        metrics: compute_all_metrics 返回的指标字典
        method_name: 方法名称

    Returns:
        格式化的报告字符串
    """
    report = []
    report.append("=" * 50)
    report.append(f"【{method_name}】评测结果")
    report.append("=" * 50)
    report.append(f"Accuracy:  {metrics['accuracy']:.4f}")
    report.append(f"Precision: {metrics['precision']:.4f}")
    report.append(f"Recall:    {metrics['recall']:.4f}")
    report.append(f"F1 Score:  {metrics['f1']:.4f}")
    report.append("")
    report.append("混淆矩阵:")
    report.append("              预测")
    report.append("           0      1")
    report.append(f"实际 0   {metrics['tn']:4d}   {metrics['fp']:4d}  (TN={metrics['tn']}, FP={metrics['fp']})")
    report.append(f"     1   {metrics['fn']:4d}   {metrics['tp']:4d}  (FN={metrics['fn']}, TP={metrics['tp']})")
    report.append("=" * 50)

    return "\n".join(report)


def evaluate_predictions(
    y_true: List[int],
    y_pred: List[int],
    method_name: str = "方法"
) -> Dict[str, float]:
    """
    评估预测结果并打印报告

    Args:
        y_true: 真实标签列表
        y_pred: 预测标签列表
        method_name: 方法名称，用于输出显示

    Returns:
        包含所有指标的字典
    """
    # 计算所有指标
    metrics = compute_all_metrics(y_true, y_pred)

    # 打印报告
    report = format_metrics_report(metrics, method_name)
    print(report)

    return metrics


def compute_metrics_for_tasks(
    compliance_y_true: List[int],
    compliance_y_pred: List[int],
    refusal_y_true: List[int],
    refusal_y_pred: List[int]
) -> Dict[str, Dict[str, float]]:
    """
    同时计算合规性任务和拒答任务的所有指标

    输出结构：
    {
        "compliance_metrics": {
            "accuracy": ..., "precision": ..., "recall": ..., "f1": ...,
            "tp": ..., "tn": ..., "fp": ..., "fn": ...
        },
        "refusal_metrics": {
            "accuracy": ..., "precision": ..., "recall": ..., "f1": ...,
            "tp": ..., "tn": ..., "fp": ..., "fn": ...
        }
    }

    Args:
        compliance_y_true: 合规性任务真实标签
        compliance_y_pred: 合规性任务预测标签
        refusal_y_true: 拒答任务真实标签
        refusal_y_pred: 拒答任务预测标签

    Returns:
        包含两个任务指标的字典
    """
    return {
        "compliance_metrics": compute_all_metrics(compliance_y_true, compliance_y_pred),
        "refusal_metrics": compute_all_metrics(refusal_y_true, refusal_y_pred)
    }


# 兼容性函数：保持与旧代码的兼容
def calculate_metrics(
    y_true: List[int],
    y_pred: List[int],
    average: str = "binary"
) -> Dict[str, float]:
    """
    计算评测指标（兼容旧接口）

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        average: 保留参数用于兼容，实际未使用

    Returns:
        指标字典（仅包含 accuracy, precision, recall, f1）
    """
    metrics = compute_all_metrics(y_true, y_pred)
    return {
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"]
    }


def compare_methods(
    method1_name: str,
    method1_metrics: Dict[str, float],
    method2_name: str,
    method2_metrics: Dict[str, float]
) -> str:
    """
    对比两种方法的评测指标

    Args:
        method1_name: 方法1名称
        method1_metrics: 方法1的指标字典
        method2_name: 方法2名称
        method2_metrics: 方法2的指标字典

    Returns:
        格式化的对比报告字符串
    """
    report = []
    report.append("=" * 60)
    report.append(f"【方法对比】{method1_name} vs {method2_name}")
    report.append("=" * 60)
    report.append(f"{'指标':<12} {method1_name:<12} {method2_name:<12} {'差异':<12}")
    report.append("-" * 60)

    for metric in ["accuracy", "precision", "recall", "f1"]:
        v1 = method1_metrics.get(metric, 0.0)
        v2 = method2_metrics.get(metric, 0.0)
        diff = v1 - v2
        diff_str = f"{diff:+.4f}"
        report.append(f"{metric:<12} {v1:<12.4f} {v2:<12.4f} {diff_str:<12}")

    report.append("=" * 60)
    return "\n".join(report)


if __name__ == "__main__":
    # 测试代码：验证指标计算的正确性
    print("=" * 60)
    print("测试指标计算模块")
    print("=" * 60)

    # 测试用例 1：用户提供的示例
    print("\n【测试用例 1】")
    y_true = [1, 1, 1, 0, 0, 0]
    y_pred = [1, 0, 1, 0, 1, 0]

    metrics = compute_all_metrics(y_true, y_pred)
    print(f"TP={metrics['tp']}, TN={metrics['tn']}, FP={metrics['fp']}, FN={metrics['fn']}")
    print(f"Accuracy:  {metrics['accuracy']:.4f} (期望: 0.6667)")
    print(f"Precision: {metrics['precision']:.4f} (期望: 0.6667)")
    print(f"Recall:    {metrics['recall']:.4f} (期望: 0.6667)")
    print(f"F1:        {metrics['f1']:.4f} (期望: 0.6667)")

    # 测试用例 2：完美预测
    print("\n【测试用例 2】完美预测")
    y_true = [1, 1, 0, 0]
    y_pred = [1, 1, 0, 0]
    metrics = compute_all_metrics(y_true, y_pred)
    print(f"所有指标应为 1.0: Accuracy={metrics['accuracy']}, F1={metrics['f1']}")

    # 测试用例 3：全部预测错误
    print("\n【测试用例 3】全部预测错误")
    y_true = [1, 1, 0, 0]
    y_pred = [0, 0, 1, 1]
    metrics = compute_all_metrics(y_true, y_pred)
    print(f"所有指标应为 0.0: Accuracy={metrics['accuracy']}, F1={metrics['f1']}")

    # 测试用例 4：边界情况（无正类样本）
    print("\n【测试用例 4】无正类样本")
    y_true = [0, 0, 0]
    y_pred = [0, 0, 0]
    metrics = compute_all_metrics(y_true, y_pred)
    print(f"Recall 应为 0.0 (无正类): {metrics['recall']}")

    # 测试用例 5：边界情况（预测全为负类）
    print("\n【测试用例 5】预测全为负类")
    y_true = [1, 1, 0, 0]
    y_pred = [0, 0, 0, 0]
    metrics = compute_all_metrics(y_true, y_pred)
    print(f"Precision 应为 0.0 (未预测正类): {metrics['precision']}")

    # 测试用例 6：错误输入
    print("\n【测试用例 6】长度不匹配")
    try:
        compute_all_metrics([1, 0], [1])
    except ValueError as e:
        print(f"正确抛出异常: {e}")

    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)
