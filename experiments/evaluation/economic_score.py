"""Compute water-saving benefit, inspection cost and the economic score."""

import numpy as np
import pandas as pd


def calculate_economic_value(
    detection_correction: pd.DataFrame,
    leakage_center: pd.DataFrame,
    leak_info: pd.DataFrame,
    leak_demands: pd.DataFrame,
    unit_price: float = 0.8,
    unit_volume: float = 28432.0,
    repair_unit_cost: float = 500.0,
):
    """
    计算纠错表格的经济值（加入时间类型统一转换，避免 str 与 Timestamp 混用报错）

    参数
    ----
    detection_correction : DataFrame
        必须包含列 ['detection_time', 'pipe', 'distance']（pipe 可能为 NaN）
    leakage_center : DataFrame
        用于估算维护成本（按时间步数量统计）
    leak_info : DataFrame
        至少包含 ['linkID', 'startTime', 'endTime']，
        startTime / endTime 将会被统一转为 datetime
    leak_demands : DataFrame
        泄漏流量序列：
        - 如果存在 'Timestamp' 列，则使用该列作为时间索引
        - 否则使用现有 index，并统一转为 datetime
        列名形如 'xxx_leaknode' 或 'pipeID'

    其他参数
    --------
    unit_price : float
        单位水价（默认 0.8）
    unit_volume : float
        单位体积经济权重（默认 28432）
    repair_unit_cost : float
        每个时间步的维护成本（默认 500）

    返回
    ----
    dict，包含：
        perfect, S, cost_w, cost_r, tp, fp, total
    """

    # -------- 1. 时间列统一转为 datetime --------
    leak_demands = leak_demands.copy()

    if "Timestamp" in leak_demands.columns:
        leak_demands["Timestamp"] = pd.to_datetime(leak_demands["Timestamp"])
        leak_demands = leak_demands.set_index("Timestamp")
    else:
        leak_demands.index = pd.to_datetime(leak_demands.index)

    leak_info = leak_info.copy()
    leak_info["startTime"] = pd.to_datetime(leak_info["startTime"])
    leak_info["endTime"] = pd.to_datetime(leak_info["endTime"])

    detection_correction = detection_correction.copy()
    detection_correction["detection_time"] = pd.to_datetime(
        detection_correction["detection_time"]
    )

    # -------- 2. 统计量：tp / fp / total --------
    leak_num = len(leak_demands.columns)          # 你当前逻辑：以泄漏流量列数为“总数”
    detection_num = len(detection_correction.dropna(subset=["pipe"]))
    error_num = len(detection_correction) - detection_num

    tp = detection_num
    fp = error_num
    total = leak_num

    # -------- 3. 计算漏水收益 cost_w --------
    cost_w = 0.0

    for idx in detection_correction.index:
        pipe = detection_correction.loc[idx, "pipe"]

        # pipe 为 NaN → 视为误报，不计收益
        if pd.isna(pipe):
            continue

        detection_time = detection_correction.loc[idx, "detection_time"]

        # 查找该 pipe 对应的泄漏时间段
        info_rows = leak_info[leak_info["linkID"] == pipe]
        if info_rows.empty:
            # 找不到该管道对应的泄漏事件，跳过
            # print(f"在 leak_info 中未找到管道 {pipe} 的泄漏记录")
            continue

        end_time = info_rows["endTime"].iloc[0]

        # 如果 detection_time 在该泄漏事件结束之后，也不计收益
        if detection_time > end_time:
            continue

        # 根据列名匹配泄漏流量
        col_leaknode = f"{pipe}_leaknode"
        col_plain = f"{pipe}"

        if col_leaknode in leak_demands.columns:
            col_name = col_leaknode
        elif col_plain in leak_demands.columns:
            col_name = col_plain
        else:
            print(f"管道 {pipe} 没有对应的泄漏节点或流量数据")
            continue

        # 防御性处理：截断时间范围到 leak_demands 的索引范围
        t_min, t_max = leak_demands.index.min(), leak_demands.index.max()
        t_start = max(detection_time, t_min)
        t_end = min(end_time, t_max)

        if t_start > t_end:
            # 时间窗口与流量数据没有交集
            continue

        # 该管道在整个周期内的总泄漏量（用于归一化）
        total_leak = leak_demands[col_name].sum()
        if total_leak <= 0:
            continue

        # 检测之后到结束的泄漏量占比
        leak_segment = leak_demands.loc[t_start:t_end, col_name].sum()
        contrib = (leak_segment / total_leak) * unit_volume

        cost_w += contrib

    # 单位水价
    cost_w *= unit_price

    # -------- 4. 维护成本 cost_r --------
    # 这里沿用你的逻辑：每个时间步一个固定维护成本
    cost_r = repair_unit_cost * len(leakage_center.index)

    # 综合指标
    S = cost_w - cost_r

    # -------- 5. 理想收益 perfect --------
    perfect = 0.0
    for col in leak_demands.columns:
        total_leak = leak_demands[col].sum()
        if total_leak <= 0:
            continue
        # 全部被“完美利用”的情况
        contrib = (total_leak / total_leak) * unit_volume * unit_price
        perfect += contrib

    return {
        "perfect": perfect,
        "S": S,
        "cost_w": cost_w,
        "cost_r": cost_r,
        "tp": tp,
        "fp": fp,
        "total": total,
    }
