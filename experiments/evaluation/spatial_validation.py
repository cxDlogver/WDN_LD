"""Filter active leaks and measure estimated centroids against truth geometry."""

import numpy as np
import pandas as pd


def get_active_leaks(leak_info: pd.DataFrame, current_time: pd.Timestamp) -> pd.DataFrame:
    """
    给定当前时间，返回当前处于泄漏状态的泄漏事件（index=linkID）。
    """
    info = leak_info.copy()
    info["startTime"] = pd.to_datetime(info["startTime"])
    info["endTime"] = pd.to_datetime(info["endTime"])
    current_time += pd.Timedelta(minutes=60 * 24 - 1)
    mask = (info["startTime"] <= current_time) & (current_time <= info["endTime"])
    active = info.loc[mask].set_index("linkID")
    return active


def get_leakage_center(
    center_df: pd.DataFrame,
    pipe_coords: pd.DataFrame,
    leak_info: pd.DataFrame,
    distance_thresh: float = 300.0,
) -> pd.DataFrame:
    """
    已经有每个时刻的泄漏重心 (x_center, y_center)，
    参数
    ----
    center_df : DataFrame
        行索引为时间（DatetimeIndex 或可以转为 datetime 的字符串），
        至少包含列: 'x_center', 'y_center'。
    pipe_coords : DataFrame
        index 为管道 ID（与 leak_info['linkID'] 同一编号体系），
        列包含 'x', 'y'。
    leak_info : DataFrame
        泄漏事件信息，至少包含:
        ['linkID', 'x', 'y', 'startTime', 'endTime']。
    distance_thresh : float
        认为“重心覆盖到泄漏管道”的最大距离阈值。

    返回
    ----
    leakage_center : DataFrame
        index 为时间，列为:
        ['x_center', 'y_center', 'distance', 'pipe', 'min_pipe'] + 每条真实泄漏管道的列
    """

    results = []
    leak_names = leak_info["linkID"].tolist()

    # 方便按 linkID 取坐标
    leak_info_idx = leak_info.set_index("linkID")

    for time, row in center_df.iterrows():
        current_time = pd.to_datetime(time)

        x_center_final = row.get("x_center", np.nan)
        y_center_final = row.get("y_center", np.nan)

        # 如果该时刻没有重心（NaN），直接填空
        if pd.isna(x_center_final) or pd.isna(y_center_final):
            distances = pd.Series(np.nan, index=leak_names)
            results.append([np.nan, np.nan, [], [], np.nan] + distances.tolist())
            continue

        # 当前时刻的真实泄漏集合
        active_leaks = get_active_leaks(leak_info, current_time)

        if active_leaks.empty:
            # 没有真实泄漏，就把所有距离设为 inf
            distances = pd.Series(np.inf, index=leak_names)
        else:
            # 先按 linkID 对齐坐标
            leak_coords = leak_info_idx.loc[leak_names, ["x", "y"]]
            dx = leak_coords["x"].values - x_center_final
            dy = leak_coords["y"].values - y_center_final
            dvals = np.sqrt(dx**2 + dy**2)

            distances = pd.Series(dvals, index=leak_names)

            # 只有当前处于 active 的泄漏才认为“有效”，非 active 的距离设置为 inf
            inactive_mask = ~distances.index.isin(active_leaks.index)
            distances.loc[inactive_mask] = np.inf

        # 距离阈值内的真实泄漏及其 ID
        in_range = distances[distances < distance_thresh]
        in_range_ids = list(in_range.index)
        in_range_vals = list(in_range.values)

        # 找出距离重心最近的管道（用所有管道坐标去匹配）
        try:
            pipe_dx = pipe_coords["x"] - x_center_final
            pipe_dy = pipe_coords["y"] - y_center_final
            pipe_dist = np.sqrt(pipe_dx**2 + pipe_dy**2)
            min_pipe = pipe_dist.idxmin()
        except Exception:
            min_pipe = np.nan

        # 结果一行：
        # [x_center, y_center, 距离列表, 管道ID列表, 最近管道] + 各真实泄漏的距离
        results.append(
            [time, x_center_final, y_center_final,
             in_range_vals, in_range_ids, min_pipe] + distances.tolist()
        )

    columns = (
        ["time", "x_center", "y_center", "distance", "pipe", "min_pipe"]
        + [f"{name}" for name in leak_names]
    )
    leakage_center = pd.DataFrame(results, index=range(len(results)), columns=columns)
    return leakage_center


def validate_multi_centers(centers: pd.DataFrame, leak_info: pd.DataFrame, threshold: float = 300.0) -> pd.DataFrame:
    """Compare existing multi-source centers with the active truth leak pipes."""
    leak_names = leak_info["linkID"].tolist()
    all_leaks_coords = leak_info.set_index("linkID")[["x", "y"]]
    records = []
    for _, center_row in centers.iterrows():
        t = center_row["time"]
        c = np.array([center_row["x_center"], center_row["y_center"]])
        active_leaks = get_active_leaks(leak_info, t)
        distance_list = []
        pipe_list = []
        per_pipe_dist = {}
        for lid, row in all_leaks_coords.iterrows():
            pipe_coord = row.values
            d = np.linalg.norm(pipe_coord - c) if lid in active_leaks.index else np.inf
            per_pipe_dist[lid] = d
            if d <= threshold:
                distance_list.append(d)
                pipe_list.append(lid)
        record = {
            "time": t,
            "center_id": int(center_row["center_id"]),
            "x_center": c[0],
            "y_center": c[1],
            "distance": distance_list,
            "pipe": pipe_list,
        }
        for lid in leak_names:
            record[lid] = per_pipe_dist.get(lid, np.inf)
        records.append(record)
    return pd.DataFrame(records)


def compute_leakage_center(
    max_leak,
    times,
    pipe_coords,
    best_k_series,
    best_weights_df,
    leak_info,
    pipe_cluster_df,
    threshold=300.0,
):
    """Compatibility wrapper adding truth-distance columns to multi-source centers."""
    from wdn_ld.leak_localization.methods.multi_centroid.sparse_inversion import (
        compute_leakage_centers,
    )

    centers = compute_leakage_centers(
        max_leak=max_leak,
        times=times,
        pipe_coords=pipe_coords,
        best_k_series=best_k_series,
        best_weights_df=best_weights_df,
        pipe_cluster_df=pipe_cluster_df,
    )
    return validate_multi_centers(centers, leak_info, threshold=threshold)
