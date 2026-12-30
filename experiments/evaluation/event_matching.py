"""Match spatial validation results to still-unclaimed leakage events."""

import numpy as np
import pandas as pd


def generate_detection_correction(leakage_center, leak_info):
    """
    生成检测表格，包括 detection_time, start_time, pipe, distance
    """
    records = []

    # 先按 startTime 对 leak_info 排序
    leak_info_sorted = leak_info.sort_values("startTime").reset_index(drop=True)

    # 遍历 detection_flag_times 的每个时间点
    leak_info_remaining = leak_info_sorted.copy()
    for _, row in leakage_center.iterrows():
        det_time = row['time']
        lc_row = leakage_center.iloc[row.name]
        min_pipe = lc_row['pipe']
        min_distance = lc_row['distance']

        # 找出 min_pipe 对应的泄漏事件
        pipe_leaks = leak_info_remaining[leak_info_remaining['linkID'].isin(min_pipe)]
        # 默认误报
        start_time = pd.NaT

        if min_distance != []:
            for idx, leak in pipe_leaks.iterrows():
                # 当前 detection 在该泄漏事件时间段内
                if leak['startTime'] <= det_time + pd.Timedelta(minutes=60 * 24 - 1) <= leak['endTime']:
                    start_time = leak['startTime']
                    pipe = leak['linkID']
                    leak_info_remaining = leak_info_remaining.drop(idx)
                    records.append([det_time, start_time, pipe, lc_row[pipe]])
        else:
            records.append([det_time, start_time, np.nan, np.nan])

    # 构造结果表格
    detection_correction = pd.DataFrame(records, columns=['detection_time', 'start_time', 'pipe', 'distance'])
    return detection_correction, leak_info_remaining
