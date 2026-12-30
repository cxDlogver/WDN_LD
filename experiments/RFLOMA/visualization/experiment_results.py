"""Result tables and ablation/method comparison figures with explicit data."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from wdn_ld.experiments.plot_style import blue, orange, with_chart_style


def add_bar_labels(bars, ax, fmt="{:.0f}", *, fontsize=10, offset=0.02, ymax=None):
    """Annotate bars with formatted values above each bar."""
    values = [bar.get_height() for bar in bars]
    top = ymax if ymax is not None else max(values) if values else 1.0
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + offset * top,
                fmt.format(height), ha="center", va="bottom", fontsize=fontsize)
    return ax


@with_chart_style
def plot_leak_data(leak_demand, year):
    fig, ax = plt.subplots(figsize=(12, 4), dpi=300)
    for column in leak_demand.columns:
        ax.plot(leak_demand.index, leak_demand[column], label=column, linewidth=1.5)
    ax.set_ylabel(r"Leakage demand (L/h)")
    ax.tick_params(axis="both", direction="out", length=4, width=0.8)
    ax.grid(True, linestyle="--", alpha=0.4, linewidth=0.4)
    ax.legend(loc="upper right", bbox_to_anchor=(0.98, 0.98), frameon=True,
              borderaxespad=0.5, handletextpad=0.4, ncol=3, fontsize=10)
    if year is not None:
        ax.set_title(f"{year}", loc="left")
    fig.tight_layout()
    return fig


@with_chart_style
def plot_detection_time(leak_demand, detection_correction, year):
    tables = detection_correction.values() if isinstance(detection_correction, dict) else [detection_correction]
    fig, ax = plt.subplots(figsize=(12, 4), dpi=300)
    colors = {}
    for column in leak_demand.columns:
        line = ax.plot(leak_demand.index, leak_demand[column], label=column, linewidth=1.5)
        colors[column] = line[0].get_color()
    for table in tables:
        if table is None:
            continue
        for index in table.index:
            record = table.loc[index]
            if pd.isna(record["start_time"]):
                continue
            if pd.to_datetime(record["start_time"]).year != year:
                continue
            pipe = record["pipe"]
            start = pd.to_datetime(record["start_time"])
            detect = pd.to_datetime(record["detection_time"])
            if pipe in leak_demand.columns:
                mask = (leak_demand.index >= start) & (leak_demand.index <= detect)
                ax.fill_between(leak_demand.index[mask], leak_demand[pipe][mask].to_numpy(dtype=float),
                                color=colors[pipe], alpha=0.3)
                ax.axvline(start, color=colors[pipe], linestyle="-.", linewidth=1)
                ax.axvline(detect, color=colors[pipe], linestyle="--", linewidth=1.5)
    ax.set_ylabel(r"Leakage demand (L/h)")
    ax.tick_params(axis="both", direction="out", length=4, width=0.8)
    ax.grid(True, linestyle="--", alpha=0.4, linewidth=0.4)
    start_line = Line2D([], [], color="black", linestyle="-.", linewidth=0.5, label="Leak start (truth)")
    detect_line = Line2D([], [], color="black", linestyle="--", linewidth=1.5, label="Detection time")
    ax.legend(handles=[start_line, detect_line], loc="upper right",
              bbox_to_anchor=(0.98, 0.98), frameon=True, fontsize=10)
    fig.tight_layout()
    return fig


@with_chart_style
def plot_detection_metrics(score, color="tab:blue"):
    metrics = ["Economic Value", "TPR", "1-FPR"]
    ideal = [1, 1, 1]
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    data = [
        score["S"] / score["perfect"],
        score["tp"] / score["total"],
        1 - score["fp"] / score["total"],
    ]
    data = list(data) + data[:1]
    ideal_data = ideal + ideal[:1]
    angles = angles + angles[:1]
    fig, ax = plt.subplots(1, 1, subplot_kw=dict(polar=True), figsize=(6, 6))
    ax.plot(angles, ideal_data, color="gray", linestyle="--", linewidth=1, label="Perfect")
    ax.fill(angles, ideal_data, color="gray", alpha=0.1)
    ax.plot(angles, data, color=color, linewidth=2, label="Actual")
    ax.fill(angles, data, color=color, alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=12)
    ax.set_yticks(np.linspace(0, 1, 5))
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right", fontsize=12)
    fig.tight_layout()
    return fig


def plot_detection_table(detection_correction, leakage_center, leak_events, output_path=None):
    """Build the published per-event localization table from matched results."""
    tables = detection_correction.values() if isinstance(detection_correction, dict) else [detection_correction]
    centers_tables = leakage_center.values() if isinstance(leakage_center, dict) else [leakage_center]
    normalized_centers = []
    for table in centers_tables:
        frame = table.copy()
        if "time" in frame.columns and not isinstance(frame.index, pd.DatetimeIndex):
            frame["time"] = pd.to_datetime(frame["time"])
            frame = frame.set_index("time", drop=False)
        normalized_centers.append(frame)
    events = leak_events.copy()
    if "linkID" in events.columns:
        event_lookup = events.drop_duplicates("linkID").set_index("linkID")
    else:
        event_lookup = events.drop_duplicates("pipe").set_index("pipe")

    rows = []
    for table, centers in zip(tables, normalized_centers):
        if table is None:
            continue
        for index in table.index:
            record = table.loc[index]
            pipe = record["pipe"]
            if pd.isna(pipe):
                continue
            event = event_lookup.loc[pipe]
            start = event.get("startTime", event.get("start"))
            end = event.get("endTime", event.get("end"))
            detect = pd.to_datetime(record["detection_time"])
            leak_center = centers.loc[detect]
            center = (int(leak_center["x_center"]), int(leak_center["y_center"]))
            detect_label = (detect.normalize() + pd.Timedelta(hours=23, minutes=59)).strftime("%Y-%m-%d %H:%M")
            rows.append([pipe, start, end, center, detect_label, record["distance"]])
    detection_table = pd.DataFrame(
        rows, columns=["Leak Pipe", "Start Time", "End Time", "Leakage Center", "Detection Time", "Distance"]
    )
    if not detection_table.empty:
        detection_table.sort_values(by=["Start Time"], inplace=True)
        detection_table.reset_index(drop=True, inplace=True)
    if output_path is not None:
        detection_table.to_csv(output_path, index=False)
    return detection_table


@with_chart_style
def plot_real_pressure(real_pressure, ideal_pressure):
    real_daily = real_pressure.resample("D").mean()
    ideal_daily = ideal_pressure.resample("D").mean()
    fig, ax = plt.subplots(figsize=(12, 5), dpi=300)
    ax.plot(real_pressure.index, real_pressure.values, label="Real Pressure (raw)", color="tab:blue", alpha=0.5)
    ax.plot(ideal_pressure.index, ideal_pressure.values, label="Ideal Pressure (raw)", color="tab:orange", alpha=0.5)
    ax.plot(real_daily.index, real_daily.values, label="Real Pressure (daily mean)", color="tab:blue", linewidth=2)
    ax.plot(ideal_daily.index, ideal_daily.values, label="Ideal Pressure (daily mean)", color="tab:orange", linewidth=2)
    ax.set_ylabel("Feature")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=12)
    fig.tight_layout()
    return fig


@with_chart_style
def plot_ablation_pressure_comparison(raw_pressure, corrected_pressure, sensor="n114"):
    """Compare raw and DHFC-corrected pressure for one sensor (raw and daily mean)."""
    raw_daily = raw_pressure.resample("D").mean()
    corrected_daily = corrected_pressure.resample("D").mean()
    fig, ax = plt.subplots(figsize=(12, 5), dpi=300)
    ax.plot(raw_pressure.index, raw_pressure.values, label="Original Pressure (raw)", color="tab:blue", alpha=0.5)
    ax.plot(corrected_pressure.index, corrected_pressure.values, label="DHFC-corrected Pressure (raw)", color="tab:orange", alpha=0.5)
    ax.plot(raw_daily.index, raw_daily.values, label="Original Pressure (daily mean)", color="tab:blue", linewidth=2)
    ax.plot(corrected_daily.index, corrected_daily.values, label="DHFC-corrected Pressure (daily mean)", color="tab:orange", linewidth=2)
    ax.set_ylabel("Feature")
    ax.set_title(f"Sensor {sensor}", loc="left")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    return fig


@with_chart_style
def plot_detection_comparison(score_2019):
    labels = ["PERFECT", "RFLOMA", "Cheng00", "DandW", "Leakbusters", "CIACUA", "Tsinghua",
              "Under pressure", "Zhiyun Shuiwu", "IRI", "KU hydrosystems", "InfraSense labs",
              "DHI China", "Tongji", "Wu BSY", "Cubalytics", "Artesia", "DHI Singapore",
              "UNIFE", "FluIng"]
    tpr = [1.0000, round(score_2019["tp"] / score_2019["total"], 4), 0.5652, 0.6522, 0.4348,
           0.4783, 0.4783, 0.4348, 0.2609, 0.1739, 0.3043, 0.2609, 0.2609, 0.1304, 0.1304,
           0.1304, 0.0870, 0.4348, 0.0435, 0.1304]
    fp = [0, int(score_2019["fp"]), 2, 3, 1, 6, 4, 4, 92, 5, 27, 2, 6, 14, 5, 7, 6, 210, 2, 3]
    score = [523154, int(score_2019["S"]), 264873, 260562, 210773, 195490, 167981, 127626,
             118297, 112390, 109261, 96661, 86837, 78783, 71606, 66937, 44362, 39381, 33919, 28355]

    fig_es, ax = plt.subplots(figsize=(16, 5), dpi=300)
    colors = ["#0AD5A7" for _ in range(len(labels))]
    colors[1] = "red"
    bars = ax.bar(labels, score, color=colors, alpha=0.8, edgecolor="black", linewidth=0.8)
    add_bar_labels(bars, ax, fmt="{:,.0f}", fontsize=12, offset=0.01)
    ax.set_ylabel("Economic score (€)", fontweight="bold")
    ax.set_yticks(np.arange(0, 650000, 100000))
    ax.grid(True, linestyle="--", alpha=0.4, linewidth=0.4)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    fig_es.tight_layout()

    fig_tpr, ax = plt.subplots(figsize=(16, 5), dpi=300)
    colors = ["#1F77B4" for _ in range(len(labels))]
    colors[1] = "red"
    bars = ax.bar(labels, tpr, color=colors, alpha=0.8, edgecolor="black", linewidth=0.8)
    add_bar_labels(bars, ax, fmt="{:.2f}", fontsize=12, offset=0.02)
    ax.set_ylabel("TPR", fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_yticks(np.arange(0, 1.2, 0.2))
    ax.grid(True, linestyle="--", alpha=0.4, linewidth=0.4)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    fig_tpr.tight_layout()

    fig_fp, ax = plt.subplots(figsize=(16, 5), dpi=300)
    colors = ["#FF7F0E" for _ in range(len(labels))]
    colors[1] = "red"
    bars = ax.bar(labels, fp, color=colors, alpha=0.8, edgecolor="black", linewidth=0.8)
    add_bar_labels(bars, ax, fmt="{:,.0f}", fontsize=12, offset=0.02)
    ax.set_ylabel("FP", fontweight="bold")
    ax.set_ylim(0, 250)
    ax.set_yticks(np.arange(0, 250, 50))
    ax.grid(True, linestyle="--", alpha=0.4, linewidth=0.4)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    fig_fp.tight_layout()
    return {"score": fig_es, "tpr": fig_tpr, "fp": fig_fp}


@with_chart_style
def plot_ablation_comparison(scores, labels):
    """Compare four independently evaluated cases on identical axes."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=200, constrained_layout=True)
    metrics = [
        ("TPR", lambda row: row["tp"] / row["total"], "{:.2f}"),
        ("False positives", lambda row: row["fp"], "{:.0f}"),
        ("Economic score (€)", lambda row: row["S"], "{:,.0f}"),
    ]
    colors = [orange if name == "baseline" else blue for name in labels]
    for ax, (title, getter, fmt) in zip(axes, metrics):
        values = [getter(scores[name]) for name in labels]
        bars = ax.bar(list(labels.values()), values, color=colors, width=0.65)
        add_bar_labels(bars, ax, fmt=fmt)
        ax.set_ylim(0, max(values) * 1.16)
        ax.set_title(title, loc="left")
        ax.tick_params(axis="x", labelrotation=28)
        for tick in ax.get_xticklabels():
            tick.set_horizontalalignment("right")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    return fig
