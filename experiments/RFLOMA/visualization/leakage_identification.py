"""SFLI and detection-process figures with explicit input tables."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from wdn_ld.experiments.plot_style import (
    blue,
    chart_style,
    comparison_grid,
    daily_axis,
    green,
    mean_lw,
    orange,
    paper_legend,
    raw_lw,
)
from wdn_ld.leak_detection.methods.sequential_fuzzy_leakage_identification.fuzzy_inference import LeakageFIS


def trapezoid(x, a, b, c, d):
    return np.maximum(np.minimum(np.minimum((x - a) / (b - a + 1e-12), 1),
                                 (d - x) / (d - c + 1e-12)), 0)


def triangle(x, a, b, c):
    return np.maximum(np.minimum((x - a) / (b - a + 1e-12),
                                 (c - x) / (c - b + 1e-12)), 0)


def fuzzify_diff1(xs, TH):
    ND = trapezoid(xs, -1e6, -TH * 2, -TH * 1.5, -TH * 0.5)
    Z = triangle(xs, -TH, 0, TH)
    PD = trapezoid(xs, TH * 0.5, TH * 1.5, TH * 2, 1e6)
    return ND, Z, PD


def plot_sfli_pressure_features(sfli_input, sfli_results, representatives):
    with plt.rc_context(chart_style):
        fig, axes = plt.subplots(4, 2, figsize=(12, 13.2), sharex="col")
        fig.subplots_adjust(left=0.098, right=0.974, top=0.92, bottom=0.085, wspace=0.28, hspace=0.32)
        for col, zone in enumerate(("AB", "C")):
            sensor = representatives[zone]
            result = sfli_results[zone]
            records = result.details.sensor_detection_records[sensor]
            raw = sfli_input[sensor]
            daily = raw.resample("D").mean()
            ax = axes[0, col]
            ax.plot(raw.index, raw, color=blue, lw=0.5, alpha=0.25, label="15 分钟输入压力差")
            ax.plot(daily.index, daily, color=orange, lw=mean_lw, label="日均压力差")
            daily_axis(
                ax, records.index, "压力差 (m)" if col == 0 else "",
                f"({'ab'[col]}) DMA {zone} 输入与日均压力差（{sensor}）", ticks=5,
            )
            ax.legend(loc="upper right", fontsize=9)
            for row, (column, label, color) in enumerate((
                ("diff_1d", "1 日差分", orange),
                ("diff_4d", "4 日差分", green),
                ("diff_7d", "7 日差分", blue),
            ), start=1):
                ax = axes[row, col]
                ax.plot(records.index, records[column], color=color, lw=mean_lw)
                ax.axhline(0, color="black", lw=0.8, alpha=0.6)
                daily_axis(
                    ax, records.index, f"{label} (m)" if col == 0 else "",
                    f"({'ab'[col]}) DMA {zone} {label}", ticks=5,
                )
    return fig


def plot_sfli_thresholds(sfli_results, representatives):
    with plt.rc_context(chart_style):
        fig, axes = comparison_grid(rows=1)
        for col, zone in enumerate(("AB", "C")):
            sensor = representatives[zone]
            inference = sfli_results[zone].details.fuzzy_inference_records[sensor]
            ax = axes[col]
            for column, label, color in (
                ("TH_DIFF1", "1 日阈值", orange),
                ("TH_DIFF4", "4 日阈值", green),
                ("TH_DIFF7", "7 日阈值", blue),
            ):
                ax.plot(inference.index, inference[column], color=color, lw=mean_lw, label=label)
            daily_axis(
                ax, inference.index, "动态阈值 (m)" if col == 0 else "",
                f"({'ab'[col]}) DMA {zone} 动态隶属阈值（{sensor}）", ticks=5,
            )
        paper_legend(fig, axes[0], ncol=3)
    return fig


def sfli_representative_day(records):
    flags = records["alarm_flag"].fillna(False).astype(bool)
    if flags.any():
        return records.index[flags][0]
    accumulated = records["accumulated_leak_pressure"].fillna(0.0)
    if accumulated.max() > 0:
        return accumulated.idxmax()
    return records.index[len(records) // 2]


def plot_sfli_membership(sfli_results, representatives, sfli_days):
    colors = {"ND": blue, "Z": green, "PD": "tab:red"}
    with plt.rc_context(chart_style):
        fig, axes = plt.subplots(3, 2, figsize=(12, 10.6))
        fig.subplots_adjust(left=0.085, right=0.978, top=0.872, bottom=0.085, wspace=0.22, hspace=0.56)
        for col, zone in enumerate(("AB", "C")):
            sensor = representatives[zone]
            result = sfli_results[zone]
            params = result.sfli_params
            fis = LeakageFIS(params["th_diff1"], params["th_diff4"], params["th_diff7"])
            row = result.details.fuzzy_inference_records[sensor].loc[sfli_days[zone]]
            fis.update_params(row["reference_pressure_diff"])
            center = float(row["TH_DIFF7"])
            span = max(abs(center) * 4.0, 0.5)
            if zone == "C":
                for days in (1, 4, 7):
                    span = max(span, 1.12 * abs(row[f"diff_{days}d"] - center),
                               abs(center) + 1.55 * abs(row[f"TH_DIFF{days}"]))
            for idx, (k, fuzzify) in enumerate(((1, fis.fuzzify_diff1), (4, fis.fuzzify_diff4), (7, fis.fuzzify_diff7))):
                ax = axes[idx, col]
                threshold = float(row[f"TH_DIFF{k}"])
                value = float(row[f"diff_{k}d"])
                if zone == "AB":
                    radius = max(1.12 * abs(value), 2.5 * abs(threshold), 1e-6)
                    unit = 10.0 ** np.floor(np.log10(radius))
                    steps = (1, 1.2, 1.6, 2, 2.5, 3, 4, 5, 6, 8, 10)
                    limit = unit * next(step for step in steps if step * unit >= radius)
                    left, right = -limit, limit
                    ax.set_xticks(np.linspace(left, right, 5))
                else:
                    left, right = center - span, center + span
                    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
                if not left < value < right:
                    raise ValueError(f"DMA {zone} 的 {k} 日差分未落在主图横轴内")
                knots = threshold * np.arange(-2, 2.5, 0.5)
                xs = np.unique(np.r_[np.linspace(left, right, 801), knots, value])
                samples = [fuzzify(x) for x in xs]
                mu = {key: float(row[f"mu_diff{k}_{key}"]) for key in colors}
                for key, color in colors.items():
                    ys = [sample[key] for sample in samples]
                    ax.plot(xs, ys, color=color, lw=mean_lw, label=key)
                    ax.fill_between(xs, ys, color=color, alpha=0.12)
                ax.axvline(value, color="black", ls="--", lw=1.2)
                ax.scatter([value] * 3, list(mu.values()), color=list(colors.values()),
                           s=42, edgecolors="black", linewidths=0.8, zorder=5)
                if zone == "AB" and 0 < abs(threshold) < 0.08 * limit:
                    zoom = 2.5 * abs(threshold)
                    step = 10.0 ** (np.floor(np.log10(zoom)) - 1)
                    zoom = np.ceil(zoom / (5 * step)) * (5 * step)
                    inset = ax.inset_axes([0.07 if value > 0 else 0.59, 0.29, 0.34, 0.55])
                    for line in ax.lines[:3]:
                        inset.plot(line.get_xdata(), line.get_ydata(), color=line.get_color(), lw=1.5)
                    inset.set(xticks=[-zoom, 0, zoom], yticks=[0, 1],
                              xlim=(-zoom, zoom), ylim=(-0.06, 1.06))
                    inset.set_xticklabels([f"-{zoom:g}", "0", f"{zoom:g}"])
                    inset.tick_params(labelsize=10, length=2, pad=2)
                ax.set(xlim=(left, right), ylim=(-0.055, 1.055), yticks=[0, 0.5, 1])
                if col == 0:
                    ax.set_ylabel("隶属度")
                if idx == 2:
                    ax.set_xlabel("压力差分 (m)")
                ax.set_title(f"({'abcdef'[2*idx+col]}) DMA {zone}   {sensor}   {sfli_days[zone]:%Y-%m-%d}     {k} 日差分",
                             loc="left", fontsize=14, pad=23)
                label = "      ".join(f"{key} = {v:.2f}" for key, v in mu.items())
                ax.text(0, 1.035, f"x = {value:.4f} m      {label}", transform=ax.transAxes, fontsize=12)
        handles = [Line2D([0], [0], color=color, lw=mean_lw, label=key) for key, color in colors.items()]
        handles.append(Line2D([0], [0], color="black", ls="--", lw=1.2, label="当日差分"))
        paper_legend(fig, handles=handles, ncol=4)
    return fig


def plot_sfli_rule_and_state_scores(sfli_results, representatives, sfli_days, rules_table):
    colors = {"Leak": "tab:red", "End": blue, "Noise": "#606870"}
    levels = {"Leak": 2, "Noise": 1, "End": 0}
    with plt.rc_context(chart_style):
        fig = plt.figure(figsize=(12, 11.2))
        grid = fig.add_gridspec(3, 2, height_ratios=[2.1, 4.2, 1.65],
                                left=0.117, right=0.973, top=0.902, bottom=0.082,
                                hspace=0.36, wspace=0.28)
        for col, zone in enumerate(("AB", "C")):
            sensor, day = representatives[zone], sfli_days[zone]
            details = sfli_results[zone].details
            scores = details.fuzzy_rule_scores[sensor].loc[day, rules_table.index].astype(float)
            records = details.sensor_detection_records[sensor]
            states = details.fuzzy_inference_records[sensor]["fuzzy_state"]
            dates = states.index
            if not dates.equals(records.index) or not dates.equals(pd.date_range(dates[0], dates[-1])):
                raise ValueError("规则推理与状态记录须按日对齐")
            edges = dates.append(pd.DatetimeIndex([dates[-1] + pd.Timedelta(days=1)]))
            ticks = dates[np.linspace(0, len(dates) - 1, 5).round().astype(int)]
            marker_day = day + pd.Timedelta(hours=12)

            ax = fig.add_subplot(grid[0, col])
            box = ax.get_position()
            ax.set_position([box.x0, box.y0 + 0.024, box.width, box.height - 0.024])
            numbers = np.arange(1, len(scores) + 1)
            ax.bar(numbers, scores.to_numpy(), color=rules_table["状态"].map(colors), width=0.82)
            best = int(scores.to_numpy().argmax()) + 1
            rule = rules_table.iloc[best - 1]
            conditions = " / ".join(rule[["1 日", "4 日", "7 日"]])
            ax.annotate(f"规则 {best}   {conditions}\n{rule['状态']} = {scores.iloc[best-1]:.3f}",
                        xy=(best, scores.iloc[best-1]), xytext=(18 if best <= 14 else -18, -1),
                        textcoords="offset points", ha="left" if best <= 14 else "right",
                        va="top", fontsize=13, linespacing=1.35)
            ax.set_xticks([1, 6, 11, 16, 21, 27])
            ax.set_xticks(numbers, minor=True)
            ax.set(xlim=(0.2, len(scores) + 0.8), ylim=(0, 0.89), yticks=[0, 0.4, 0.8],
                   xlabel="规则编号", ylabel="规则得分" if col == 0 else "")
            ax.set_title(f"({'ab'[col]}) DMA {zone}   {sensor}    {day:%Y-%m-%d}", loc="left")

            rows = grid[1, col].subgridspec(3, 1, hspace=0.16)
            for j, (state, color) in enumerate(colors.items()):
                ax = fig.add_subplot(rows[j])
                series = records[f"{state.lower()}_score"].astype(float)
                ax.stairs(series.to_numpy(), edges, baseline=None, color=color, lw=1.05)
                ax.set(yticks=[0, 0.4, 0.8], ylim=(-0.065, 0.87), xticks=ticks, xlim=(edges[0], edges[-1]))
                ax.tick_params(axis="x", labelbottom=False)
                ax.tick_params(axis="y", labelsize=12)
                ax.set_ylabel(state, fontsize=14, color=color)
                ax.axvline(marker_day, ls="--", color="black", lw=1.1)
                ax.scatter(marker_day, series.loc[day], s=33, color=color,
                           edgecolors="black", linewidths=0.7, zorder=4, clip_on=False)
                if j == 0:
                    ax.set_title(f"({'cd'[col]}) DMA {zone} 三类状态得分", loc="left")

            ax = fig.add_subplot(grid[2, col])
            values = states.map(levels).to_numpy()
            ax.stairs(values, edges, baseline=None, color="#68717a", lw=0.8)
            for state, level in levels.items():
                mask = values == level
                ax.hlines(values[mask], edges[:-1][mask], edges[1:][mask], color=colors[state], lw=2.0)
            ax.axvline(marker_day, ls="--", color="black", lw=1.1)
            ax.scatter(marker_day, levels[states.loc[day]], s=40, color=colors[states.loc[day]],
                       edgecolors="black", linewidths=0.7, zorder=4)
            ax.set_yticks(list(levels.values()), list(levels), fontsize=13)
            ax.set(xticks=ticks, xlim=(edges[0], edges[-1]), ylim=(-0.22, 2.22),
                   xlabel="2018 年日期 (月-日)")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
            ax.set_title(f"({'ef'[col]}) DMA {zone} 原始模糊状态", loc="left")
        handles = [Line2D([], [], color=colors[key], lw=2.5, label=label) for key, label in
                   (("Leak", "Leak（泄漏）"), ("End", "End（泄漏结束）"), ("Noise", "Noise（噪声）"))]
        handles.append(Line2D([], [], color="black", ls="--", lw=1.1, label="代表日"))
        paper_legend(fig, handles=handles, ncol=4)
    return fig


def plot_sfli_detection_and_feedback(sfli_results, representatives):
    state_colors = {"Leak": "tab:red", "End": blue, "Noise": "#9098A0", "Unassigned": "#D0D0D0"}
    feedback_colors = {"Leak": "tab:red", "End": blue, "Neg": orange}
    with plt.rc_context(chart_style):
        fig, axes = plt.subplots(5, 2, figsize=(12, 13.6), sharex="col",
                                 gridspec_kw={"height_ratios": [1.44, 1.05, 0.85, 1.42, 1.24]})
        fig.subplots_adjust(left=0.122, right=0.974, top=0.862, bottom=0.073,
                            wspace=0.25, hspace=0.25)
        for col, zone in enumerate(("AB", "C")):
            sensor = representatives[zone]
            result = sfli_results[zone]
            details = result.details
            records = details.sensor_detection_records[sensor]
            dates = records.index
            one_day = pd.Timedelta(days=1)
            edges = dates.append(pd.DatetimeIndex([dates[-1] + one_day]))
            mid = dates + one_day / 2
            if not dates.equals(pd.date_range(dates[0], dates[-1])) or not dates.equals(details.daily_pressure_diff.index):
                raise ValueError("压力差与检测记录需要逐日对齐")
            pressure, accumulation, duration, state, offset = axes[:, col]
            pressure.set_title(f"({'ab'[col]}) DMA {zone}   {sensor}", loc="left")
            pressure.plot(mid, details.daily_pressure_diff[sensor], color=blue, lw=1.6, label="日均输入压力差")
            pressure.plot(mid, result.detection_pressure_diff[sensor], color=orange, lw=1.75, label="检测压力差")
            pressure.plot(mid, details.working_pressure_diff[sensor], color=green, lw=1.5, ls="--", label="最终工作压力差")

            threshold = result.sfli_params["leak_thresh"]
            accumulation.plot(mid, records["accumulated_leak_pressure"], color=orange, lw=1.55)
            accumulation.axhline(threshold, color="tab:red", ls="--", lw=1.4)
            accumulation.set_title(f"报警阈值  {threshold:.2f} m", loc="right", fontsize=13, pad=4)
            duration.stairs(records["leak_days"].fillna(0).to_numpy(), edges, baseline=None, color=green, lw=1.6)
            duration.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))

            states = records["state"]
            levels = {"Leak": 2, "Noise": 1, "End": 0}
            state_values = states.map(levels)
            changes = np.flatnonzero(states.ne(states.shift()).to_numpy())
            for start, stop in zip(changes, np.r_[changes[1:], len(states)]):
                state.axvspan(edges[start], edges[stop], color=state_colors.get(states.iloc[start], "#ccc"),
                              alpha=0.15, lw=0, zorder=0)
            state.stairs(state_values.to_numpy(dtype=float), edges, baseline=None,
                         color="#303946", lw=1.2, zorder=3)
            state.set_yticks(list(levels.values()), list(levels), fontsize=12)
            state.set_ylim(-0.98, 2.98)

            for flag, marker, color, size, direction in (
                ("leak_start_flag", "^", orange, 40, 1),
                ("alarm_flag", "*", "tab:red", 75, -1),
            ):
                times = mid[records[flag].fillna(False).astype(bool)]
                last, lanes = {}, []
                for time in times:
                    lane = next(i for i in range(len(times)) if i not in last or time - last[i] >= 9 * one_day)
                    last[lane] = time
                    lanes.append(lane)
                margin = 0.25 + 0.52 * np.asarray(lanes) / max(1, len(last) - 1)
                state.scatter(times, (2 if direction > 0 else 0) + direction * margin,
                              marker=marker, color=color, s=size, edgecolors="black",
                              linewidths=0.5, zorder=5, clip_on=False)

            shift = details.baseline_offset[sensor]
            offset.stairs(shift.to_numpy(), edges, baseline=None, color="#303946", lw=1.6, zorder=3)
            feedback = details.baseline_feedback_records
            if not feedback.empty:
                events = feedback[["feedback_start_time", "feedback_time", "feedback_type"]].drop_duplicates()
                for event in events.itertuples():
                    offset.axvspan(event.feedback_start_time, event.feedback_time + one_day,
                                   color=feedback_colors[event.feedback_type], alpha=0.15, lw=0, zorder=0)
                for kind, group in events.groupby("feedback_type"):
                    times = pd.DatetimeIndex(group["feedback_time"])
                    offset.scatter(times + one_day / 2, shift.loc[times], marker="v", s=37,
                                   color=feedback_colors[kind], edgecolors="black", lw=0.4, zorder=5, clip_on=False)
            for ax in (pressure, accumulation, offset):
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
                ax.margins(y=0.12)
            if col == 0:
                for ax, label in zip(axes[:, col], ("压力差 (m)", "累积量 (m)", "持续天数", "序贯状态", "累计偏移 (m)")):
                    ax.set_ylabel(label, fontsize=15)
            offset.set_xticks(mid[np.linspace(0, len(mid) - 1, 5).round().astype(int)])
            offset.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
            offset.set(xlim=(edges[0], edges[-1]), xlabel="2018 年日期 (月-日)")

        series = axes[0, 0].get_lines() + [
            Line2D([], [], color="tab:red", ls="--", lw=1.4, label="报警阈值"),
            Line2D([], [], color="#303946", lw=1.6, drawstyle="steps-post", label="序贯状态 / 累计偏移"),
        ]
        status = [Patch(facecolor=state_colors[key], alpha=0.32, label=key) for key in ("Leak", "End", "Noise")]
        status += [Line2D([], [], ls="", marker=m, color=color, markeredgecolor="black",
                          markeredgewidth=0.5, markersize=size, label=label)
                   for m, color, size, label in (("^", orange, 8, "泄漏起始"), ("*", "tab:red", 11, "测点报警"))]
        events = [Line2D([], [], ls="", marker="v", color=feedback_colors[key], markeredgecolor="black",
                         markeredgewidth=0.45, markersize=7, label=label)
                  for key, label in (("Leak", "泄漏反馈"), ("End", "结束反馈"), ("Neg", "负压力差反馈"))]
        for top, handles in ((0.997, series), (0.965, status), (0.933, events)):
            fig.legend(handles=handles, ncol=len(handles), loc="upper center", bbox_to_anchor=(0.5, top),
                       borderaxespad=0, handlelength=1.7, columnspacing=1.15, handletextpad=0.5)
    return fig


def plot_detection_timeline(all_leak_events, detection_results):
    with plt.rc_context(chart_style):
        fig, axes = plt.subplots(1, 2, figsize=(12, 6.0))
        fig.subplots_adjust(left=0.135, right=0.974, top=0.88, bottom=0.16, wspace=0.34)
        for col, zone in enumerate(("AB", "C")):
            ax = axes[col]
            events = all_leak_events[all_leak_events["dma"] == zone].sort_values("start").reset_index(drop=True)
            alarm_times = list(detection_results[zone].alarm_records["alarm_time"])
            for y, event in enumerate(events.itertuples(index=False)):
                ax.plot([event.start, event.end], [y, y], color=blue, lw=7, alpha=0.55, solid_capstyle="butt")
            lane_y = len(events) + 0.2
            ax.scatter(
                alarm_times, [lane_y] * len(alarm_times), marker="*", color="tab:red", s=90,
                edgecolors="black", linewidths=0.4, zorder=5,
            )
            ax.set_yticks(list(range(len(events))) + [lane_y])
            ax.set_yticklabels(list(events["pipe"]) + ["报警时间"], fontsize=11)
            ax.set_ylim(-0.8, lane_y + 0.8)
            ax.set_title(f"({'ab'[col]}) DMA {zone} 实际漏量与报警时间对照", loc="left")
            ax.set_xlabel("2018–2019 年日期")
            if col == 0:
                ax.set_ylabel("泄漏管段")
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            ax.tick_params(axis="x", labelsize=11)
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
            start_axis = all_leak_events["start"].min()
            end_axis = all_leak_events["end"].max()
            ax.set_xlim(start_axis, end_axis)
            ax.grid(axis="x", ls="--", alpha=0.4)
            handles = [
                Line2D([0], [0], color=blue, lw=7, alpha=0.55, label="实际泄漏区间"),
                Line2D([0], [0], marker="*", color="w", markerfacecolor="tab:red",
                       markeredgecolor="black", markersize=12, label="报警时间"),
            ]
            ax.legend(handles=handles, loc="upper right", fontsize=10)
    return fig


def plot_pressure_with_states(pressures, fis_results, fis_result_nofuzzys, col, title="Leakage Detection Timeline"):
    state_colors = {
        "Noise": "#A0A0A0",
        "Leak": "#E74C3C",
        "End": "#3498DB",
    }
    pressure = pressures[col]
    fis_result = fis_results[col]
    fis_result_nofuzzy = fis_result_nofuzzys[col]
    fig, ax1 = plt.subplots(figsize=(16, 6), dpi=150)
    ax2 = ax1.twinx()

    ax1.plot(pressure.index, pressure.values, color="tab:blue", linewidth=1, label="Pressure")
    ax1.set_ylabel("Pressure", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.set_xlabel("Time")
    ax1.grid(True, linestyle="--", alpha=0.3)
    for i in range(len(fis_result) - 1):
        t0 = fis_result.index[i]
        t1 = fis_result.index[i + 1]
        state = fis_result["state"].iloc[i]
        color = state_colors.get(state, "#CCCCCC")
        ax1.axvspan(t0, t1, color=color, alpha=0.25, lw=0, zorder=0)

    cusum = fis_result["accumulated_leak_pressure"].cumsum()
    cusum_nofuzzy = fis_result_nofuzzy["accumulated_leak_pressure"].cumsum()
    ax2.plot(cusum.index, cusum.values, color="tab:red", linestyle="-", linewidth=2, label="Accumulation (MTD-FI)")
    ax2.plot(cusum_nofuzzy.index, cusum_nofuzzy.values, color="tab:orange", linestyle="-", linewidth=2, label="Accumulation (CUSUM)")
    ax2.set_ylabel("Cumulative Error", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    detection_days = fis_result.index[fis_result["alarm_flag"] == True]
    detection_days_nofuzzy = fis_result_nofuzzy.index[fis_result_nofuzzy["alarm_flag"] == True]
    for t in detection_days:
        if t in cusum.index:
            ax2.scatter(t, cusum.loc[t], color="tab:red", s=150, marker="*", edgecolors="black", zorder=5)
    for t in detection_days_nofuzzy:
        if t in cusum_nofuzzy.index:
            ax2.scatter(t, cusum_nofuzzy.loc[t], color="tab:orange", s=50, marker="D", edgecolors="black", zorder=5)

    handles = [
        Line2D([0], [0], color="tab:blue", lw=1, label="Pressure"),
        Line2D([0], [0], color="tab:red", lw=2, linestyle="-", label="Accumulation (SFLI)"),
        Line2D([0], [0], color="tab:orange", lw=2, linestyle="-", label="Accumulation (CUSUM)"),
        Line2D([0], [0], marker="*", color="tab:red", lw=0, markersize=16, label="Detection (SFLI)", markeredgecolor="black"),
        Line2D([0], [0], marker="D", color="tab:orange", lw=0, markersize=8, label="Detection (CUSUM)", markeredgecolor="black"),
    ]
    for state, c in state_colors.items():
        handles.append(Line2D([0], [0], color=c, lw=6, alpha=0.4, label=state))
    ax2.legend(handles=handles, loc="upper right")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=45)
    fig.tight_layout()
    return fig
