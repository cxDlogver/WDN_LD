"""Hydraulic measurement and DHFC figures with explicit data inputs."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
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
    raw_alpha,
    raw_lw,
)


def plot_leak_demand(leak_demand_daily, pipes, pipe_zone):
    with plt.rc_context(chart_style):
        fig, ax = plt.subplots()
        fig.subplots_adjust(left=0.095, right=0.965, top=0.79, bottom=0.19)
        for k, pipe in enumerate(pipes):
            ax.plot(leak_demand_daily.index, leak_demand_daily[pipe], lw=raw_lw,
                    ls="-" if k < 10 else "--", label=f"{pipe} ({pipe_zone[pipe]})")
        daily_axis(ax, leak_demand_daily.index, "日均漏量 (m³/h)", "", "2018 年日期 (月-日)")
        paper_legend(fig, ax, ncol=7)
    return fig


def plot_flow_comparison(leak_daily, clean_daily, diff_daily):
    with plt.rc_context(chart_style):
        fig, axes = comparison_grid()
        for col, zone in enumerate(("AB", "C")):
            ax = axes[0, col]
            ax.plot(leak_daily.index, leak_daily[zone], color=blue, lw=mean_lw, label="有漏工况")
            ax.plot(clean_daily.index, clean_daily[zone], color=orange, lw=mean_lw, label="无漏工况")
            daily_axis(ax, leak_daily.index, "日均流量 (m³/h)" if col == 0 else "",
                       f"({'ab'[col]})  DMA {zone} 流量", "", ticks=5)
            ax = axes[1, col]
            ax.plot(diff_daily.index, diff_daily[zone], color=blue, lw=mean_lw)
            daily_axis(ax, diff_daily.index, "日均流量差 (m³/h)" if col == 0 else "",
                       f"({'cd'[col]})  DMA {zone} 流量差", "2018 年日期 (月-日)", ticks=5)
        paper_legend(fig, axes[0, 0])
    return fig


def plot_pressure_comparison(leak_daily, clean_daily, diff_daily, *, units="2018"):
    with plt.rc_context(chart_style):
        fig, axes = comparison_grid()
        for col, zone in enumerate(("AB", "C")):
            ax = axes[0, col]
            ax.plot(leak_daily.index, leak_daily[zone], color=blue, lw=mean_lw, label="有漏工况")
            ax.plot(clean_daily.index, clean_daily[zone], color=orange, lw=mean_lw, label="无漏工况")
            daily_axis(ax, leak_daily.index, "日均压力水头 (m)" if col == 0 else "",
                       f"({'ab'[col]})  DMA {zone} 压力", "", ticks=5)
            ax = axes[1, col]
            ax.plot(diff_daily.index, diff_daily[zone], color=blue, lw=mean_lw)
            daily_axis(ax, diff_daily.index, "日均压力差 (m)" if col == 0 else "",
                       f"({'cd'[col]})  DMA {zone} 压力差", f"{units} 年日期 (月-日)", ticks=5)
        paper_legend(fig, axes[0, 0])
    return fig


def plot_calibration_relation(calibration_details, representatives):
    with plt.rc_context(chart_style):
        fig, axes = comparison_grid()
        for col, zone in enumerate(representatives):
            details = calibration_details[zone]
            reference = details["reference_pump_flow"].resample("D").mean()
            calibration = details["calibration_pump_flow"].resample("D").mean()
            flow_diff_daily = details["pump_flow_diff"].resample("D").mean()
            ax = axes[0, col]
            ax.plot(reference.index, reference, color=blue, lw=mean_lw, label="无漏基线泵流量")
            ax.plot(calibration.index, calibration, color=orange, lw=mean_lw, label="校准场景泵流量")
            ax.plot(flow_diff_daily.index, flow_diff_daily, color=green, lw=mean_lw, label="泵流量差")
            daily_axis(ax, reference.index, "日均泵流量 (m³/h)" if col == 0 else "",
                       f"({'ab'[col]})  DMA {zone} 校准泵流量", "", ticks=5)
            ax = axes[1, col]
            sensor = representatives[zone]
            x = details["pump_flow_diff"]
            y = details["pressure_diff"][sensor]
            ax.scatter(x, y, s=7, alpha=raw_alpha, linewidths=0, color=blue, rasterized=True)
            ax.set(xlabel="泵流量差 (m³/h)", ylabel="压力差 (m)" if col == 0 else "",
                   title=f"({'cd'[col]})  DMA {zone} 流量差与压力差（{sensor}）")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        paper_legend(fig, axes[0, 0])
    return fig


def plot_calibration_fit(calibration_details, representatives):
    with plt.rc_context(chart_style):
        fig, axes = comparison_grid()
        for col, zone in enumerate(representatives):
            details = calibration_details[zone]
            sensor = representatives[zone]
            observed = details["pressure_diff"][sensor].resample("D").mean()
            predicted = details["predicted_pressure_diff"][sensor].resample("D").mean()
            ax = axes[0, col]
            ax.plot(observed.index, observed, color=blue, lw=mean_lw, label="校准压力差（观测）")
            ax.plot(predicted.index, predicted, color=orange, lw=mean_lw, ls="--", label="模型预测泵响应")
            daily_axis(ax, observed.index, "日均压力差 (m)" if col == 0 else "",
                       f"({'ab'[col]})  DMA {zone} 校准拟合（{sensor}）", "", ticks=5)
            ax = axes[1, col]
            test_index = details["test_index"]
            subset = test_index if len(test_index) else details["train_index"]
            sample_label = "测试集" if len(test_index) else "训练集"
            pair = pd.concat({
                "observed": details["pressure_diff"][sensor],
                "predicted": details["predicted_pressure_diff"][sensor],
            }, axis=1).loc[subset].dropna()
            ax.scatter(pair["observed"], pair["predicted"], s=12, alpha=raw_alpha, linewidths=0, color=blue, rasterized=True)
            limits = [pair.min().min(), pair.max().max()]
            ax.plot(limits, limits, color="0.35", lw=1, ls="--", zorder=0, label="y = x")
            ax.set(xlabel="校准压力差 (m)", ylabel="预测泵响应 (m)" if col == 0 else "",
                   title=f"({'cd'[col]})  DMA {zone} {sample_label}观测与预测（{sensor}）")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        paper_legend(fig, axes[0, 0])
    return fig


def pump_pdp_ice(details, sensor, show_n=100):
    """以等间距选取的校准时刻为背景，只替换当前泵流量差，保留前 47 步的联合历史。"""
    model = details["models"][sensor]
    flow = details["pump_flow_diff"]
    if model.n_features_in_ != 48 or not flow.index.to_series().diff().dropna().eq(pd.Timedelta("15min")).all():
        raise ValueError("图 6 需要连续的 15 分钟采样和 48 维泵流量差。")
    windows = pd.DataFrame(
        np.lib.stride_tricks.sliding_window_view(flow.to_numpy(), 48)[:, ::-1],
        index=flow.index[47:],
    )
    background = details["test_index"]
    if not len(background):
        background = details["train_index"]
    # Sample the full period uniformly so the ICE matrix stays bounded.
    selected = np.linspace(0, len(background) - 1, min(3500, len(background)), dtype=int)
    test = windows.loc[background[selected]]
    train_q = flow.loc[details["train_index"]].to_numpy()
    X = test.to_numpy(dtype=np.float32)
    np.testing.assert_allclose(
        model.predict(X),
        details["predicted_pressure_diff"].loc[test.index, sensor],
        rtol=1e-9,
        atol=1e-10,
    )

    cuts = np.unique(np.concatenate([t.tree_.threshold[t.tree_.feature == 0] for t in model.estimators_]))
    upper = cuts.astype(np.float32)
    above = upper.astype(float) > cuts
    upper[above] = np.nextafter(upper[above], np.float32(-np.inf))
    lo, hi = np.float32(train_q.min()), np.float32(train_q.max())
    grid = np.unique(np.r_[lo, upper[(upper >= lo) & (upper < hi)], np.float32(0), hi])

    histories, inverse, counts = np.unique(X[:, 1:], axis=0, return_inverse=True, return_counts=True)
    ice = np.empty((len(histories), len(grid)))
    batch = max(1, 100000 // len(grid))
    for start in range(0, len(histories), batch):
        h = histories[start:start + batch]
        data = np.empty((len(h), len(grid), 48), dtype=np.float32)
        data[:, :, 0] = grid
        data[:, :, 1:] = h[:, None, :]
        ice[start:start + len(h)] = model.predict(data.reshape(-1, 48)).reshape(len(h), -1)
    pdp = np.average(ice, axis=0, weights=counts)
    for j in [0, np.searchsorted(grid, 0), len(grid) - 1]:
        probe = X.copy()
        probe[:, 0] = grid[j]
        np.testing.assert_allclose(pdp[j], model.predict(probe).mean(), atol=1e-10)

    rng = np.random.default_rng(42)
    chosen = np.sort(rng.choice(len(test), size=min(show_n, len(test)), replace=False))
    curves = pd.DataFrame(
        ice[inverse[chosen]].T,
        index=pd.Index(grid.astype(float), name="当前泵流量差 (m³/h)"),
        columns=test.index[chosen].strftime("ICE %Y-%m-%d %H:%M"),
    )
    curves.insert(0, "PDP", pdp)
    freq, edges = np.histogram(train_q, bins=np.arange(-46, 47, 4))
    if freq.sum() != len(train_q):
        raise ValueError("训练流量差超出图 6 的分箱范围。")
    support = pd.DataFrame({
        "箱中心 (m³/h)": (edges[:-1] + edges[1:]) / 2,
        "训练样本数": freq,
        "占比 (%)": 100 * freq / len(train_q),
    })
    summary = {
        "背景时刻数": len(test),
        "绘制的 ICE 条数": len(chosen),
        "PDP 最小值 (m)": pdp.min(),
        "PDP 最大值 (m)": pdp.max(),
        "PDP 极差 (m)": np.ptp(pdp),
    }
    return curves, support, summary


def plot_pump_pdp_ice(rf_curves, rf_support, representatives):
    with plt.rc_context(chart_style):
        fig, axes = plt.subplots(2, 2, figsize=(12, 6.6), sharex="col",
                                 gridspec_kw={"height_ratios": [3.2, 1]})
        fig.subplots_adjust(left=0.098, right=0.974, top=0.84, bottom=0.15, wspace=0.30, hspace=0.12)
        scale = max(1.2, max(np.abs(frame.to_numpy()).max() for frame in rf_curves.values()) * 1.06)
        for col, (zone, sensor) in enumerate(representatives.items()):
            ax, hist = axes[:, col]
            curves, support = rf_curves[zone], rf_support[zone]
            ax.step(curves.index, curves.iloc[:, 1:].to_numpy(), where="pre",
                    color=blue, alpha=raw_alpha, lw=raw_lw)
            ax.step(curves.index, curves["PDP"], where="pre", color=orange, lw=mean_lw, zorder=4)
            ax.set_title(f"({'ab'[col]})  DMA {zone}（{sensor}）", loc="left")
            ax.set_ylabel("预测压力差 (m)")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.set_ylim(-scale, scale)
            ax.tick_params(axis="x", length=0)

            hist.bar(support["箱中心 (m³/h)"], support["占比 (%)"], width=3.5, color=blue, alpha=0.75)
            hist.set(xlim=(-48, 48), xticks=[-44, -22, 0, 22, 44], ylim=(0, 100), yticks=[0, 50, 100],
                     xlabel="当前泵流量差 (m³/h)", ylabel="样本占比 (%)")
            occupied = set(support.loc[support["训练样本数"] > 0, "箱中心 (m³/h)"])
            for center, pct in zip(support["箱中心 (m³/h)"], support["占比 (%)"]):
                if pct > 0:
                    align = "left" if center - 4 in occupied else "center"
                    if center == 0 and center + 4 in occupied:
                        align = "right"
                    pos = -44.7 if center == -44 and -40 in occupied else np.clip(center, -43.5, 43.5)
                    hist.text(pos, pct + 2, f"{pct:.1f}", ha=align, va="bottom", fontsize=12)
        handles = [Line2D([], [], color=blue, alpha=raw_alpha, lw=raw_lw, label="个体条件期望（ICE）"),
                   Line2D([], [], color=orange, lw=mean_lw, label="偏依赖（PDP）")]
        paper_legend(fig, handles=handles)
    return fig


def plot_pressure_features(feature_details, representatives):
    with plt.rc_context(chart_style):
        fig, axes = comparison_grid(rows=1)
        for col, (zone, sensor) in enumerate(representatives.items()):
            raw_daily = feature_details["raw_pressure_diff"][sensor].resample("D").mean()
            pred_daily = feature_details["predicted_pump_response"][sensor].resample("D").mean()
            corr_daily = feature_details["corrected_pressure_diff"][sensor].resample("D").mean()
            ax = axes[col]
            ax.plot(raw_daily.index, raw_daily, color=blue, lw=mean_lw, label="原始压力差")
            ax.plot(pred_daily.index, pred_daily, color=green, lw=raw_lw, ls="--", label="预测泵响应")
            ax.plot(corr_daily.index, corr_daily, color=orange, lw=mean_lw, label="修正压力差")
            daily_axis(ax, raw_daily.index, "日均压力差 (m)" if col == 0 else "",
                       f"({'ab'[col]})  DMA {zone} 年度压力特征（{sensor}）", "2018 年日期 (月-日)", ticks=5)
        paper_legend(fig, axes[0])
    return fig
