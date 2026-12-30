"""Network, single-centroid and event-distance figures with explicit inputs."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wntr
from matplotlib.lines import Line2D

from wdn_ld.experiments.plot_style import blue, hexs, orange, with_chart_style
from wdn_ld.paths import network_path


def _link_midpoint(wn, pipe):
    link = wn.get_link(pipe)
    start = link.start_node.coordinates
    end = link.end_node.coordinates
    return np.array([(start[0] + end[0]) / 2, (start[1] + end[1]) / 2])


@with_chart_style
def plot_network(wn, leak_pipes, sensors=(), *, highlight_all=True, show_facilities=True, show_legend=True):
    """Plot the L-Town network with leak pipes, sensors and optional facility markers."""
    node_value = wn.node_name_list
    area_c_nodes = []
    for node in node_value:
        item = wn.get_node(node)
        if hasattr(item, "elevation") and item.elevation is not None and item.elevation > 50:
            area_c_nodes.append(node)
    area_ab_nodes = [node for node in node_value if node not in area_c_nodes]
    node_attr = {node: 0 for node in area_ab_nodes}
    node_attr.update({node: 1 for node in area_c_nodes})
    pipes = list(leak_pipes)
    link_attr = {pipe: 0 for pipe in (pipes if highlight_all else pipes[:1])}

    fig, ax = plt.subplots(figsize=(12, 8), dpi=200)
    wntr.graphics.plot_network(
        wn=wn,
        link_attribute=link_attr or None,
        link_cmap=[hexs[3]],
        link_width=3,
        node_attribute=node_attr,
        node_cmap=[hexs[0], hexs[2]],
        node_size=20,
        node_alpha=0.7,
        add_colorbar=False,
        ax=ax,
        show_plot=False,
    )
    if highlight_all is False and pipes:
        point = _link_midpoint(wn, pipes[0])
        ax.scatter(*point, color=hexs[3], s=150, marker="*", zorder=5, edgecolor="black", linewidths=1)

    if show_facilities:
        for node in sensors:
            pos = wn.get_node(node).coordinates
            ax.scatter(pos[0], pos[1], color=hexs[1], s=100, marker="o", zorder=5,
                       edgecolor="black", linewidths=1)
            ax.text(pos[0] + 10, pos[1] + 10, node, fontsize=10, weight="bold")
        for node, marker, color in (("R1", "s", hexs[4]), ("R2", "s", hexs[4]), ("T1", "^", hexs[5])):
            if node in wn.node_name_list:
                pos = wn.get_node(node).coordinates
                ax.scatter(pos[0], pos[1], color=color, s=100, marker=marker, zorder=5,
                           edgecolor="black", linewidths=1)
        if "PUMP_1" in wn.link_name_list:
            pos = _link_midpoint(wn, "PUMP_1")
            ax.scatter(*pos, color=hexs[6], s=150, marker="*", zorder=5, edgecolor="black", linewidths=1)

    if show_legend:
        handles = [
            Line2D([], [], color=hexs[0], marker="o", linestyle="None", markersize=10, label="Area AB"),
            Line2D([], [], color=hexs[2], marker="o", linestyle="None", markersize=10, label="Area C"),
            Line2D([], [], color=hexs[3], linestyle="-", markersize=10, label="Leak Pipe"),
        ]
        if show_facilities:
            handles += [
                Line2D([], [], color=hexs[4], marker="s", linestyle="None", markersize=10, label="Reservoir node"),
                Line2D([], [], color=hexs[5], marker="^", linestyle="None", markersize=10, label="Tank node"),
                Line2D([], [], color=hexs[6], marker="*", linestyle="None", markersize=10, label="Pump link"),
                Line2D([], [], color=hexs[1], marker="o", linestyle="None", markersize=10, label="Sensor node"),
            ]
        ax.legend(handles=handles, loc="upper center", fontsize=15, frameon=True,
                  facecolor="white", borderaxespad=0.5, handletextpad=0.4)
    fig.tight_layout()
    return fig


def plot_leak_and_detection_with_distance(
    ax, leak_data, leak_center_all, detection_correction, pipe_coord, year, title=""
):
    colors = {}
    columns = [col.split("_")[0] for col in leak_data.columns]
    leak_lines = []
    distance_lines = []
    for column in columns:
        line, = ax.plot(leak_data.index, leak_data[column], label=f"{column} demand", linewidth=1.5)
        colors[column] = line.get_color()
        leak_lines.append(line)

    for index in detection_correction.index:
        record = detection_correction.loc[index]
        if pd.to_datetime(record["start_time"]).year == year:
            pipe = record["pipe"]
            start = pd.to_datetime(record["start_time"])
            detect = pd.to_datetime(record["detection_time"])
            if pipe in columns:
                mask = (leak_data.index >= start) & (leak_data.index <= detect)
                ax.fill_between(leak_data.index[mask], leak_data[pipe][mask].to_numpy(dtype=float),
                                color=colors[pipe], alpha=0.25)
                ax.axvline(start, color=colors[pipe], linestyle="-.", linewidth=1)
                ax.axvline(detect, color=colors[pipe], linestyle="--", linewidth=1.5)

    ax2 = ax.twinx()
    for pipe in columns:
        px, py = pipe_coord.loc[pipe, "x"], pipe_coord.loc[pipe, "y"]
        distance = np.sqrt((leak_center_all["x_center"] - px) ** 2
                           + (leak_center_all["y_center"] - py) ** 2)
        line2, = ax2.plot(leak_center_all["time"], distance, marker="o", markersize=5,
                          linestyle=":", linewidth=1.5,
                          label=f"{pipe} distance to center", color=colors[pipe], alpha=0.7)
        distance_lines.append(line2)
    ax.set_xlabel("Time")
    ax.set_ylabel("Leakage demand (L/h)")
    ax2.set_ylabel("Distance to leak center (m)")
    ax.grid(True, linestyle="--", alpha=0.4, linewidth=0.4)
    start_line = Line2D([], [], color="black", linestyle="-.", linewidth=1, label="Leak start (truth)")
    detect_line = Line2D([], [], color="black", linestyle="--", linewidth=1, label="Detection time")
    ax.legend(handles=leak_lines + distance_lines + [start_line, detect_line],
              loc="upper right", fontsize=12, ncol=1)
    if title:
        ax.set_title(title)
    return ax


@with_chart_style
def plot_pipe_detection(leak_pipe, pipe_values, time, leakage_center, title="", wn=None):
    if wn is None:
        wn = wntr.network.WaterNetworkModel(str(network_path("L-TOWN_v2_Model.inp")))
    pipe_value = pipe_values[time]
    pipe_value = pipe_value[pipe_value > 0]
    if pipe_value.empty:
        raise ValueError("No positive pipe probabilities to plot for the selected time")
    span = pipe_value.max() - pipe_value.min()
    pipe_value = (pipe_value - pipe_value.min()) / span if span else pipe_value * 0 + 1.0
    cmap = plt.get_cmap("coolwarm")
    link_attr = pipe_value.to_dict()
    marked = leakage_center.loc[leakage_center["time"] == time, ["x_center", "y_center"]]
    if len(marked) != 1:
        raise ValueError(f"Expected a unique centroid on {time}")

    fig, ax = plt.subplots(figsize=(8, 6), dpi=200)
    wntr.graphics.plot_network(
        wn=wn,
        link_attribute=link_attr,
        link_cmap=cmap,
        link_width=2,
        node_size=5,
        node_alpha=0.3,
        add_colorbar=False,
        ax=ax,
        show_plot=False,
    )
    leak_pos = _link_midpoint(wn, leak_pipe)
    center_pos = marked.iloc[0].to_numpy(dtype=float)
    ax.scatter(*leak_pos, color="tab:orange", s=100, marker="*", zorder=5)
    ax.scatter(*center_pos, color="tab:red", s=100, marker="^", zorder=5)
    leak_handle = Line2D([], [], color="tab:orange", marker="*", linestyle="None",
                         markersize=10, label="True Leak Pipe")
    center_handle = Line2D([], [], color="tab:red", marker="^", linestyle="None",
                           markersize=10, label="Detected Leak Center")
    ax.legend(handles=[leak_handle, center_handle], loc="upper right", fontsize=12,
              frameon=True, facecolor="white", borderaxespad=0.5, handletextpad=0.4)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig


@with_chart_style
def plot_leakage_centers(wn, locations, sensors=(), leak_pipes=()):
    """Plot estimated single-centroid positions by zone without truth overlay."""
    node_attr = {
        node: 1 if hasattr(wn.get_node(node), "elevation")
        and wn.get_node(node).elevation is not None
        and wn.get_node(node).elevation > 50 else 0
        for node in wn.node_name_list
    }
    fig, ax = plt.subplots(figsize=(12, 8), dpi=200)
    wntr.graphics.plot_network(
        wn=wn,
        node_attribute=node_attr,
        node_cmap=["#d9d9d9", "#bfbfbf"],
        node_size=8,
        node_alpha=0.7,
        link_width=0.8,
        link_alpha=0.5,
        add_colorbar=False,
        ax=ax,
        show_plot=False,
    )
    if leak_pipes:
        for pipe in leak_pipes:
            point = _link_midpoint(wn, pipe)
            ax.scatter(*point, facecolor="none", edgecolor="black", s=45, marker="s", zorder=4, linewidths=0.7)
    zone_colors = {"AB": blue, "C": orange}
    for zone, frame in locations.items():
        if frame is None or frame.empty:
            continue
        ax.scatter(frame["x_center"], frame["y_center"], s=55, alpha=0.8,
                   color=zone_colors.get(zone, "tab:green"), edgecolors="black", linewidths=0.4,
                   label=f"DMA {zone} 重心", zorder=5)
    for sensor in sensors:
        pos = wn.get_node(sensor).coordinates
        ax.scatter(pos[0], pos[1], color=hexs[1], s=35, marker="o", zorder=4, edgecolors="black", linewidths=0.4)
    ax.legend(loc="upper center", fontsize=12, frameon=True, facecolor="white")
    fig.tight_layout()
    return fig


@with_chart_style
def plot_alarm_example(wn, probabilities, center, selected_pipes, *, leak_pipe=None, title=""):
    """Plot one alarm day's candidate pipe weights and estimated centroid."""
    positive = probabilities[probabilities > 0]
    if positive.empty:
        raise ValueError("No candidate pipes with positive weight for the selected alarm")
    span = positive.max() - positive.min()
    normalized = (positive - positive.min()) / span if span else positive * 0 + 1.0
    fig, ax = plt.subplots(figsize=(8, 6), dpi=200)
    wntr.graphics.plot_network(
        wn=wn,
        link_attribute=normalized.to_dict(),
        link_cmap=plt.get_cmap("coolwarm"),
        link_width=2.5,
        node_size=5,
        node_alpha=0.25,
        add_colorbar=True,
        link_colorbar_label="Pipe weight",
        ax=ax,
        show_plot=False,
    )
    for pipe in selected_pipes:
        point = _link_midpoint(wn, pipe)
        ax.scatter(*point, facecolor="none", edgecolor="black", s=60, marker="o", zorder=4, linewidths=0.8)
    if center is not None:
        ax.scatter(center[0], center[1], color="tab:red", s=160, marker="*", zorder=6,
                   edgecolor="black", linewidths=0.8, label="Estimated centroid")
    handles = [Line2D([], [], marker="o", color="w", markerfacecolor="none",
                      markeredgecolor="black", markersize=9, linestyle="None", label="聚集管段")]
    if center is not None:
        handles.append(Line2D([], [], marker="*", color="tab:red", markeredgecolor="black",
                              markersize=14, linestyle="None", label="估计重心"))
    if leak_pipe is not None:
        point = _link_midpoint(wn, leak_pipe)
        ax.scatter(*point, color="tab:orange", s=110, marker="^", zorder=5,
                   edgecolor="black", linewidths=0.8)
        handles.append(Line2D([], [], marker="^", color="tab:orange", markeredgecolor="black",
                              markersize=10, linestyle="None", label="真实漏管"))
    ax.legend(handles=handles, loc="upper right", fontsize=11, frameon=True, facecolor="white")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig


@with_chart_style
def plot_event_distances(center_tables, threshold=300.0):
    """Plot finite active-leak distances to the estimated centroid and the threshold."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200, sharey=True)
    for col, zone in enumerate(("AB", "C")):
        ax = axes[col]
        table = center_tables.get(zone)
        if table is not None and not table.empty:
            known = {"time", "x_center", "y_center", "distance", "pipe", "min_pipe"}
            pipe_columns = [column for column in table.columns if column not in known]
            times, distances, hits = [], [], []
            for row in table.itertuples(index=False):
                for pipe in pipe_columns:
                    value = getattr(row, pipe)
                    if np.isfinite(value):
                        times.append(pd.to_datetime(row.time))
                        distances.append(float(value))
                        hits.append(float(value) < threshold)
            if times:
                hits = np.asarray(hits, dtype=bool)
                ax.scatter(np.asarray(times)[hits], np.asarray(distances)[hits],
                           color=blue, s=45, label=f"命中（< {threshold:.0f} m）", zorder=4)
                ax.scatter(np.asarray(times)[~hits], np.asarray(distances)[~hits],
                           color="tab:red", s=45, marker="x", label=f"未命中（≥ {threshold:.0f} m）", zorder=4)
        ax.axhline(threshold, color="black", ls="--", lw=1.2)
        ax.set_title(f"({'ab'[col]}) DMA {zone} 活跃泄漏管段到重心的距离", loc="left")
        ax.set_xlabel("报警日期")
        if col == 0:
            ax.set_ylabel("距离 (m)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", labelrotation=30)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    return fig
