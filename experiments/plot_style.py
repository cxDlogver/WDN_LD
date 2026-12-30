"""Shared figure style, helpers and saving utilities for experiment notebooks."""

import logging
import re
from functools import wraps
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.text import Text
from matplotlib.textpath import TextPath
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Affine2D


colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple', 'tab:brown', 'tab:pink', 'tab:gray', 'tab:olive', 'tab:cyan']
hexs = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
    '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'
]

blue, orange, green = "tab:blue", "tab:orange", "tab:green"
raw_lw, mean_lw, raw_alpha = 1.5, 2.0, 0.5
font = ["Times New Roman", "SimSun", "DejaVu Sans"]
chart_style = {
    "font.family": font, "font.size": 16, "mathtext.fontset": "stix",
    "figure.figsize": (12, 5), "figure.dpi": 300, "savefig.dpi": 300,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.labelsize": 16, "axes.titlesize": 16, "axes.titlepad": 8,
    "axes.unicode_minus": False, "axes.linewidth": 0.8, "axes.edgecolor": "black",
    "axes.axisbelow": True, "axes.grid": True, "grid.linestyle": "--",
    "grid.linewidth": 0.8, "grid.alpha": 0.4, "lines.linewidth": raw_lw,
    "xtick.labelsize": 16, "ytick.labelsize": 16,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 3.5, "ytick.major.size": 3.5,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "legend.fontsize": 12, "legend.frameon": True, "legend.framealpha": 0.9,
    "legend.facecolor": "white", "legend.edgecolor": "0.8",
    "savefig.bbox": None, "pdf.fonttype": 42, "ps.fonttype": 42,
}


def with_chart_style(func):
    """Run a plotting function inside the shared chart style context."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        with plt.rc_context(chart_style):
            return func(*args, **kwargs)
    return wrapper


def require_fonts():
    """Ensure the SimSun font used by paper figures is available."""
    from matplotlib import font_manager

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    if "SimSun" not in fonts:
        raise RuntimeError("请安装宋体（SimSun）并重启内核。")


def draw_plot(data, title=""):
    """Plot a time series frame or series and return its figure."""
    ax = data.plot(figsize=(12, 6), title=title)
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Value")
    ax.grid(True)
    return ax.figure


def paper_legend(fig, ax=None, *, handles=None, ncol=None):
    """同一张图共用顶部图例，给曲线留出完整的绘图区。"""
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    else:
        labels = [h.get_label() for h in handles]
    return fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.998),
                      ncol=ncol or len(handles), borderaxespad=0.3,
                      handlelength=1.8, handletextpad=0.5, columnspacing=1.1)


def comparison_grid(rows=2):
    """左列 AB 区，右列 C 区。双行面板增加高度，字号保持不变。"""
    fig, axes = plt.subplots(rows, 2, figsize=(12, 8.2 if rows == 2 else 5))
    fig.subplots_adjust(left=0.098, right=0.974, wspace=0.30, hspace=0.43,
                        top=0.87 if rows == 2 else 0.79, bottom=0.112 if rows == 2 else 0.19)
    return fig, axes


def daily_axis(ax, dates, ylabel, title="", xlabel="", ticks=7):
    """Configure a daily axis while keeping every date position intact."""
    dates = pd.DatetimeIndex(dates)
    expected = pd.date_range(dates[0], dates[-1], freq="D")
    if not dates.equals(expected):
        raise ValueError("日序列存在日期缺口或重复日期。")
    positions = np.linspace(0, len(dates) - 1, ticks).round().astype(int)
    ax.set_xticks(dates[positions])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.set(xlim=(dates[0], dates[-1]), xlabel=xlabel, ylabel=ylabel)
    if title:
        ax.set_title(title, loc="left")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.margins(y=0.10)


def bold_chinese(event):
    """Draw a matching vector outline for Chinese labels without changing text."""
    renderer = event.renderer
    for label in event.canvas.figure.findobj(Text):
        if not label.get_visible() or not re.search(r"[\u3400-\u9fff]", label.get_text()):
            continue
        prop = label.get_fontproperties()
        size = prop.get_size_in_points()
        x, y = label.get_transform().transform(label.get_unitless_position())
        _, lines, _ = label._get_layout(renderer)
        gc = renderer.new_gc()
        gc.set_foreground(label.get_color())
        gc.set_linewidth(size * 0.036)
        gc.set_joinstyle("round")
        try:
            for line, _, dx, dy in lines:
                for match in re.finditer(r"[\u3400-\u9fff]+", line):
                    before = line[:match.start()]
                    offset = renderer.get_text_width_height_descent(before, prop, False)[0] if before else 0
                    path = TextPath((0, 0), match.group(), size=size, prop={"family": "SimSun"})
                    transform = (Affine2D().scale(renderer.points_to_pixels(1))
                                 .translate(offset, 0).rotate_deg(label.get_rotation())
                                 .translate(x + dx, y + dy))
                    renderer.draw_path(gc, path, transform)
        finally:
            gc.restore()


def save_chart(fig, directory, name):
    """Save a figure as PNG and PDF and close it; return the PNG path."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fig.canvas.mpl_connect("draw_event", bold_chinese)
    options = dict(dpi=chart_style["savefig.dpi"])
    png_path = directory / f"{name}.png"
    fig.savefig(png_path, **options)

    def keep_font_message(record):
        return not record.getMessage().startswith(("MERG NOT subset", "meta NOT subset"))

    logger = logging.getLogger("fontTools.subset")
    logger.addFilter(keep_font_message)
    try:
        fig.savefig(directory / f"{name}.pdf", **options)
    finally:
        logger.removeFilter(keep_font_message)
        plt.close(fig)
    return png_path
