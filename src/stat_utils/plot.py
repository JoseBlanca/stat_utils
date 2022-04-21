import math

import numpy

from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib


class _Figure:
    def __init__(self, fig_size=None):
        self._fig = Figure(figsize=fig_size)
        self._canvas = FigureCanvas(
            self._fig
        )  # Don't remove it or savefig will fail later

    def save_fig(self, path):
        self._fig.savefig(path)


class SimpleFigure(_Figure):
    def __init__(self, fig_size=None):
        super().__init__(fig_size=fig_size)
        self._axes = self._fig.add_subplot(111)

    @property
    def axes(self):
        return self._axes


class FigureWithSeveralAxes(_Figure):
    def __init__(self, n_cols, n_rows, fig_size=None):
        super().__init__(fig_size=fig_size)
        axess = self._fig.subplots(nrows=n_rows, ncols=n_cols)

        if n_rows == 1 and n_cols == 1:
            axess = [[axess]]
        elif n_rows == 1:
            axess = [list(axess)]
        elif n_cols == 1:
            axess = [[axes] for axes in axess]
        else:
            axess = [list(axess_in_row) for axess_in_row in axess]

        self._axess = axess

    def get_axes(self, row_idx, col_idx):
        return self._axess[row_idx][col_idx]


class SharedXFigure(_Figure):
    def __init__(self, num_axes, fig_size=None, sharey=False):
        super().__init__(fig_size=fig_size)
        self._axess = self._fig.subplots(
            nrows=num_axes, ncols=1, sharex=True, sharey=sharey
        )

    def get_axes(self, idx):
        return self._axess[idx]


class GeneralFigure(_Figure):
    def __init__(self, fig_size=None):
        super().__init__(fig_size=fig_size)
        self.axess = {}

    def add_axes(
        self,
        axes_id=None,
        row_idx=0,
        col_idx=0,
        left_margin=0.1,
        right_margin=0.02,
        top_margin=0.02,
        bottom_margin=0.07,
        axes_col_widths=None,
        axes_row_heights=None,
        projection=None,
        zorder=1,
    ):

        if axes_col_widths is None:
            axes_col_widths = [1]

        if axes_row_heights is None:
            axes_row_heights = [1]

        if isinstance(row_idx, int):
            row_idx = slice(row_idx, row_idx + 1)
        if isinstance(col_idx, int):
            col_idx = slice(col_idx, col_idx + 1)

        axes_col_widths = [width / sum(axes_col_widths) for width in axes_col_widths]
        axes_row_heights = [
            height / sum(axes_row_heights) for height in axes_row_heights
        ]
        assert math.isclose(sum(axes_col_widths), 1)
        assert math.isclose(sum(axes_row_heights), 1)

        this_axes_width = sum(axes_col_widths[col_idx])
        prev_cols_width = sum(axes_col_widths[: col_idx.start])
        next_cols_width = sum(axes_col_widths[col_idx.stop :])

        this_axes_height = sum(axes_row_heights[row_idx])
        prev_rows_height = sum(axes_row_heights[: row_idx.start])
        next_rows_height = sum(axes_row_heights[row_idx.stop :])

        left_margin = left_margin * this_axes_width
        right_margin = right_margin * this_axes_width
        top_margin = top_margin * this_axes_height
        bottom_margin = bottom_margin * this_axes_height

        left = prev_cols_width + left_margin
        bottom = next_rows_height + bottom_margin
        width = this_axes_width - left_margin - right_margin
        height = this_axes_height - top_margin - bottom_margin

        axes = self._fig.add_axes(
            (left, bottom, width, height), projection=projection, zorder=zorder
        )

        if axes_id is None:
            axes_id = len(self.axess)
        self.axess[axes_id] = axes

        return axes


def plot_hist(values, axes, n_bins=20, range_=None):
    if range_ is None:
        range_ = numpy.nanmin(values), numpy.nanmax(values)

    bin_edges = numpy.linspace(range_[0], range_[1], num=n_bins)

    axes.hist(values, bins=bin_edges)


def plot_hist_fig(values, plot_path, n_bins=20, range_=None):
    fig = SimpleFigure()

    plot_hist(values, fig.axes, n_bins=n_bins, range_=range_)

    fig.save_fig(plot_path)


def set_y_label(axes, label):
    axes.set_ylabel(label)


def set_x_label(axes, label):
    axes.set_xlabel(label)


def set_x_ticks(axes, x_poss, labels, rotation=45, ha="right"):
    axes.set_xticklabels(labels, rotation=rotation, ha=ha)
    axes.set_xticks(x_poss)


def set_x_ticks_format(axes, rotation=45, ha="right"):
    for tick in axes.get_xticklabels():
        tick.set_rotation(rotation)
        tick.set_ha(ha)


def set_y_axis_log(axes):
    axes.set_yscale("log")


def plot_2d_joinplot(
    xvalues,
    yvalues,
    hex_cmap="viridis",
    hex_map_log=False,
    x_lim=None,
    y_lim=None,
    x_hist_n_bins=20,
    y_hist_n_bins=20,
):
    fig = GeneralFigure()

    hist_axes_width = 0.2
    hex_axes_width = 1 - hist_axes_width

    axes_col_widths = [hex_axes_width, hist_axes_width]
    axes_row_heights = [hist_axes_width, hex_axes_width]
    hex_axes = fig.add_axes(
        axes_id="hex",
        row_idx=1,
        col_idx=0,
        axes_col_widths=axes_col_widths,
        axes_row_heights=axes_row_heights,
    )
    xvalues_hist_axes = fig.add_axes(
        axes_id="xvalues_hist",
        row_idx=0,
        col_idx=0,
        axes_col_widths=axes_col_widths,
        axes_row_heights=axes_row_heights,
    )
    yvalues_hist_axes = fig.add_axes(
        axes_id="yvalues_hist",
        row_idx=1,
        col_idx=1,
        axes_col_widths=axes_col_widths,
        axes_row_heights=axes_row_heights,
    )
    bins = "log" if hex_map_log else None

    if x_lim is not None or y_lim is not None:
        mask = None
        if x_lim is not None:
            mask_x = numpy.logical_and(xvalues >= x_lim[0], xvalues <= x_lim[1])
            mask = mask_x

        if y_lim is not None:
            mask_y = numpy.logical_and(yvalues >= y_lim[0], yvalues <= y_lim[1])
            if mask is None:
                mask = mask_y
            else:
                mask = numpy.logical_and(mask, mask_y)
        xvalues = xvalues[mask]
        yvalues = yvalues[mask]

    hex_axes.hexbin(xvalues, yvalues, gridsize=20, cmap=hex_cmap, bins=bins)
    xvalues_hist_axes.hist(xvalues, bins=x_hist_n_bins)
    yvalues_hist_axes.hist(yvalues, orientation="horizontal", bins=y_hist_n_bins)
    return fig


def draw_rectangle(axes, x, y, width, height):
    rectangle = matplotlib.patches.Rectangle((x, y), width, height)
    axes.add_patch(rectangle)


def turn_off_axis(axis):
    axis.set_major_locator(matplotlib.ticker.NullLocator())
