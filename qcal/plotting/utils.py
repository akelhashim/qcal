"""Submodule for helper plotting functions

"""
import logging
import math
from collections.abc import Sequence
from typing import Tuple

import numpy as np
from matplotlib.axes import Axes

logger = logging.getLogger(__name__)


def calculate_nrows_ncols(n_elements: int, max_ncols: int = 4) -> Tuple:
    """Calculate the number of rows and columns given some number of total
    elements and a maximum number of columns.

    Args:
        n_elements (int): total number of elements to plot.
        max_ncols (int): maximum number of columns.

    Returns:
        Tuple: number of rows, columns
    """
    if n_elements <= 0:
        return 0, 0
    ncols = min(n_elements, max_ncols)
    nrows = (n_elements + ncols - 1) // ncols
    return nrows, ncols


def set_category_xticks(
    ax:          Axes,
    labels:      Sequence[str],
    min_spacing: float = 0.3,
) -> None:
    """Label the categories of a bar chart, skipping some if crowded.

    Places category i at x = i, labels every k-th category (rotated by
    45 degrees), with k the smallest step that keeps the labels at least
    min_spacing inches apart, as plotly does, and fits the x axis to the
    bars, without matplotlib's default 5% margin on each side.

    Example:
        >>> import matplotlib.pyplot as plt
        >>> fig, ax = plt.subplots(figsize=(10, 5))
        >>> labels = [f'P{i}' for i in range(100)]
        >>> _ = ax.bar(range(100), range(100))
        >>> set_category_xticks(ax, labels)
        >>> # The axes are 7.75 inches wide, which fits 25 labels
        >>> [t.get_text() for t in ax.get_xticklabels()][:3]
        ['P0', 'P4', 'P8']
        >>> ax.get_xlim()
        (np.float64(-0.6), np.float64(99.6))
        >>> plt.close(fig)

    Args:
        ax (Axes): the axes of the bar chart.
        labels (Sequence[str]): the label of each category.
        min_spacing (float): minimum distance between labels, in inches.
            Defaults to 0.3, which fits 12 pt labels rotated by 45
            degrees.
    """
    n = len(labels)
    width = ax.get_figure().get_figwidth() * ax.get_position().width
    step = max(1, math.ceil(n * min_spacing / width))
    x = np.arange(n)
    ax.set_xticks(
        x[::step], list(labels)[::step], rotation=45, ha='right'
    )
    ax.set_xlim(-0.6, n - 0.4)
