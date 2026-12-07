"""Submodule for helper math functions.

"""
from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
from uncertainties import UFloat, ufloat

logger = logging.getLogger(__name__)


def nominal(x: float | ufloat) -> float:
    """Nominal value of a float or ufloat.

    Example:
        >>> from uncertainties import ufloat
        >>> nominal(ufloat(0.5, 0.1)), nominal(0.25)
        (0.5, 0.25)

    Args:
        x (float | ufloat): value.

    Returns:
        float: nominal value of x.
    """
    return getattr(x, 'nominal_value', x)


def population(p: float, n: int, ideal: bool) -> float | ufloat:
    """Population with binomial shot-noise uncertainty.

    Args:
        p (float): estimated population.
        n (int): number of shots.
        ideal (bool): whether the population is exact.

    Returns:
        float | ufloat: p if ideal, otherwise p with standard error
            sqrt(p * (1 - p) / n).
    """
    if ideal:
        return p
    return ufloat(p, np.sqrt(p * (1. - p) / n))


def round_sig_figures(x: float, n_sig_figs: int = 1) -> float:
    """Rounds a number to a given number of significant figures.

    Args:
        x (float): number to round.
        n_sig_decimals (int, optional): number of significant figures.
            Defaults to 1.

    Returns:
        float: rounded number.
    """
    if x == 0:
        return 0.0
    return round(x, n_sig_figs - int(np.floor(np.log10(abs(x)))) - 1)


def round_to_order_error(
    val: float, err: float, error_precision: int = 1
) -> Tuple[float]:
    """Rounds a value to its meaningful precision given an uncertainty.

    Args:
        val (float): value; number to round.
        err (float): error used for rounding the value.
        error_precision (int, optional): number of significant digits to round
            the error to. Defaults to 1.

    Returns:
        Tuple[float]: rounded value, rounded error
    """
    if err == 0:
        return float(val), 0.0
    elif abs(err) >= abs(val):
        logger.warning(" Uncertainty greater than value!")
        val_precision = 0
    else:
        order_val = np.log10(abs(val))  # exponent of order
        order_err = np.log10(err)
        val_precision = int(np.around(order_val - order_err))

    val_rounded = float(
        np.format_float_scientific(val, precision=val_precision)
    )
    err_rounded = float(
        np.format_float_scientific(err, precision=error_precision)
    )
    return val_rounded, err_rounded


def split_ufloat(x: UFloat | float | None) -> tuple[float, float]:
    """Split a ufloat into its value and error.

    Example:
        >>> from uncertainties import ufloat
        >>> split_ufloat(ufloat(0.012, 0.001))
        (0.012, 0.001)
        >>> split_ufloat(0.02)
        (0.02, nan)
        >>> split_ufloat(None)
        (nan, nan)

    Args:
        x (UFloat | float | None): value, with or without an
            uncertainty; None if it is unavailable.

    Returns:
        tuple[float, float]: nominal value and standard deviation; NaN
            where missing.
    """
    if x is None:
        return np.nan, np.nan
    if isinstance(x, UFloat):
        return float(x.nominal_value), float(x.std_dev)
    return float(x), np.nan


def to_ufloat(x: float | ufloat) -> ufloat:
    """Convert a float to a ufloat with zero uncertainty.

    Args:
        x (float | ufloat): value.

    Returns:
        ufloat: x, unchanged if it is already a ufloat.
    """
    if hasattr(x, 'nominal_value'):
        return x
    return ufloat(x, 0.)


def wrap_phase(phase: float) -> float:
    """Wrap a phase to be bounded by [-pi, pi].

    Args:
        phase (float): phase to wrap.

    Returns:
        float: phase wrapped between [-pi, pi].
    """
    return (phase + np.pi) % (2 * np.pi) - np.pi
