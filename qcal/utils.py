"""Helper functions.
"""
import functools
import inspect
import logging
import pathlib
import pickle
from collections.abc import Iterable
from typing import Any, Callable, List

import pandas as pd
from uncertainties import UFloat

from qcal.math.utils import split_ufloat

logger = logging.getLogger(__name__)


def flatten(xs: List):
    """Flatten a list with arbitrary nesting.

    Args:
        xs (List): List of nested lists.

    Yields:
        Any: the flattened item in the list.
    """
    for x in xs:
        if isinstance(x, Iterable) and not isinstance(x, (str, bytes)):
            yield from flatten(x)
        else:
            yield x


def get_package_directory() -> pathlib.Path:
    """Return the root directory of the qcal package.

    Returns:
        pathlib.Path: repo root when installed in editable mode, or the
            site-packages directory when installed normally.
    """
    return pathlib.Path(__file__).parent.parent


def load_from_pickle(filename: str) -> Any:
    """Load data from a pickle file.

    Args:
        filename (str): filename of the saved data.

    Returns:
        Any: loaded data.
    """
    with open(f'{filename}', 'rb') as handle:
        data = pickle.load(handle)
    return data


def save_init(init: Callable) -> Callable:
    """Decorator that saves the arguments passed to a class's __init__ method.

    Stores the initialization arguments in `_init_args` and `_init_kwargs`
    on the instance, allowing for later re-instantiation or debugging.

    Args:
        init (Callable): original __init__ method of the class.

    Returns:
        Callable: wrapped __init__ method with argument-saving functionality.
    """
    @functools.wraps(init)
    def wrapped(self, *args, **kwargs) -> Any:
        """Wrapped __init__ that saves init arguments to instance variables.

        Args:
            *args: positional arguments passed to __init__.
            **kwargs: keyword arguments passed to __init__.

        Returns:
            Any: whatever the original __init__ returns (typically None).
        """
        sig = inspect.signature(init)
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        arguments = dict(bound.arguments)
        arguments.pop("self", None)

        self._init_args = args
        self._init_kwargs = kwargs

        return init(self, *args, **kwargs)

    return wrapped


def save_to_csv(data: pd.DataFrame, filename: str) -> None:
    """Save a dataframe to a csv file.

    Args:
        data (pd.DataFrame): data in a pandas DataFrame.
        filename (str): filename for the saved data.
    """
    assert isinstance(data, pd.DataFrame), 'Data must be in a DataFrame!'
    data.to_csv(f'{filename}.csv')


def save_to_pickle(data: Any, filename: str) -> None:
    """Save data to a pickle file.

    Args:
        data (Any): data of any datatype.
        filename (str): filename for saved data.
    """
    if filename.endswith('.pkl'):
        pkl_filename = filename
    else:
        pkl_filename = f'{filename}.pkl'
    if isinstance(data, pd.DataFrame):
        data.to_pickle(pkl_filename)
    with open(pkl_filename, 'wb') as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)


def split_ufloat_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Split a table's ufloat columns into value and uncertainty columns.

    Every column holding at least one ``ufloat`` is replaced by two
    numeric columns: ``name`` with the nominal values and
    ``'<name> Uncertainty'`` with the standard deviations (see
    qcal.math.utils.split_ufloat). Other columns and the index are kept
    unchanged. Use this before saving a table of ufloats to csv, which
    would otherwise store them as rounded strings.

    Example:
        >>> from uncertainties import ufloat
        >>> table = pd.DataFrame({
        ...     'Gate': ['X90', 'CZ'],
        ...     'Infidelity': [ufloat(0.001, 0.0002), None],
        ... })
        >>> split = split_ufloat_columns(table)
        >>> split.columns.tolist()
        ['Gate', 'Infidelity', 'Infidelity Uncertainty']
        >>> split.to_numpy().tolist()
        [['X90', 0.001, 0.0002], ['CZ', nan, nan]]

    Args:
        data (pd.DataFrame): table whose entries may be ufloats.

    Returns:
        pd.DataFrame: table with each ufloat column split in two.
    """
    columns = {}
    for name, column in data.items():
        if any(isinstance(v, UFloat) for v in column):
            values, errors = zip(*column.map(split_ufloat), strict=True)
            columns[name] = pd.Series(values, index=data.index)
            columns[f'{name} Uncertainty'] = pd.Series(
                errors, index=data.index
            )
        else:
            columns[name] = column
    return pd.DataFrame(columns, index=data.index)
