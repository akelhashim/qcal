"""Unit tests for qcal.utils."""
import numpy as np
import pandas as pd
from uncertainties import ufloat

from qcal.utils import split_ufloat_columns


class TestSplitUfloatColumns:

    def test_splits_only_ufloat_columns(self):
        table = pd.DataFrame({
            'Gate': ['X90', 'CZ'],
            'Depth': [1, 2],
            'Infidelity': [ufloat(0.001, 0.0002), 0.003],
        })
        split = split_ufloat_columns(table)
        assert split.columns.tolist() == [
            'Gate', 'Depth', 'Infidelity', 'Infidelity Uncertainty'
        ]
        assert split['Infidelity'].tolist() == [0.001, 0.003]
        assert split['Infidelity Uncertainty'][0] == 0.0002
        assert np.isnan(split['Infidelity Uncertainty'][1])
        assert split['Depth'].tolist() == [1, 2]

    def test_keeps_multiindex(self):
        index = pd.MultiIndex.from_tuples(
            [('full TP', 'Gx'), ('Target', 'Gx')], names=['Mode', 'Gate']
        )
        table = pd.DataFrame(
            {'diamond_norm': [ufloat(0.07, 0.002), 0.0]}, index=index
        )
        split = split_ufloat_columns(table)
        assert split.index.equals(index)
        assert split.loc[('full TP', 'Gx'), 'diamond_norm'] == 0.07
        assert split.loc[
            ('full TP', 'Gx'), 'diamond_norm Uncertainty'
        ] == 0.002

    def test_table_without_ufloats_is_unchanged(self):
        table = pd.DataFrame({'a': [1.0, 2.0]})
        pd.testing.assert_frame_equal(split_ufloat_columns(table), table)
