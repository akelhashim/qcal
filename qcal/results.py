"""Submodule for storing and handling bitstring results.

All results are stored in a Results object.
"""
from __future__ import annotations

import copy
import itertools
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from numpy.typing import NDArray
from pandas import DataFrame
from uncertainties import ufloat

from qcal.math.entropy import classical_entropy
from qcal.math.probability import hellinger_fidelity, total_variation_distance

logger = logging.getLogger(__name__)

# Bitstrings of at most this many bits are QP readout corrected with dense
# Walsh-Hadamard transforms (2^n floats); longer ones sparsely.
_DENSE_MAX_BITS = 20


__all__ = (
    'PerShotResults', 'qp_readout_correction', 'readout_correction', 'Results'
)


class Results:
    """Results class.

    This class should be passed a dictionary which maps bitstrings to counts.

    Basic example useage:
    ```results = Results({'000': 200, '010': 10, '100': 12, '111': 200})```
    """

    def __init__(self,
        results:          Dict | None = None,
        confusion_matrix: DataFrame | None = None,
        rr_char_results:  Results | Dict | None = None,
    ) -> None:
        """Initialize a Results object.

        Args:
            results (Dict | None, optional): dictionary of bitstring results.
                Defaults to None.
            confusion_matrix (DataFrame | None, optional): confusion matrix
                used for readout correction. Defaults to None.
            rr_char_results (Results | Dict | None, optional): results of
                measuring the all-zero state with randomized readout, used
                for quasi-probabilistic readout correction (with default
                settings). Defaults to None.

        Raises:
            ValueError: if both ``confusion_matrix`` and ``rr_char_results``
                are provided.
        """
        if confusion_matrix is not None and rr_char_results is not None:
            raise ValueError(
                'Only one of confusion_matrix or rr_char_results can be'
                ' provided!'
            )

        if results is not None:
            results = dict(sorted(results.items()))
        else:
            results = {}

        self._results = results
        self.__raw_results = copy.deepcopy(results)
        self._confusion_matrix = None
        self._rr_char_results = None
        self.__df = None

        if confusion_matrix is not None:
            self.apply_readout_correction(confusion_matrix)
        elif rr_char_results is not None:
            self.apply_qp_readout_correction(rr_char_results)

    def _rebuild_df(self) -> None:
        """(Re)build the counts/probabilities DataFrame from self._results.

        The counts row is assigned first (not via the `_df` property) so
        that `self.populations` (via `n_shots`/`counts`) reads the
        already-cached counts row instead of recursing back into `_df`.
        """
        self.__df = pd.DataFrame(
            [self._results], index=['counts'], dtype='object'
        )
        self.__df = pd.concat(
            [self.__df,
             pd.DataFrame([self.populations], index=['probabilities'])
            ],
            join='inner'
        )

    @property
    def _df(self) -> pd.DataFrame:
        """Lazily-built counts/probabilities DataFrame.

        Deferred until first access: most Circuit objects are constructed
        without results ever being assigned to them (e.g. transient
        sub-circuits during circuit generation), so building this eagerly
        in `__init__` wastes a pandas DataFrame + concat on every one of
        them.
        """
        if self.__df is None:
            self._rebuild_df()
        return self.__df

    def __getitem__(self, item: str) -> pd.Series:
        """Index the dataframe by bitstring.

        Args:
            item (str): bitstring label.

        Returns:
            pd.Series: dataseries of counts and probabilities for a given
                bistring.
        """
        if item not in self._results.keys():
            return pd.Series(
                data=[0, 0.],
                index=['counts', 'probabilities'],
                name=item,
                dtype='object'
            )
        else:
            return self._df[item]

    def __repr__(self) -> str:
        return str(self._df)

    def __str__(self) -> str:
        return str(self._df)

    def _repr_html_(self):
        return self._df.to_html()

    @property
    def counts(self) -> pd.Series:
        """Counts for each bitstring.

        Returns:
            pd.Series: integer counts.
        """
        return self._df.loc['counts']

    @property
    def confusion_matrix(self) -> DataFrame | None:
        """Confusion matrix used to correct the results.

        Returns:
            DataFrame | None: confusion matrix, or None if the results have
                not been corrected using a confusion matrix.
        """
        return self._confusion_matrix

    @property
    def dim(self) -> int:
        """Dimension of the results (e.g. 2 for qubits, 3 for qutrits, etc.).

        Returns:
            int: dimension.
        """
        return len(self.levels)

    @property
    def df(self) -> pd.DataFrame:
        """DataFrame of counts and probabilities for each bitstring.

        Returns:
            pd.DataFrame: DataFrame of results.
        """
        return self._df

    @property
    def dict(self) -> defaultdict:
        """Dictionary of bitstrings and counts.

        Returns:
            defaultdict: dictionary of results.
        """
        return self._results

    @property
    def entropy(self) -> ufloat:
        """Shannon entropy of the results.

        Returns:
            ufloat: entropy, with propagated shot-noise uncertainty.
        """
        return classical_entropy(self)

    @property
    def ev(self) -> float:
        """Expectation value of Z on every measured bit.

        This is the parity <Z...Z> over all bits of the bitstrings. Use
        ``expectation_value`` for a Z-type Pauli on a subset of the bits.

        Returns:
            float: expectation value.
        """
        return self.expectation_value()

    def expectation_value(self, idx: int | Tuple[int] | None = None) -> float:
        """Expectation value of a Z-type Pauli on the given bitstring indices.

        For a Pauli with support s, each bitstring b contributes with sign
        (-1)^(s . b), where s . b is the Z_2 inner product. Indices follow the
        same convention as ``marginalize``, so ``expectation_value((0, 2))``
        is equivalent to ``marginalize((0, 2)).ev``.

        Args:
            idx (int | Tuple[int] | None, optional): bitstring indices on
                which the Pauli acts as Z. Defaults to None, in which case it
                acts on every bit.

        Returns:
            float: expectation value.

        Raises:
            ValueError: if the results are empty, the bitstrings are not
                binary (e.g. contain leaked states), or the indices are
                repeated or out of range.
        """
        if not self._results:
            raise ValueError(
                'Cannot compute an expectation value of empty results!'
            )
        if any(set(s) - {'0', '1'} for s in self._results):
            raise ValueError(
                'Expectation values are only defined for binary bitstrings!'
                ' Post-select or marginalize out non-binary (e.g. leaked)'
                ' outcomes first.'
            )

        n = len(next(iter(self._results)))
        if idx is None:
            idx = tuple(range(n))
        elif isinstance(idx, int):
            idx = (idx,)
        if not all(-n <= i < n for i in idx):
            raise ValueError(f'Indices {idx} must be in [-{n}, {n})!')
        # Normalize negative indices so that e.g. 0 and -n are duplicates
        norm_idx = tuple(i % n for i in idx)
        if len(set(norm_idx)) != len(norm_idx):
            raise ValueError(f'Indices {idx} must refer to distinct bits!')
        idx = norm_idx

        total = 0
        signed = 0
        for state, count in self._results.items():
            parity = sum(state[i] == '1' for i in idx) % 2
            signed += -count if parity else count
            total += count
        if total == 0:
            raise ValueError(
                'Cannot compute an expectation value with zero total counts!'
            )
        return signed / total

    @property
    def n_shots(self) -> int:
        """Total number of shots.

        Returns:
            int: number of shots.
        """
        return self.counts.sum()

    @property
    def n_qudits(self) -> int:
        """Total number of qudits.

        Returns:
            int: number of qudits.
        """
        return len(self.states[0])

    @property
    def populations(self) ->  Dict:
        """Populations of each bitstring.

        Returns:
            Dict: populations.
        """
        pop = defaultdict(lambda: 0.)
        for state in self.states:
            pop[state] = self._results[state] / self.n_shots
        return pop

    @property
    def probabilities(self) -> pd.Series:
        """Probabilities of each bitstring.

        This is the same as self.populations, but stored in a DataFrame.

        Returns:
            pd.Series: _description_
        """
        return self._df.loc['probabilities']

    @property
    def levels(self) -> Tuple:
        """Energy levels in the results (e.g. (1, 2, 3) for qutrit results).

        Returns:
            Tuple: energy levels.
        """
        levels = set()
        for key in self._results.keys():
            for i in key:
                levels.add(int(i))
        return tuple(sorted(levels))

    @property
    def raw_results(self) -> Dict:
        """Dictionary of uncorrected bitstrings and counts.

        A copy is returned so that the raw results, from which any readout
        correction is computed, cannot be modified.

        Returns:
            Dict: raw results.
        """
        return dict(self.__raw_results)

    @property
    def rr_char_results(self) -> Results | Dict | None:
        """Randomized readout characterization results used to correct the
        results.

        Returns:
            Results | Dict | None: results of measuring the all-zero state
                with randomized readout, or None if the results have not
                been corrected using quasi-probabilistic readout correction.
        """
        return self._rr_char_results

    @property
    def states(self) -> Tuple:
        """Distinct bitstrings in the results.

        Returns:
            Tuple: unique bitstrings.
        """
        return tuple(sorted(self._results.keys()))

    def apply_readout_correction(self, confusion_matrix: DataFrame) -> None:
        """Apply local readout correction using a measured confusion matrix.

        Args:
            confusion_matrix (DataFrame): confusion matrix measured using the
                ```qcal.benchmarking.fidelity.ReadoutFidelity``` module.
        """
        # Always correct the raw results so that repeated calls do not
        # compound the correction
        self._results = copy.deepcopy(self.__raw_results)
        self.__df = None
        self._confusion_matrix = None
        self._rr_char_results = None
        try:
            corrected = readout_correction(self, confusion_matrix)
            # readout_correction returns self._results unchanged if the
            # confusion matrix does not match the bitstring length
            if corrected is not self._results:
                self._results = corrected
                self._confusion_matrix = confusion_matrix
        except Exception as e:
            logger.warning(
                f' Readout correction failed: {e} No readout correction'
                ' will be performed!'
            )
            self._results = copy.deepcopy(self.__raw_results)
        self.__df = None

    def apply_qp_readout_correction(
        self,
        rr_char_results: Results | Dict,
        order:           int = 2,
        clip_to_zero:    bool = True,
        threshold:       float = 1e-8,
        partitions:      Sequence[Sequence[Sequence[int]]] | None = None,
        max_iterations:  int = 10,
        tol:             float = 1e-3,
    ) -> None:
        """Apply quasi-probabilistic readout correction (QPRC).

        See ``qp_readout_correction`` for details. The results must have
        been obtained using randomized readout.

        Args:
            rr_char_results (Results | Dict): results of measuring the
                all-zero state with randomized readout.
            order (int, optional): order k of the quasi-probabilistic
                inverse. Defaults to 2.
            clip_to_zero (bool, optional): whether to set negative corrected
                counts to zero. Defaults to True.
            threshold (float, optional): quasi-probabilities with magnitude
                less than or equal to this value are discarded when
                constructing the inverse. Defaults to 1e-8.
            partitions (Sequence[Sequence[Sequence[int]]] | None, optional):
                levels of disjoint partitions of bitstring indices over
                which to correct before the global correction. If None,
                partitions are only used if p_0 <= 1/2. Defaults to None.
            max_iterations (int, optional): maximum number of global
                corrections. Defaults to 10.
            tol (float, optional): L1 distance between the residual error
                quasi-distribution and the identity below which no further
                global corrections are performed. Defaults to 1e-3.
        """
        # Always correct the raw results so that repeated calls do not
        # compound the correction
        self._results = copy.deepcopy(self.__raw_results)
        self.__df = None
        self._confusion_matrix = None
        self._rr_char_results = None
        try:
            self._results = dict(sorted(qp_readout_correction(
                self,
                rr_char_results,
                order=order,
                clip_to_zero=clip_to_zero,
                threshold=threshold,
                partitions=partitions,
                max_iterations=max_iterations,
                tol=tol
            ).items()))
            self._rr_char_results = rr_char_results
        except Exception as e:
            logger.warning(
                f' QP readout correction failed: {e} No readout correction'
                ' will be performed!'
            )
            self._results = copy.deepcopy(self.__raw_results)
        self.__df = None

    def marginalize(self, idx: int | Tuple[int]):
        """Marginalize the results over a given bistring index.

        This method excepts a single index (e.g. 0) or a tuple of indicies
        (e.g. (0, 2)). The bitstring results will be marginalized over these
        indices. For example, for idx = (0, 2), the bitstring '012' will be
        marginalized to '02', etc.

        Args:
            idx (int | Tuple[int]): bitstring indices to marginalize over.

        Returns:
            Results: marginalized results.
        """
        idx = (idx,) if isinstance(idx, int) else idx
        marg_states = set()
        for s in self.states:
            marg_state = ''
            for i in idx:
                marg_state += s[i]
            marg_states.add(marg_state)
        marg_states = tuple(sorted(marg_states))

        marg_results = dict.fromkeys(marg_states, 0)
        for btstr, counts in self._results.items():
            marg_state = ''
            for i in idx:
                marg_state += btstr[i]
            marg_results[marg_state] += counts

        return Results(marg_results)

    def post_select(self, levels: str = '01') -> Results:
        """Post-select on bitstrings containing only the given levels.

        By default, this discards every bitstring containing a leaked state
        (e.g. '2'), so that the remaining results are binary. To discard only
        leakage on a subset of the bits, marginalize first, e.g.
        ``results.marginalize((0, 2)).post_select()``.

        Args:
            levels (str, optional): levels to keep. Bitstrings containing any
                other level are discarded. Defaults to '01'.

        Returns:
            Results: post-selected results.

        Raises:
            ValueError: if no bitstrings remain after post-selection.
        """
        levels = set(levels)
        post_selected = {
            state: counts for state, counts in self._results.items()
            if set(state) <= levels
        }
        if not post_selected:
            raise ValueError(
                f'No bitstrings remain after post-selecting on levels'
                f' {sorted(levels)}!'
            )
        return Results(post_selected)

    def subsample(self, n_shots: int, seed: int | None = None) -> Results:
        """Randomly subsample shots from the results, without replacement.

        Shots are drawn from the current counts, i.e. after any readout
        correction, marginalization, post-selection, etc.

        Args:
            n_shots (int): number of shots to subsample.
            seed (int | None, optional): seed for the random number generator.
                Defaults to None.

        Returns:
            Results: subsampled results.

        Raises:
            ValueError: if the counts are not non-negative integers, or if
                n_shots is not in [1, total number of shots].
        """
        states = list(self._results.keys())
        counts = np.asarray(list(self._results.values()), dtype=float)
        if not np.allclose(counts, np.round(counts)) or np.any(counts < 0):
            raise ValueError(
                'Cannot subsample results whose counts are not non-negative'
                ' integers!'
            )
        counts = np.round(counts).astype(np.int64)

        total = int(counts.sum())
        if not 1 <= n_shots <= total:
            raise ValueError(
                f'n_shots = {n_shots} must be in [1, {total}]!'
            )

        rng = np.random.default_rng(seed)
        sampled = rng.multivariate_hypergeometric(counts, n_shots)
        subsampled = {
            state: int(c)
            for state, c in zip(states, sampled, strict=True) if c > 0
        }
        return Results(subsampled)

    def plot(self, normalize: bool = False) -> None:
        """Plot the results in a histogram.

        Args:
            normalize (bool, optional): whether to plot the normalized counts.
                Defaults to False.
        """
        fig = go.Figure()
        if normalize:
            title = 'Probability'
            fig.add_trace(go.Bar(y=self.probabilities))
        else:
            title = 'Counts'
            fig.add_trace(go.Bar(y=self.counts))

        # Scale the width with the number of states, but keep it within
        # reasonable bounds so that large dit string sets do not produce an
        # arbitrarily wide figure
        n_states = len(self.states)
        width = min(max(100 * n_states, 400), 1000)

        # Rotate the tick labels if they (plus ~2 characters of padding
        # between neighboring labels) are wider than the space allotted to
        # each bar (~9 px per character at font size 15, ~150 px margins)
        px_per_bar = (width - 150) / n_states
        rotate = 9 * (len(self.states[0]) + 2) > px_per_bar

        # Only call these dit strings if they contain levels beyond 0 and 1
        is_binary = set(self.levels) <= {0, 1}
        xaxis_title = 'Bit String' if is_binary else 'Dit String'

        fig.update_traces(marker_color='blue')
        fig.update_layout(
            autosize=False,
            width=width,
            height=400,
            xaxis={
                'tickvals': list(range(len(self.states))),
                'ticktext': self.states,
                'title': {'text': xaxis_title, 'font': {'size': 20}},
                'tickfont_size': 15,
                'tickangle': -45 if rotate else 0
            },
            yaxis={
                'title': {'text': title, 'font': {'size': 20}},
                'tickfont_size': 15
            }
        )

        save_properties = {
            'toImageButtonOptions': {
                'format': 'png', # one of png, svg, jpeg, webp
                'filename': 'results',
                'height': 500,
                'width': 1000,
                'scale': 10 # Multiply title/legend/axis/canvas sizes by this factor
            }
        }

        fig.show(config=save_properties)

    def fidelity(self, results: Results | Dict) -> ufloat:
        """Classical (Hellinger) fidelity with another distribution.

        Args:
            results (Results | Dict): other results, or a dictionary of
                bitstring -> count.

        Returns:
            ufloat: fidelity, with propagated shot-noise uncertainty.
        """
        return hellinger_fidelity(self, results)

    def tvd(self, results: Results | Dict) -> ufloat:
        """Total Variation Distance

        Args:
            results (Results | Dict): other results, or a dictionary of
                bitstring -> count.

        Returns:
            ufloat: tvd, with propagated shot-noise uncertainty.
        """
        return total_variation_distance(self, results)


@dataclass(frozen=True, eq=False)
class PerShotResults:
    """Per-shot outcomes of every measurement cycle of a single circuit.

    The outcomes are stored as a single array with one row per kept shot
    (e.g. after discarding heralded shots) and one column per read. Use
    ``cycle_results`` or ``measurement_record`` to view them as DataFrames,
    indexed by their original shot numbers.

    Qubits can be measured a different number of times (e.g. ancillas are
    measured mid-circuit every round, but data qubits only at the end), so
    the reads of each qubit are ragged. Rather than padding them into a
    ``(n_shots, n_cycles, n_qubits)`` array, every read gets its own column,
    and the reads of each measurement cycle are laid out side by side, in
    cycle order. ``columns`` labels each column with the ``(cycle, qubit)``
    that it was read in. For example, if ancilla 1 is measured mid-circuit
    twice and data qubit 0 is only measured at the end, and shot 1 failed
    heralding::

                  cycle 0   cycle 1   cycle 2
        columns:  (0, 1)    (1, 1)    (2, 0)
        shot 0       0         1         1
        shot 2       1         0         1
        shot 3       0         0         1

    Here, ``outcomes`` has shape ``(3, 3)``, ``kept`` is
    ``[True, False, True, True]`` and ``shot_index`` is ``[0, 2, 3]``. In
    general, ``outcomes`` has one column for every read in the circuit, so a
    cycle measuring more qubits spans more columns. For example, 10 rounds of
    measuring 2 ancillas followed by measuring all 5 qubits gives
    ``10 * 2 + 5 = 25`` columns.

    Attributes:
        outcomes (NDArray): outcomes with shape ``(n_shots, n_reads)``, where
            ``n_reads`` is the total number of reads of all qubits in the
            circuit. Stored as int8 if this is lossless.
        kept (NDArray[np.bool_]): whether each original shot was kept, with
            one entry per measured shot. The rows of ``outcomes`` are the
            kept shots, in order. This is stored instead of the indices of
            the kept shots, since it is 8x smaller.
        columns (Tuple[Tuple[int, int], ...]): ``(cycle, qubit)`` of each
            column of ``outcomes``, in cycle order.
    """
    outcomes:   NDArray
    kept:       NDArray[np.bool_]
    columns:    Tuple[Tuple[int, int], ...]

    @classmethod
    def from_cycles(
        cls, cycles: List[pd.DataFrame], n_shots: int | None = None
    ) -> PerShotResults:
        """Compact the per-shot outcomes of a circuit's measurement cycles.

        Args:
            cycles (List[pd.DataFrame]): per-shot outcomes of each
                measurement cycle, with one column per measured qubit. All
                cycles must be indexed by the same (original) shot numbers,
                in increasing order.
            n_shots (int | None, optional): number of shots that were
                measured, including any that were discarded. Defaults to
                None, in which case it is one more than the last kept shot.

        Returns:
            PerShotResults: compacted outcomes.

        Raises:
            ValueError: if the cycles are indexed by different shots, or by
                shots that aren't increasing or are out of range.
        """
        if not cycles:
            return cls(
                outcomes=np.empty((0, 0), dtype=np.int8),
                kept=np.zeros(n_shots or 0, dtype=np.bool_),
                columns=(),
            )

        index = cycles[0].index
        if any(not df.index.equals(index) for df in cycles[1:]):
            raise ValueError(
                "All measurement cycles must be indexed by the same shots."
            )

        shot_index = index.to_numpy(dtype=np.int64)
        if np.any(np.diff(shot_index) <= 0):
            raise ValueError("Shots must be indexed in increasing order.")
        if n_shots is None:
            n_shots = int(shot_index[-1]) + 1 if len(shot_index) else 0
        if len(shot_index) and (shot_index[0] < 0 or shot_index[-1] >= n_shots):
            raise ValueError(
                f"Shots must be indexed in [0, {n_shots}), got "
                f"[{shot_index[0]}, {shot_index[-1]}]."
            )
        kept = np.zeros(n_shots, dtype=np.bool_)
        kept[shot_index] = True

        outcomes = np.column_stack([df.to_numpy() for df in cycles])
        compact = outcomes.astype(np.int8)
        if np.array_equal(compact, outcomes):
            outcomes = compact

        return cls(
            outcomes=outcomes,
            kept=kept,
            columns=tuple(
                (cycle, q) for cycle, df in enumerate(cycles)
                for q in df.columns
            ),
        )

    @property
    def shot_index(self) -> NDArray[np.int64]:
        """Original shot index of each row of ``outcomes``.

        Returns:
            NDArray[np.int64]: indices of the kept shots.
        """
        return np.flatnonzero(self.kept)

    @property
    def n_measurement_cycles(self) -> int:
        """Number of measurement cycles.

        Returns:
            int: number of measurement cycles.
        """
        return len({cycle for cycle, _ in self.columns})

    @property
    def n_shots(self) -> int:
        """Number of (kept) shots.

        Returns:
            int: number of shots.
        """
        return self.outcomes.shape[0]

    @property
    def cycle_results(self) -> List[pd.DataFrame]:
        """Per-shot results of each measurement cycle.

        Returns:
            List[pd.DataFrame]: one DataFrame per measurement cycle, with a
                column per measured qubit and a row per shot.
        """
        record = self.measurement_record()
        return [record[cycle] for cycle in range(self.n_measurement_cycles)]

    def measurement_record(self, include_final: bool = True) -> pd.DataFrame:
        """Per-shot outcomes of all measurement cycles, by shot.

        The measurement record has one row per shot, and a ``(cycle, qubit)``
        column for every read. For example, a circuit whose ancilla 1 is
        measured mid-circuit twice before data qubit 0 is measured gives the
        columns ``(0, 1), (1, 1), (2, 0)``. For a QEC circuit, this is the
        input a decoder needs.

        Args:
            include_final (bool, optional): whether to include the final
                (terminating) measurement cycle. Defaults to True.

        Returns:
            pd.DataFrame: outcomes indexed by shot, with ``(cycle, qubit)``
                columns.
        """
        n_columns = len(self.columns)
        if not include_final and self.columns:
            final = self.columns[-1][0]
            n_columns = sum(cycle != final for cycle, _ in self.columns)

        return pd.DataFrame(
            self.outcomes[:, :n_columns],
            index=pd.Index(self.shot_index, name='shot'),
            columns=pd.MultiIndex.from_tuples(
                self.columns[:n_columns], names=['cycle', 'qubit']
            ),
        )


def readout_correction(results: Results, confusion_matrix: DataFrame) -> Dict:
    """Perform readout correction using a measured confusion matrix.

    This readout correction is performed individually on each qubit.
    Therefore, it is scalable, but will not correct correlated readout
    errors.

    Args:
        results (Results): Results object.
        confusion_matrix (DataFrame): confusion matrix measured using the
            ```qcal.benchmarking.fidelity.ReadoutFidelity``` module.

    Returns:
        Dict: corrected results dictionary.
    """
    if confusion_matrix.columns[0][0] == 'Meas State':
        cmats = [confusion_matrix.to_numpy().astype(float)]
    else:
        cmats = []
        qubits = set()
        for col in confusion_matrix:
            qubits.add(col[0])
        qubits = tuple(sorted(qubits, key=lambda x: int(x[1:])))
        for q in qubits:
            cmats.append(
                confusion_matrix[q].to_numpy().astype(float)
            )

    if len(cmats) != len(tuple(results._results.keys())[0]):
        logger.warning(
            ' The number of confusion matrices does not match the length'
            ' of the provided bitstrings. No readout correction will be'
            ' performed!'
        )
        return results.dict

    # The levels of each qudit come from its own confusion matrix, not the
    # results, which may not contain every level (e.g. if only 0s were
    # measured)
    dims = [cmat.shape[0] for cmat in cmats]
    measured = dict(results.probabilities.astype(float))
    if any(
        int(level) >= dim
        for state in measured for level, dim in zip(state, dims, strict=True)
    ):
        logger.warning(
            ' Some measured states contain levels outside of the'
            ' confusion matrices. No readout correction will be'
            ' performed!'
        )
        return results.dict

    # Probability distribution over all possible dit strings, stored as an
    # n-dimensional array with one axis per qudit
    probs = np.zeros(dims)
    for state, prob in measured.items():
        probs[tuple(int(level) for level in state)] = prob

    # The inverse of the full confusion matrix is the tensor product of the
    # local inverses, so it can be applied one qudit at a time, contracting
    # each local inverse with its own axis. This is equivalent to
    # multiplying by the Kronecker product of the local inverses, but costs
    # O(n d^n) instead of O(d^2n) time and memory.
    for i, cmat in enumerate(cmats):
        probs = np.moveaxis(
            np.tensordot(probs, np.linalg.inv(cmat), axes=([i], [0])), -1, i
        )

    # Dit strings in the same (row-major) order as the flattened array
    dtstrs = (
        ''.join(s) for s in itertools.product(
            *[[str(j) for j in range(dim)] for dim in dims]
        )
    )
    corr_counts = np.rint(probs.ravel() * results.n_shots).astype(int)
    return dict(zip(dtstrs, corr_counts.tolist(), strict=True))


def qp_readout_correction(
    results:          Results | Dict,
    rr_char_results:  Results | Dict,
    order:            int = 2,
    clip_to_zero:     bool = True,
    threshold:        float = 1e-8,
    partitions:       Sequence[Sequence[Sequence[int]]] | None = None,
    max_iterations:   int = 10,
    tol:              float = 1e-3,
) -> Dict:
    """Quasi-probabilistic readout correction (QPRC).

    Implements the readout correction scheme of
    https://arxiv.org/abs/2312.14139. Under measurement randomized compiling
    (MRC), readout noise is tailored into a stochastic bit-flip channel
    described by a probability distribution p over error bitstrings x. This
    distribution is obtained by measuring the all-zero state with randomized
    readout (``rr_char_results``). Writing e = sum_{x != 0} p_x x, the order-k
    quasi-probabilistic inverse is

        q^(k) = c * sum_{j=0}^{2k-1} (-e / p_0)^j,

    where powers denote convolution over bitwise addition mod 2 and c
    normalizes q^(k) to unit sum. For k = 1, this reduces to
    q = (p_0 0 - e) / (2 p_0 - 1). Residual readout errors are suppressed
    from O(1 - p_0) to O((1 - p_0)^(2k)). The corrected counts are given by
    the convolution of the measured counts with q^(k).

    The global inverse requires p_0 > 1/2, which is violated for large
    numbers of qubits (e.g. ~34 qubits with independent 2% errors). In this
    case, the correction is first performed over increasingly larger
    partitions of the qubits (Appendix D): for each level of disjoint
    partitions S_1, ..., S_m, the error distribution is marginalized over
    each partition, the local inverses q_S1 ... q_Sm are applied to both
    the measured counts and the error distribution, and the residual error
    quasi-distribution is used for the next level.

    Finally, the global correction is performed. Each global correction is
    also applied to the error distribution, and is repeated on the residual
    error quasi-distribution p' until ||p' - 0||_1 <= ``tol``. For p_0 close
    to 1, a single correction typically suffices; repetition is needed when
    p is far from the identity (e.g. after partitioned corrections in the
    presence of correlated errors).

    For bitstrings of at most 20 bits, every convolution is performed as an
    elementwise product in the Walsh-Hadamard domain, which diagonalizes
    XOR convolution. This costs O(n 2^n) per circuit and no support is
    truncated, so ``threshold`` is not used. The total correction depends
    only on ``rr_char_results`` and the settings, so it is cached and
    reused across calls with the same characterization. Longer bitstrings
    are encoded as integers and convolved sparsely in a vectorized, chunked
    manner, so that the cost scales with the number of observed bitstrings
    rather than with 2^n.

    Args:
        results (Results | Dict): measured results to correct. These must be
            obtained using randomized readout.
        rr_char_results (Results | Dict): characterization results of
            measuring the all-zero state with randomized readout.
        order (int, optional): order k of the quasi-probabilistic inverse.
            Defaults to 2.
        clip_to_zero (bool, optional): whether to set negative corrected
            counts to zero. Defaults to True.
        threshold (float, optional): quasi-probabilities with magnitude
            less than or equal to this value are discarded when constructing
            the inverse. This bounds the growth of the support for
            ``order > 1``. Only used for bitstrings longer than 20 bits.
            Defaults to 1e-8.
        partitions (Sequence[Sequence[Sequence[int]]] | None, optional):
            levels of disjoint partitions of bitstring indices over which to
            correct before the global correction, e.g.
            ``[[(0,), (1,), (2,), (3,)], [(0, 1), (2, 3)]]``. Indices follow
            the same convention as ``Results.marginalize``. If None, no
            partitions are used if p_0 > 1/2; otherwise, partitions of size
            1, 2, 4, ... of adjacent indices are used. Defaults to None.
        max_iterations (int, optional): maximum number of global
            corrections. A warning is logged if the residual error has not
            converged to within ``tol`` after this many. Use 1 for a single
            global correction. Defaults to 10.
        tol (float, optional): L1 distance between the residual error
            quasi-distribution and the identity below which no further
            global corrections are performed. Defaults to 1e-3.

    Returns:
        Dict: corrected results dictionary.

    Raises:
        ValueError: if the bitstrings are not binary, do not have consistent
            lengths, if ``order < 1`` or ``max_iterations < 1``, if the
            partitions are not disjoint, or
            if p_0 <= 1/2 for any partition or for the global correction (in
            which case the inverse is undefined).
    """
    if order < 1:
        raise ValueError('order must be >= 1!')
    if max_iterations < 1:
        raise ValueError('max_iterations must be >= 1!')

    # Encode each bitstring as an integer so that bitwise addition mod 2
    # becomes a vectorized XOR. Every distribution is stored sparsely as a
    # pair of arrays: (keys, vals) = (bitstrings, weights).
    b_keys, b_vals, n = _to_xor_arrays(results)
    p_keys, p_vals, n_rr_char = _to_xor_arrays(rr_char_results)
    if n != n_rr_char:
        raise ValueError(
            f'Bitstring length of the results ({n}) does not match that of'
            f' the RR char results ({n_rr_char})!'
        )

    # Under RR, measuring the all-zero state yields the error bitstring
    # directly, so the normalized RR results are the error distribution p.
    # p0 is the probability of no readout error.
    p_vals = p_vals / p_vals.sum()
    p0 = p_vals[p_keys == 0].sum()

    # The global inverse requires p0 > 0.5. If this is not satisfied, first
    # correct over increasingly larger partitions of the qubits (Appendix D)
    if partitions is None:
        partitions = [] if p0 > 0.5 else _default_partitions(n)
    partitions = _validate_partitions(partitions, n)

    if n <= _DENSE_MAX_BITS:
        # The correction depends only on the RR characterization, so it is
        # computed once and cached across all circuits corrected with it
        q_hat = _dense_qp_spectrum(
            tuple(p_keys.tolist()), tuple(p_vals.tolist()), n, order,
            partitions, max_iterations, tol,
        )
        b = np.zeros(1 << n)
        np.add.at(b, b_keys.astype(np.int64), b_vals)
        vals = _fwht(_fwht(b) * q_hat) / (1 << n)
        keys = np.arange(1 << n)
    else:
        keys, vals = _sparse_qp_correction(
            b_keys, b_vals, p_keys, p_vals, order, threshold, partitions,
            max_iterations, tol, n,
        )

    if clip_to_zero:
        vals = np.clip(vals, 0., None)
    counts = np.rint(vals).astype(np.int64)
    nonzero = counts != 0

    return {
        format(int(k), f'0{n}b'): int(c)
        for k, c in zip(keys[nonzero], counts[nonzero], strict=True)
    }


def majority_vote(
    results:   Results,
    idx:       int | Tuple[int] | None = None,
    tie_break: str | None = None,
) -> Results:
    """Majority vote on the dit-strings of a Results object.

    Each dit-string is replaced by the single level that occurs most often in
    it, and the counts of dit-strings with the same outcome are summed. For
    example, {'000': 90, '010': 5, '111': 5} becomes {'0': 95, '1': 5}.

    Dit-strings in which two or more levels are tied for the most occurrences
    (e.g. '01' or '012') are assigned to ``tie_break`` if it is given, or
    are otherwise discarded with a warning.

    Args:
        results (Results): qcal Results object.
        idx (int | Tuple[int] | None, optional): dit-string indices to vote
            over. Defaults to None, in which case all dits are used.
        tie_break (str | None, optional): level to assign to tied
            dit-strings (e.g. '0'). Defaults to None, in which case tied
            dit-strings are discarded.

    Returns:
        Results: single-dit results of the majority vote.

    Raises:
        ValueError: if ``tie_break`` is not a single level, or if every
            dit-string is tied and discarded.
    """
    if tie_break is not None and len(tie_break) != 1:
        raise ValueError(
            f'tie_break = {tie_break!r} must be a single level (e.g. "0")!'
        )
    if idx is not None:
        results = results.marginalize(idx)

    voted = defaultdict(int)
    n_tied = 0
    for state, counts in results.dict.items():
        (level, n), *rest = Counter(state).most_common(2)
        if rest and rest[0][1] == n:
            if tie_break is None:
                n_tied += counts
                continue
            level = tie_break
        voted[level] += counts

    if not voted:
        raise ValueError(
            'Every dit-string is tied, so no results remain after the'
            ' majority vote! Set tie_break to keep them.'
        )
    if n_tied:
        logger.warning(
            f' Discarded {n_tied} tied shot(s) in the majority vote. Set'
            ' tie_break to keep them.'
        )
    return Results(dict(voted))


def is_ideal(results: Results) -> bool:
    """Whether a Results object holds an ideal (exact) distribution.

    Ideal distributions are often passed as probabilities (e.g.
    {'00': 0.5, '11': 0.5}), which sum to a single "shot" and/or have
    non-integer counts. Treating these as sampled would assign them a
    spurious binomial uncertainty (0.5 for p = 0.5 with n_shots = 1).
    A genuine single-shot measurement has populations of exactly 0 or
    1, whose binomial uncertainty is 0 anyway, so treating it as exact
    changes nothing.

    Args:
        results (Results): qcal Results object.

    Returns:
        bool: True if results has at most one shot or any non-integer
            count.
    """
    if results.n_shots <= 1:
        return True
    return any(not float(c).is_integer() for c in results.counts.values)


def to_results(results: Results | Dict) -> Results:
    """Convert a dictionary of counts to a Results object.

    Args:
        results (Results | Dict): qcal Results object, or a dictionary of
            bitstring -> count.

    Returns:
        Results: the input Results object, or a new Results object built
            from the dictionary.
    """
    if isinstance(results, Results):
        return results
    if isinstance(results, dict):
        return Results(results)
    raise TypeError(
        f'Expected a Results object or dict, got {type(results).__name__}!'
    )


def _qp_inverse(
    p_keys:    np.ndarray,
    p_vals:    np.ndarray,
    order:     int,
    threshold: float = 0.,
    block:     Tuple[int] | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Order-k quasi-probabilistic inverse of an error distribution.

    Computes q^(k) = c * sum_{j=0}^{2k-1} (-e / p0)^j, where e is the
    distribution p without the all-zero bitstring and c normalizes q^(k) to
    unit sum.

    Args:
        p_keys (np.ndarray): integer-encoded error bitstrings.
        p_vals (np.ndarray): normalized (quasi-)probabilities of the error
            bitstrings.
        order (int): order k of the inverse.
        threshold (float, optional): quasi-probabilities with magnitude less
            than or equal to this value are discarded. Defaults to 0.
        block (Tuple[int] | None, optional): bitstring indices over which p
            is defined, used only for error messages. Defaults to None.

    Returns:
        Tuple[np.ndarray, np.ndarray]: keys and values of the inverse.

    Raises:
        ValueError: if p0 <= 1/2.
    """
    # The inverse requires p0 > 1/2, since otherwise the normalization
    # (2 p0 - 1 for k = 1) vanishes or changes sign
    is_zero = p_keys == 0
    p0 = p_vals[is_zero].sum()
    _check_p0(p0, block)

    # q^(k) is the Neumann series of p^-1 = (1 / p0) (0 + e / p0)^-1
    # truncated after 2k terms. e_vals holds -e / p0: the non-zero error
    # strings, rescaled and negated.
    e_keys, e_vals = p_keys[~is_zero], -p_vals[~is_zero] / p0
    # The j = 0 term is the identity for XOR convolution: all weight on the
    # all-zero bitstring. q accumulates the series; t holds the current
    # term (-e / p0)^j.
    q_keys = t_keys = np.zeros(1, dtype=p_keys.dtype)
    q_vals = t_vals = np.ones(1)
    # If no errors were observed, p is the identity and so is its inverse
    if len(e_keys) > 0:
        for _ in range(2 * order - 1):
            # Next term: (-e / p0)^j = (-e / p0)^(j-1) * (-e / p0), dropping
            # entries with magnitude <= threshold to bound the support
            t_keys, t_vals = _xor_convolve(
                t_keys, t_vals, e_keys, e_vals, threshold
            )
            # Add the term to the running sum, merging duplicate bitstrings
            q_keys, q_vals = _xor_reduce(
                np.concatenate([q_keys, t_keys]),
                np.concatenate([q_vals, t_vals]),
                threshold
            )
    # Without truncation, the sum is (p0^2k - (1 - p0)^2k) / p0^(2k-1)
    return q_keys, q_vals / q_vals.sum()


def _default_partitions(n: int) -> list:
    """Levels of partitions of adjacent indices of size 1, 2, 4, ... < n.

    Args:
        n (int): bitstring length.

    Returns:
        list: levels of disjoint partitions.
    """
    partitions = []
    size = 1
    while size < n:
        partitions.append(
            [tuple(range(i, min(i + size, n))) for i in range(0, n, size)]
        )
        size *= 2
    return partitions


def _to_xor_arrays(results: Results | Dict) -> Tuple[np.ndarray, ...]:
    """Convert bitstring results to integer keys and float values.

    Bitstrings are encoded as integers so that bitwise addition mod 2 can be
    performed with ``np.bitwise_xor``. Bitstrings longer than 64 bits fall
    back to arbitrary-precision Python integers.

    Args:
        results (Results | Dict): results object or dictionary mapping
            bitstrings to counts.

    Returns:
        Tuple[np.ndarray, ...]: integer keys, float values, and bitstring
            length.
    """
    results = results.dict if isinstance(results, Results) else results
    lengths = {len(s) for s in results}
    if len(lengths) != 1:
        raise ValueError('All bitstrings must have the same length!')
    n = lengths.pop()
    if any(set(s) - {'0', '1'} for s in results):
        raise ValueError('Bitstrings must be binary!')

    dtype = np.uint64 if n <= 64 else object
    keys = np.array([int(s, 2) for s in results], dtype=dtype)
    vals = np.array(list(results.values()), dtype=float)
    return keys, vals, n


def _xor_reduce(
    keys: np.ndarray, vals: np.ndarray, threshold: float = 0.
) -> Tuple[np.ndarray, np.ndarray]:
    """Sum values with identical keys and discard negligible entries.

    Args:
        keys (np.ndarray): integer-encoded bitstrings (may repeat).
        vals (np.ndarray): (quasi-)probabilities or counts.
        threshold (float, optional): entries with magnitude less than or
            equal to this value are discarded. Defaults to 0.

    Returns:
        Tuple[np.ndarray, np.ndarray]: unique keys and summed values.
    """
    uniq, inv = np.unique(keys, return_inverse=True)
    summed = np.bincount(inv.ravel(), weights=vals, minlength=len(uniq))
    mask = np.abs(summed) > threshold
    return uniq[mask], summed[mask]


def _xor_convolve(
    keys1: np.ndarray,
    vals1: np.ndarray,
    keys2: np.ndarray,
    vals2: np.ndarray,
    threshold: float = 0.,
    max_size: int = 2**22,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convolve two sparse distributions over bitwise addition mod 2.

    Computes r(z) = sum_{x ^ y = z} a(x) b(y). The outer product is evaluated
    in chunks of at most ``max_size`` elements to bound memory usage.

    Args:
        keys1 (np.ndarray): integer-encoded bitstrings of the first
            distribution.
        vals1 (np.ndarray): values of the first distribution.
        keys2 (np.ndarray): integer-encoded bitstrings of the second
            distribution.
        vals2 (np.ndarray): values of the second distribution.
        threshold (float, optional): entries with magnitude less than or
            equal to this value are discarded. Defaults to 0.
        max_size (int, optional): maximum number of elements in each chunk
            of the outer product. Defaults to 2**22.

    Returns:
        Tuple[np.ndarray, np.ndarray]: keys and values of the convolution.
    """
    if len(keys1) == 0 or len(keys2) == 0:
        return keys1[:0], vals1[:0]

    rows = max(1, max_size // len(keys2))
    chunks = [
        _xor_reduce(
            np.bitwise_xor.outer(keys1[i:i + rows], keys2).ravel(),
            np.multiply.outer(vals1[i:i + rows], vals2).ravel(),
        )
        for i in range(0, len(keys1), rows)
    ]
    return _xor_reduce(
        np.concatenate([k for k, _ in chunks]),
        np.concatenate([v for _, v in chunks]),
        threshold
    )


def _sparse_qp_correction(
    b_keys:         np.ndarray,
    b_vals:         np.ndarray,
    p_keys:         np.ndarray,
    p_vals:         np.ndarray,
    order:          int,
    threshold:      float,
    partitions:     Tuple[Tuple[Tuple[int, ...], ...], ...],
    max_iterations: int,
    tol:            float,
    n:              int,
) -> Tuple[np.ndarray, np.ndarray]:
    """QPRC on sparse distributions (see ``qp_readout_correction``).

    Every XOR convolution is evaluated as an outer product over the observed
    bitstrings, so the cost scales with their number rather than with 2^n.

    Args:
        b_keys (np.ndarray): integer-encoded measured bitstrings.
        b_vals (np.ndarray): measured counts.
        p_keys (np.ndarray): integer-encoded error bitstrings.
        p_vals (np.ndarray): normalized error probabilities.
        order (int): order k of the quasi-probabilistic inverse.
        threshold (float): quasi-probabilities with magnitude less than or
            equal to this value are discarded.
        partitions (Tuple[Tuple[Tuple[int, ...], ...], ...]): validated
            levels of disjoint partitions.
        max_iterations (int): maximum number of global corrections.
        tol (float): residual error below which global corrections stop.
        n (int): bitstring length.

    Returns:
        Tuple[np.ndarray, np.ndarray]: keys and values of the corrected
            (quasi-)counts.
    """
    for blocks in partitions:
        # The local inverses act on disjoint bits, so their XOR convolution
        # is their tensor product: Q = q_S1 q_S2 ... q_Sk
        Q_keys = np.zeros(1, dtype=p_keys.dtype)
        Q_vals = np.ones(1)
        for block in blocks:
            # Zeroing all bits outside of the block marginalizes p over the
            # block, while keeping its bitstrings embedded in the full space
            mask = sum(1 << (n - 1 - i) for i in block)
            if p_keys.dtype != object:
                mask = p_keys.dtype.type(mask)
            m_keys, m_vals = _xor_reduce(p_keys & mask, p_vals)
            q_keys, q_vals = _qp_inverse(
                m_keys, m_vals, order, threshold, block
            )
            Q_keys, Q_vals = _xor_convolve(
                Q_keys, Q_vals, q_keys, q_vals, threshold
            )
        Q_vals = Q_vals / Q_vals.sum()

        # Apply Q to both the data and the error distribution. The latter
        # becomes the residual error quasi-distribution p' = Q p, which is
        # closer to the identity, so that larger partitions can be inverted
        # next. Negligible counts are dropped to bound the data's support.
        b_keys, b_vals = _xor_convolve(
            b_keys, b_vals, Q_keys, Q_vals, threshold * b_vals.sum()
        )
        p_keys, p_vals = _xor_convolve(
            p_keys, p_vals, Q_keys, Q_vals, threshold
        )

    # Global correction over all qubits. This is repeated on the residual
    # error quasi-distribution until it sufficiently approximates the
    # identity, since a single correction can converge slowly if p is far
    # from the identity (e.g. after correcting over partitions in the
    # presence of correlated errors).
    for _ in range(max_iterations):
        q_keys, q_vals = _qp_inverse(p_keys, p_vals, order, threshold)
        b_keys, b_vals = _xor_convolve(
            b_keys, b_vals, q_keys, q_vals, threshold * b_vals.sum()
        )
        p_keys, p_vals = _xor_convolve(
            p_keys, p_vals, q_keys, q_vals, threshold
        )
        # L1 distance of the residual error quasi-distribution from the
        # identity (all weight on the all-zero bitstring)
        is_zero = p_keys == 0
        residual = (
            np.abs(p_vals[~is_zero]).sum()
            + abs(p_vals[is_zero].sum() - 1)
        )
        if residual <= tol:
            break
    else:
        _warn_not_converged(max_iterations, residual, tol)

    return b_keys, b_vals


@lru_cache(maxsize=16)
def _dense_qp_spectrum(
    p_keys:         Tuple[int, ...],
    p_vals:         Tuple[float, ...],
    n:              int,
    order:          int,
    partitions:     Tuple[Tuple[Tuple[int, ...], ...], ...],
    max_iterations: int,
    tol:            float,
) -> np.ndarray:
    """Walsh-Hadamard spectrum of the total QPRC operator.

    XOR convolution is diagonalized by the Walsh-Hadamard transform (WHT),
    WHT(a * b)[s] = WHT(a)[s] WHT(b)[s], where WHT(a)[s] =
    sum_x (-1)^(s . x) a(x). The WHT of the error distribution p at s is the
    readout attenuation of the parity Z_s. Each convolution in
    ``_sparse_qp_correction`` thus becomes an elementwise product of dense
    length-2^n spectra, without any truncation of the support, so the
    product of all partition and global corrections is a single spectrum
    Q(s). Correcting the data is then b -> WHT^-1(WHT(b) Q).

    The result depends only on the RR characterization and the settings, so
    it is cached: correcting many circuits with the same characterization
    computes it once. The returned array is read-only.

    Args:
        p_keys (Tuple[int, ...]): integer-encoded error bitstrings.
        p_vals (Tuple[float, ...]): normalized error probabilities.
        n (int): bitstring length.
        order (int): order k of the quasi-probabilistic inverse.
        partitions (Tuple[Tuple[Tuple[int, ...], ...], ...]): validated
            levels of disjoint partitions.
        max_iterations (int): maximum number of global corrections.
        tol (float): residual error below which global corrections stop.

    Returns:
        np.ndarray: length-2^n spectrum of the total correction.

    Raises:
        ValueError: if p0 <= 1/2 for any partition or for the global
            correction.
    """
    size = 1 << n
    idx = np.arange(size)
    p = np.zeros(size)
    np.add.at(p, np.array(p_keys, dtype=np.int64), p_vals)
    p_hat = _fwht(p)
    q_hat = np.ones(size)

    for blocks in partitions:
        # The local inverses act on disjoint bits, so the spectrum of their
        # tensor product is the product of their spectra. The marginal of p
        # over a block (embedded in the full space) has spectrum p_hat at
        # s & mask, and all-zero probability p(x & mask = 0).
        level_hat = np.ones(size)
        for block in blocks:
            mask = sum(1 << (n - 1 - i) for i in block)
            p0 = p[(idx & mask) == 0].sum()
            _check_p0(p0, block)
            level_hat *= _qp_inverse_spectrum(p_hat[idx & mask], p0, order)
        q_hat *= level_hat
        p_hat = p_hat * level_hat
        p = _fwht(p_hat) / size

    for _ in range(max_iterations):
        _check_p0(p[0])
        step_hat = _qp_inverse_spectrum(p_hat, p[0], order)
        q_hat *= step_hat
        p_hat = p_hat * step_hat
        p = _fwht(p_hat) / size
        # L1 distance of the residual error quasi-distribution from the
        # identity (all weight on the all-zero bitstring)
        residual = np.abs(p[1:]).sum() + abs(p[0] - 1)
        if residual <= tol:
            break
    else:
        _warn_not_converged(max_iterations, residual, tol)

    q_hat.setflags(write=False)
    return q_hat


def _qp_inverse_spectrum(
    p_hat: np.ndarray, p0: float, order: int
) -> np.ndarray:
    """Walsh-Hadamard spectrum of the order-k quasi-probabilistic inverse.

    The spectral counterpart of ``_qp_inverse``: since -e / p0 has spectrum
    -(p_hat - p0) / p0, q^(k) = c * sum_{j=0}^{2k-1} (-e / p0)^j has
    spectrum c * sum_j (-(p_hat - p0) / p0)^j. The normalization c (unit
    sum) fixes the spectrum to 1 at s = 0, where p_hat = 1.

    Args:
        p_hat (np.ndarray): spectrum of the (quasi-)probability
            distribution p.
        p0 (float): all-zero probability of p.
        order (int): order k of the inverse.

    Returns:
        np.ndarray: spectrum of the normalized inverse.
    """
    ratio = -(p_hat - p0) / p0
    ratio_0 = -(1. - p0) / p0
    series = sum(ratio ** j for j in range(2 * order))
    return series / sum(ratio_0 ** j for j in range(2 * order))


def _fwht(a: np.ndarray) -> np.ndarray:
    """Unnormalized fast Walsh-Hadamard transform.

    Computes WHT(a)[s] = sum_x (-1)^(s . x) a(x) in O(n 2^n) operations. The
    transform is its own inverse up to a factor of 1 / 2^n.

    Args:
        a (np.ndarray): array of length 2^n.

    Returns:
        np.ndarray: transformed array (a new array; a is unchanged).
    """
    size = a.size
    out = np.asarray(a, dtype=float)
    h = 1
    while h < size:
        out = out.reshape(size // (2 * h), 2, h)
        out = np.stack(
            [out[:, 0] + out[:, 1], out[:, 0] - out[:, 1]], axis=1
        ).reshape(size)
        h *= 2
    return out.copy() if out is a else out


def _validate_partitions(
    partitions: Sequence[Sequence[Sequence[int]]], n: int
) -> Tuple[Tuple[Tuple[int, ...], ...], ...]:
    """Check that each level of partitions has disjoint, in-range indices.

    Args:
        partitions (Sequence[Sequence[Sequence[int]]]): levels of
            partitions of bitstring indices.
        n (int): bitstring length.

    Returns:
        Tuple[Tuple[Tuple[int, ...], ...], ...]: the partitions as nested
            tuples (hashable, for caching).

    Raises:
        ValueError: if a level's blocks overlap or contain an index outside
            of [0, n).
    """
    validated = []
    for level in partitions:
        blocks = tuple(tuple(int(i) for i in block) for block in level)
        flat = [i for block in blocks for i in block]
        if len(flat) != len(set(flat)) or not all(0 <= i < n for i in flat):
            raise ValueError(
                f'Partition {[*blocks]} must contain disjoint bitstring'
                f' indices in [0, {n})!'
            )
        validated.append(blocks)
    return tuple(validated)


def _check_p0(p0: float, block: Tuple[int] | None = None) -> None:
    """Raise if the all-zero probability is too small to invert.

    Args:
        p0 (float): all-zero probability.
        block (Tuple[int] | None, optional): bitstring indices over which p
            is defined, used only for error messages. Defaults to None.

    Raises:
        ValueError: if p0 <= 1/2.
    """
    if p0 <= 0.5:
        where = f' over indices {block}' if block is not None else ''
        raise ValueError(
            f'The all-zero probability{where} ({p0:.3f}) must be greater'
            ' than 0.5 for the readout inverse to exist!'
        )


def _warn_not_converged(
    max_iterations: int, residual: float, tol: float
) -> None:
    """Log that the global QPRC corrections did not converge.

    Args:
        max_iterations (int): maximum number of global corrections.
        residual (float): final residual error.
        tol (float): target residual error.
    """
    logger.warning(
        f' QP readout correction did not converge after {max_iterations}'
        f' iteration(s): residual error = {residual:.2e} > {tol:.2e}.'
    )
