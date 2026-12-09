"""Module for storing and handling bitstring results.

All results are stored in a Results object.
"""
from __future__ import annotations

import copy
import itertools
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache, reduce
from inspect import signature
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray
from pandas import DataFrame
from uncertainties import ufloat

from qcal.math.entropy import classical_entropy
from qcal.math.probability import hellinger_fidelity, total_variation_distance

logger = logging.getLogger(__name__)

# Bitstrings of at most this many bits are QP readout corrected with dense
# Walsh-Hadamard transforms (2^n floats); longer ones sparsely. Likewise,
# confusion-matrix readout correction is dense for at most 2^20 possible dit
# strings, and uses M3 otherwise. Above 20 bits, dense QP readout correction
# is slower than sparse for typical shot counts (e.g. 26 s vs 2 s for 24
# bits with 4% errors and 1e4 shots), uses more memory, and is no more
# accurate.
_DENSE_MAX_BITS = 20


__all__ = (
    'PerShotResults', 'qp_readout_correction', 'readout_correction', 'Results'
)


class Results:
    """Results class.

    This class should be passed a dictionary which maps bitstrings to counts.

    Example:
        >>> results = Results({'11': 25, '00': 75})
        >>> results.dict  # sorted by bitstring
        {'00': 75, '11': 25}
        >>> results.n_shots, results.states
        (100, ('00', '11'))
        >>> results.ev  # <ZZ>
        1.0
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

        Example:
            >>> results = Results({'00': 75, '11': 25})
            >>> results.expectation_value()  # <ZZ>: both outcomes have +1
            1.0
            >>> results.expectation_value(0)  # <ZI>: 0.75 - 0.25
            0.5
            >>> Results({'00': 75, '01': 25}).expectation_value(-1)  # <IZ>
            0.5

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

    def apply_readout_correction(
        self,
        confusion_matrix: DataFrame,
        method:           str = 'auto',
        distance:         int | None = 3,
        tol:              float = 1e-6,
    ) -> None:
        """Apply local readout correction using a measured confusion matrix.

        See ``readout_correction`` for details.

        Args:
            confusion_matrix (DataFrame): confusion matrix measured using the
                ```qcal.benchmarking.fidelity.ReadoutFidelity``` module.
            method (str, optional): correction method, one of ``'auto'``,
                ``'dense'``, or ``'m3'``. Defaults to 'auto'.
            distance (int | None, optional): maximum Hamming distance used
                by M3. Defaults to 3.
            tol (float, optional): relative tolerance of the M3 linear
                solver. Defaults to 1e-6.
        """
        # Always correct the raw results so that repeated calls do not
        # compound the correction
        self._results = copy.deepcopy(self.__raw_results)
        self.__df = None
        self._confusion_matrix = None
        self._rr_char_results = None
        try:
            corrected = readout_correction(
                self, confusion_matrix, method=method, distance=distance,
                tol=tol
            )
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
        threshold:       float = 1e-5,
        partitions:      Sequence[Sequence[Sequence[int]]] | None = None,
        max_iterations:  int | None = None,
        tol:             float = 1e-3,
    ) -> None:
        """Apply quasi-probabilistic readout correction (QPRC).

        See ``qp_readout_correction`` for details. The results must have
        been obtained using randomized readout. The accuracy of the
        correction is mostly limited by the number of shots, since the
        inverse amplifies shot noise, especially for many qubits.

        Args:
            rr_char_results (Results | Dict): results of measuring the
                all-zero state with randomized readout.
            order (int, optional): order k of the quasi-probabilistic
                inverse. Defaults to 2.
            clip_to_zero (bool, optional): whether to set negative corrected
                counts to zero. Defaults to True.
            threshold (float, optional): quasi-probabilities with magnitude
                less than or equal to this value are discarded when
                constructing the inverse. Only used for bitstrings longer
                than 20 bits. Corrected counts at or below ``threshold``
                times the number of shots are also discarded. A lower
                threshold (e.g. 1e-6) is closer to the exact inverse, at
                the cost of more memory and time, but not necessarily
                closer to the ideal results. See ``qp_readout_correction``.
                Defaults to 1e-5.
            partitions (Sequence[Sequence[Sequence[int]]] | None, optional):
                levels of disjoint partitions of bitstring indices over
                which to correct before the global correction. If None,
                partitions are only used if p_0 <= 1/2. Defaults to None.
            max_iterations (int | None, optional): maximum number of global
                corrections. If None, 10 for bitstrings of at most 20 bits
                (where extra corrections are cheap) and 1 otherwise, where
                more rarely changes the results. Defaults to None.
            tol (float, optional): L1 distance between the residual error
                quasi-distribution and the identity below which no further
                global corrections are performed. Not used if
                ``max_iterations`` is 1. Defaults to 1e-3.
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

        The order of the indices sets the order of the dits in the
        marginalized dit strings.

        Example:
            >>> results = Results({'012': 10, '112': 5})
            >>> results.marginalize(0).dict
            {'0': 10, '1': 5}
            >>> results.marginalize((0, 2)).dict
            {'02': 10, '12': 5}
            >>> results.marginalize((2, 0)).dict  # reversed order
            {'20': 10, '21': 5}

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

        Example:
            >>> results = Results({'00': 90, '02': 5, '11': 5})
            >>> results.post_select().dict  # discards leaked '02'
            {'00': 90, '11': 5}
            >>> results.post_select('012').dict  # keeps everything
            {'00': 90, '02': 5, '11': 5}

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

        Example:
            >>> results = Results({'0': 500, '1': 500})
            >>> sub = results.subsample(100, seed=0)
            >>> sub.n_shots
            100
            >>> sub.dict == results.subsample(100, seed=0).dict  # same seed
            True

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

        Example:
            The example from the class docstring: ancilla 1 is measured in
            cycles 0 and 1, data qubit 0 in cycle 2, and shot 1 failed
            heralding (so is missing from every cycle).

            >>> shots = [0, 2, 3]
            >>> cycles = [
            ...     pd.DataFrame({1: [0, 1, 0]}, index=shots),
            ...     pd.DataFrame({1: [1, 0, 0]}, index=shots),
            ...     pd.DataFrame({0: [1, 1, 1]}, index=shots),
            ... ]
            >>> per_shot = PerShotResults.from_cycles(cycles, n_shots=4)
            >>> per_shot.columns
            ((0, 1), (1, 1), (2, 0))
            >>> per_shot.kept.tolist(), per_shot.shot_index.tolist()
            ([True, False, True, True], [0, 2, 3])
            >>> per_shot.outcomes.tolist()
            [[0, 1, 1], [1, 0, 1], [0, 0, 1]]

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

        Example:
            The example from the class docstring:

            >>> shots = [0, 2, 3]
            >>> per_shot = PerShotResults.from_cycles([
            ...     pd.DataFrame({1: [0, 1, 0]}, index=shots),
            ...     pd.DataFrame({1: [1, 0, 0]}, index=shots),
            ...     pd.DataFrame({0: [1, 1, 1]}, index=shots),
            ... ], n_shots=4)
            >>> record = per_shot.measurement_record()
            >>> record.columns.tolist(), record.index.tolist()
            ([(0, 1), (1, 1), (2, 0)], [0, 2, 3])
            >>> record.to_numpy().tolist()
            [[0, 1, 1], [1, 0, 1], [0, 0, 1]]
            >>> mid = per_shot.measurement_record(include_final=False)
            >>> mid.columns.tolist()  # drops the final (cycle 2) reads
            [(0, 1), (1, 1)]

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


def readout_correction(
    results:          Results | Dict,
    confusion_matrix: DataFrame,
    method:           str = 'auto',
    distance:         int | None = 3,
    tol:              float = 1e-6,
) -> Dict:
    """Perform readout correction using a measured confusion matrix.

    The full confusion matrix is modeled as the tensor product of the
    confusion matrices of each qudit, so correlated readout errors are not
    corrected. Two methods are available:

    - ``'dense'``: the exact inverse is applied over all d^n dit strings,
      one qudit at a time, in O(n d^n) time and memory. The corrected
      results contain every possible dit string.
    - ``'m3'``: matrix-free measurement mitigation (M3,
      https://arxiv.org/abs/2108.12518). The correction is restricted to
      the measured dit strings: the confusion matrix is reduced to the
      entries between measured dit strings that differ in at most
      ``distance`` dits, its columns are renormalized to unit sum, and the
      resulting linear system is solved iteratively. The cost scales with
      the number of distinct measured dit strings rather than d^n, so this
      scales to large numbers of qudits. It is approximate: no weight is
      assigned to dit strings that were never measured, so it is most
      accurate when the true distribution is concentrated on few dit
      strings relative to the number of shots.

    Each confusion matrix is row-stochastic, C[prep, meas] = P(meas | prep).
    A single qudit's confusion matrix has ('Meas State', level) columns;
    for multiple qudits, the columns are ('Q<i>', 'Meas State', level),
    and the qudits are ordered by i, from left to right in the dit strings.

    Example:
        A qubit prepared in 0 / 1 with probability 0.9 / 0.1 is measured
        with C = [[0.9, 0.1], [0.2, 0.8]], so 0 is read with probability
        0.9 * 0.9 + 0.1 * 0.2 = 0.83:

        >>> cmat = pd.DataFrame(
        ...     [[0.9, 0.1], [0.2, 0.8]],
        ...     columns=pd.MultiIndex.from_tuples(
        ...         [('Meas State', 0), ('Meas State', 1)]
        ...     ),
        ... )
        >>> readout_correction({'0': 830, '1': 170}, cmat)
        {'0': 900, '1': 100}
        >>> readout_correction({'0': 830, '1': 170}, cmat, method='m3')
        {'0': 900, '1': 100}

    Args:
        results (Results | Dict): results to correct, as a Results object
            or a dictionary of bitstring -> count.
        confusion_matrix (DataFrame): confusion matrix measured using the
            ```qcal.benchmarking.fidelity.ReadoutFidelity``` module.
        method (str, optional): correction method, one of ``'auto'``,
            ``'dense'``, or ``'m3'``. ``'auto'`` uses ``'dense'`` if there
            are at most 2^20 possible dit strings, and ``'m3'`` otherwise.
            Defaults to 'auto'.
        distance (int | None, optional): maximum Hamming distance between
            measured dit strings for which the reduced confusion matrix is
            computed. None uses no truncation (cost quadratic in the number
            of measured dit strings). Only used by ``'m3'``. Defaults to 3.
        tol (float, optional): relative tolerance of the iterative linear
            solver. Only used by ``'m3'``. Defaults to 1e-6.

    Returns:
        Dict: corrected results dictionary. If no correction is performed
            (e.g. the confusion matrix does not match the bitstrings), the
            input results dictionary is returned.

    Raises:
        ValueError: if ``method`` is not recognized, ``distance`` is
            negative, or the results are empty.
    """
    if method not in ('auto', 'dense', 'm3'):
        raise ValueError(
            f"method = {method!r} must be one of 'auto', 'dense', or 'm3'!"
        )
    if distance is not None and distance < 0:
        raise ValueError(f'distance = {distance} must be >= 0!')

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

    counts = results.dict if isinstance(results, Results) else results
    if not counts:
        raise ValueError('Cannot readout correct empty results!')

    if len(cmats) != len(next(iter(counts))):
        logger.warning(
            ' The number of confusion matrices does not match the length'
            ' of the provided bitstrings. No readout correction will be'
            ' performed!'
        )
        return counts

    # The levels of each qudit come from its own confusion matrix, not the
    # results, which may not contain every level (e.g. if only 0s were
    # measured)
    dims = [cmat.shape[0] for cmat in cmats]
    # Computed from the dictionary, since building the DataFrame of
    # probabilities is slow for many distinct dit strings
    n_shots = sum(counts.values())
    measured = {state: count / n_shots for state, count in counts.items()}
    if any(
        int(level) >= dim
        for state in measured for level, dim in zip(state, dims, strict=True)
    ):
        logger.warning(
            ' Some measured states contain levels outside of the'
            ' confusion matrices. No readout correction will be'
            ' performed!'
        )
        return counts

    if method == 'auto':
        dense = np.prod(dims, dtype=float) <= 2 ** _DENSE_MAX_BITS
        method = 'dense' if dense else 'm3'
    if method == 'dense':
        dtstrs, probs = _dense_readout_correction(measured, cmats)
    else:
        dtstrs = list(measured)
        probs = _m3_readout_correction(
            dtstrs, np.array(list(measured.values())), cmats, distance, tol
        )

    corr_counts = np.rint(probs * n_shots).astype(int)
    return dict(zip(dtstrs, corr_counts.tolist(), strict=True))


def qp_readout_correction(
    results:          Results | Dict,
    rr_char_results:  Results | Dict,
    order:            int = 2,
    clip_to_zero:     bool = True,
    threshold:        float = 1e-5,
    partitions:       Sequence[Sequence[Sequence[int]]] | None = None,
    max_iterations:   int | None = None,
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

    The accuracy of the correction is mostly limited by the number of shots,
    not by ``threshold`` or ``max_iterations``: the inverse amplifies the
    shot noise of the measured counts, more so for more qubits or larger
    readout errors. For example, for a 20-qubit GHZ state with independent
    4% readout errors, the correction reduces the total variation distance
    from the ideal distribution from 0.55 to 0.15 with 1e4 shots, even if
    the error distribution is known exactly, and to 0.07 and 0.03 with 1e5
    and 1e6 shots. The number of shots of ``rr_char_results`` matters less:
    1e4 instead of an exactly known error distribution only increases the
    distance from 0.15 to 0.18.

    Example:
        Measuring '00' with randomized readout characterizes the error
        distribution: here, each bit flips with probability 0.05, but never
        both at once. A circuit preparing '11' is measured with the same
        errors, and the correction recovers it:

        >>> rr_char = {'00': 900, '01': 50, '10': 50}
        >>> qp_readout_correction({'11': 900, '10': 50, '01': 50}, rr_char)
        {'11': 1000}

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
            ``order > 1``. Corrected counts at or below ``threshold`` times
            the number of shots are also discarded. Only used for
            bitstrings longer than 20 bits. A lower threshold (e.g. 1e-6)
            is closer to the exact inverse, at the cost of more memory and
            time, but not necessarily closer to the ideal results, since
            much of what it keeps is amplified shot noise. It is mainly
            useful with many shots (e.g. 1e6, where 1e-5 discards up to 10
            counts) if many bitstrings are expected with few counts each.
            Defaults to 1e-5.
        partitions (Sequence[Sequence[Sequence[int]]] | None, optional):
            levels of disjoint partitions of bitstring indices over which to
            correct before the global correction, e.g.
            ``[[(0,), (1,), (2,), (3,)], [(0, 1), (2, 3)]]``. Indices follow
            the same convention as ``Results.marginalize``. If None, no
            partitions are used if p_0 > 1/2; otherwise, partitions of size
            1, 2, 4, ... of adjacent indices are used. Defaults to None.
        max_iterations (int | None, optional): maximum number of global
            corrections. A warning is logged if the residual error has not
            converged to within ``tol`` after this many, unless this is 1
            (a single global correction). If None, 10 for bitstrings of at
            most 20 bits (where repeated corrections are cheap) and 1
            otherwise (where each repetition costs far more than the first
            correction). For bitstrings longer than 20 bits, more than 1
            rarely changes the results, since the residual error after the
            first correction is mostly below ``threshold``. Defaults to
            None.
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
    if max_iterations is not None and max_iterations < 1:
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
    if max_iterations is None:
        max_iterations = 10 if n <= _DENSE_MAX_BITS else 1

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

    Example:
        >>> majority_vote(Results({'000': 90, '010': 5, '111': 5})).dict
        {'0': 95, '1': 5}
        >>> tied = Results({'00': 90, '01': 6, '11': 4})
        >>> majority_vote(tied).dict  # '01' is tied and discarded
        {'0': 90, '1': 4}
        >>> majority_vote(tied, tie_break='0').dict
        {'0': 96, '1': 4}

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

    Example:
        A single bit that flips with probability 0.1 has the exact inverse
        (0.9 * '0' - 0.1 * '1') / 0.8, which has a negative
        quasi-probability:

        >>> keys = np.array([0, 1], dtype=np.uint64)
        >>> q_keys, q_vals = _qp_inverse(keys, np.array([0.9, 0.1]), order=1)
        >>> q_keys.tolist(), np.round(q_vals, 6).tolist()
        ([0, 1], [1.125, -0.125])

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

    Example:
        >>> for level in _default_partitions(5):
        ...     print(level)
        [(0,), (1,), (2,), (3,), (4,)]
        [(0, 1), (2, 3), (4,)]
        [(0, 1, 2, 3), (4,)]
        >>> _default_partitions(1)  # a single bit needs no partitions
        []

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
    back to arbitrary-precision Python integers. The leftmost bit is the
    most significant, so bit i of an n-bit string has value 2^(n - 1 - i).

    Example:
        >>> keys, vals, n = _to_xor_arrays({'101': 10, '011': 5})
        >>> keys.tolist(), vals.tolist(), n
        ([5, 3], [10.0, 5.0], 3)
        >>> int(keys[0] ^ keys[1])  # '101' + '011' mod 2 = '110'
        6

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

    Example:
        >>> keys = np.array([3, 1, 3], dtype=np.uint64)
        >>> k, v = _xor_reduce(keys, np.array([0.5, 0.25, 0.25]))
        >>> k.tolist(), v.tolist()  # sorted, with the two 3s merged
        ([1, 3], [0.25, 0.75])
        >>> keys = np.array([1, 2], dtype=np.uint64)
        >>> k, v = _xor_reduce(keys, np.array([1e-9, 1.]), threshold=1e-8)
        >>> k.tolist(), v.tolist()
        ([2], [1.0])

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

    This is how a stochastic bit-flip channel acts on a distribution: every
    bitstring x is flipped by every error bitstring y with probability
    b(y). For example, a Bell-state distribution {'00': 0.5, '11': 0.5}
    with an error {'00': 0.9, '01': 0.1} (bit 1 flips w.p. 0.1) becomes::

        '00' ^ '00' = '00'  0.5 * 0.9 = 0.45
        '00' ^ '01' = '01'  0.5 * 0.1 = 0.05
        '11' ^ '00' = '11'  0.5 * 0.9 = 0.45
        '11' ^ '01' = '10'  0.5 * 0.1 = 0.05

    Example:
        >>> bell = np.array([0, 3], dtype=np.uint64), np.array([0.5, 0.5])
        >>> flip = np.array([0, 1], dtype=np.uint64), np.array([0.9, 0.1])
        >>> keys, vals = _xor_convolve(*bell, *flip)
        >>> keys.tolist(), vals.tolist()
        ([0, 1, 2, 3], [0.45, 0.05, 0.05, 0.45])

    Args:
        keys1 (np.ndarray): integer-encoded bitstrings of the first
            distribution.
        vals1 (np.ndarray): values of the first distribution.
        keys2 (np.ndarray): integer-encoded bitstrings of the second
            distribution.
        vals2 (np.ndarray): values of the second distribution.
        threshold (float, optional): entries with magnitude less than or
            equal to this value are discarded. Parts of an entry computed
            in different chunks are pruned at threshold divided by the
            number of chunks before they are summed, which changes the
            retained entries by less than ``threshold``. Defaults to 0.
        max_size (int, optional): maximum number of elements in each chunk
            of the outer product. Defaults to 2**22.

    Returns:
        Tuple[np.ndarray, np.ndarray]: keys and values of the convolution.
    """
    if len(keys1) == 0 or len(keys2) == 0:
        return keys1[:0], vals1[:0]

    rows = max(1, max_size // len(keys2))
    starts = range(0, len(keys1), rows)
    # Each chunk is pruned before all chunks are merged, so that memory is
    # bounded by the size of the result rather than by that of the outer
    # product. Every bitstring receives at most one part from each chunk,
    # so pruning parts at threshold / (number of chunks) discards only
    # bitstrings that the final pruning would also discard, and changes
    # every other one by less than the threshold.
    chunk_threshold = threshold / len(starts)
    chunks = [
        _xor_reduce(
            np.bitwise_xor.outer(keys1[i:i + rows], keys2).ravel(),
            np.multiply.outer(vals1[i:i + rows], vals2).ravel(),
            chunk_threshold,
        )
        for i in starts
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
        # Zeroing all bits outside of a block marginalizes p over the block,
        # while keeping its bitstrings embedded in the full space. Every
        # marginal of this level is taken from the same p.
        marginals = []
        for block in blocks:
            mask = sum(1 << (n - 1 - i) for i in block)
            if p_keys.dtype != object:
                mask = p_keys.dtype.type(mask)
            marginals.append(
                (block, *_xor_reduce(p_keys & mask, p_vals))
            )

        # The local inverses act on disjoint bits, so applying them one by
        # one is equivalent to applying their tensor product Q = q_S1 q_S2
        # ... q_Sk, which is never constructed: its support grows
        # exponentially with the number of blocks. Each is applied to both
        # the data and the error distribution. The latter becomes the
        # residual error quasi-distribution p' = Q p, which is closer to the
        # identity, so that larger partitions can be inverted next.
        # Negligible counts are dropped to bound the data's support.
        cutoff = threshold * b_vals.sum()
        for block, m_keys, m_vals in marginals:
            b_keys, b_vals = _apply_qp_series(
                b_keys, b_vals, m_keys, m_vals, order, cutoff, block
            )
            p_keys, p_vals = _apply_qp_series(
                p_keys, p_vals, m_keys, m_vals, order, threshold, block
            )

    # Global correction over all qubits. This is repeated on the residual
    # error quasi-distribution until it sufficiently approximates the
    # identity, since a single correction can converge slowly if p is far
    # from the identity (e.g. after correcting over partitions in the
    # presence of correlated errors).
    for _ in range(max_iterations):
        # Apply the inverse to the data term by term, without constructing
        # it: its support grows as the cube of p's (for order 2), whereas
        # the terms applied to the data are pruned as they become negligible
        b_keys, b_vals = _apply_qp_series(
            b_keys, b_vals, p_keys, p_vals, order, threshold * b_vals.sum()
        )
        # The residual error is only needed to decide whether to repeat the
        # correction, so it is not computed for a single correction
        if max_iterations == 1:
            break
        q_keys, q_vals = _qp_inverse(p_keys, p_vals, order, threshold)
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


def _apply_qp_series(
    b_keys: np.ndarray,
    b_vals: np.ndarray,
    p_keys: np.ndarray,
    p_vals: np.ndarray,
    order:  int,
    cutoff: float = 0.,
    block:  Tuple[int] | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply the order-k quasi-probabilistic inverse of p to sparse data.

    Computes b * q^(k) = c * sum_{j=0}^{2k-1} b * E^j with E = -e / p0,
    without constructing q^(k). Each term is obtained from the previous one
    as b * E^(j+1) = (b * E^j) * E, so that every step costs |b * E^j| |E|
    rather than |b| |q^(k)|, where q^(k) has up to |E|^(2k-1) entries. The
    normalization c = 1 / sum_{j<2k} s^j, where s = sum(E) = -(1 - p0) /
    p0, is that of the untruncated series, so that the result is identical
    to b * q^(k) (``_qp_inverse``) if nothing is pruned.

    Entries of each term with magnitude less than or equal to ``cutoff``
    are discarded before the next term is computed. Since every entry of E
    has magnitude at most (1 - p0) / p0 < 1, as do all of them combined, a
    discarded entry v changes the result by at most |v| p0 / (2 p0 - 1) in
    L1 norm.

    Example:
        A single bit flips with probability 0.1. Measuring '1' 1000 times
        yields 900 '1's and 100 '0's. With E = {'1': -1/9} and
        c = 1 / (1 - 1/9) = 9/8::

            j = 0:  b         = {'0': 100,    '1': 900}
            j = 1:  b * E     = {'0': -100,   '1': -11.1}
            sum * c           = {'0': 0,      '1': 1000}

        >>> b = np.array([0, 1], dtype=np.uint64), np.array([100., 900.])
        >>> p = np.array([0, 1], dtype=np.uint64), np.array([0.9, 0.1])
        >>> keys, vals = _apply_qp_series(*b, *p, order=1, cutoff=1e-6)
        >>> keys.tolist(), np.round(vals, 6).tolist()
        ([1], [1000.0])

    Args:
        b_keys (np.ndarray): integer-encoded data bitstrings.
        b_vals (np.ndarray): data (quasi-)counts.
        p_keys (np.ndarray): integer-encoded error bitstrings.
        p_vals (np.ndarray): normalized error (quasi-)probabilities.
        order (int): order k of the inverse.
        cutoff (float, optional): entries with magnitude less than or equal
            to this value are discarded. Defaults to 0.
        block (Tuple[int] | None, optional): bitstring indices over which p
            is defined, used only for error messages. Defaults to None.

    Returns:
        Tuple[np.ndarray, np.ndarray]: keys and values of the corrected
            data.

    Raises:
        ValueError: if p0 <= 1/2.
    """
    is_zero = p_keys == 0
    p0 = p_vals[is_zero].sum()
    _check_p0(p0, block)

    e_keys, e_vals = p_keys[~is_zero], -p_vals[~is_zero] / p0
    s = e_vals.sum()
    norm = sum(s ** j for j in range(2 * order))

    t_keys, t_vals = b_keys, b_vals
    keys, vals = [t_keys], [t_vals]
    if len(e_keys) > 0:
        for _ in range(2 * order - 1):
            t_keys, t_vals = _xor_convolve(
                t_keys, t_vals, e_keys, e_vals, cutoff
            )
            if len(t_keys) == 0:
                break
            keys.append(t_keys)
            vals.append(t_vals)
    return _xor_reduce(
        np.concatenate(keys), np.concatenate(vals) / norm, cutoff
    )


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

    Example:
        A single bit that flips with probability 0.1 attenuates <Z> by
        p_hat[1] = 0.9 - 0.1 = 0.8. The correction undoes it, so the
        corrected spectrum p_hat * q_hat is 1 (no attenuation):

        >>> q_hat = _dense_qp_spectrum((0, 1), (0.9, 0.1), 1, 2, (), 10, 1e-3)
        >>> q_hat.tolist()
        [1.0, 1.25]
        >>> (_fwht(np.array([0.9, 0.1])) * q_hat).tolist()
        [1.0, 1.0]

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

    Example:
        A single bit that flips with probability 0.1 has spectrum
        [1, 0.8]. For a single bit, the order-1 inverse is already exact,
        so it multiplies the spectrum back to 1:

        >>> p_hat = _fwht(np.array([0.9, 0.1]))
        >>> q_hat = _qp_inverse_spectrum(p_hat, p0=0.9, order=1)
        >>> p_hat.tolist(), q_hat.tolist(), (p_hat * q_hat).tolist()
        ([1.0, 0.8], [1.0, 1.25], [1.0, 1.0])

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

    For a probability distribution over bitstrings, WHT(a)[s] is the
    expectation value of the Z-type Pauli with support s, e.g. index
    0b01 is <IZ> and 0b11 is <ZZ>.

    Example:
        >>> _fwht(np.array([1., 2., 3., 4.])).tolist()
        [10.0, -2.0, -4.0, 0.0]
        >>> (_fwht(_fwht(np.array([1., 2., 3., 4.]))) / 4).tolist()
        [1.0, 2.0, 3.0, 4.0]
        >>> _fwht(np.array([0.5, 0., 0., 0.5])).tolist()  # Bell state
        [1.0, 0.0, 0.0, 1.0]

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

    Nothing is logged if ``max_iterations`` is 1, since a single global
    correction was then requested and convergence is not expected.

    Args:
        max_iterations (int): maximum number of global corrections.
        residual (float): final residual error.
        tol (float): target residual error.
    """
    if max_iterations == 1:
        return
    logger.warning(
        f' QP readout correction did not converge after {max_iterations}'
        f' iteration(s): residual error = {residual:.2e} > {tol:.2e}.'
    )


def _dense_readout_correction(
    measured: Dict[str, float], cmats: List[np.ndarray]
) -> Tuple[List[str], np.ndarray]:
    """Exact confusion-matrix readout correction over all dit strings.

    Args:
        measured (Dict[str, float]): measured probability of each dit
            string.
        cmats (List[np.ndarray]): row-stochastic confusion matrix
            C[prep, meas] of each qudit.

    Returns:
        Tuple[List[str], np.ndarray]: every possible dit string and its
            corrected quasi-probability.
    """
    # Probability distribution over all possible dit strings, stored as an
    # n-dimensional array with one axis per qudit
    dims = [cmat.shape[0] for cmat in cmats]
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
    dtstrs = [
        ''.join(s) for s in itertools.product(
            *[[str(j) for j in range(dim)] for dim in dims]
        )
    ]
    return dtstrs, probs.ravel()


def _m3_readout_correction(
    states:   List[str],
    probs:    np.ndarray,
    cmats:    List[np.ndarray],
    distance: int | None,
    tol:      float,
    max_size: int = 2**24,
) -> np.ndarray:
    """Matrix-free measurement mitigation (M3) over the measured dit strings.

    Solves A p = probs, where A[x, y] = prod_i C_i[y_i, x_i] is the full
    confusion matrix reduced to the measured dit strings x, y that differ
    in at most ``distance`` dits, with columns renormalized to unit sum.

    Args:
        states (List[str]): distinct measured dit strings.
        probs (np.ndarray): measured probability of each dit string.
        cmats (List[np.ndarray]): row-stochastic confusion matrix
            C[prep, meas] of each qudit.
        distance (int | None): maximum Hamming distance between dit strings
            for which A is computed. None uses no truncation.
        tol (float): relative tolerance of the iterative solver.
        max_size (int, optional): maximum number of elements compared at
            once when computing Hamming distances, to bound memory usage.
            Defaults to 2**24.

    Returns:
        np.ndarray: corrected quasi-probability of each dit string.

    Raises:
        ValueError: if the iterative solver fails.
    """
    n, m = len(cmats), len(states)
    dits = np.array([[int(c) for c in s] for s in states], dtype=np.int64)
    max_dist = n if distance is None else distance

    # Stack the local confusion matrices (zero-padded to the largest
    # dimension) so that A can be gathered in a single indexing operation
    d = max(cmat.shape[0] for cmat in cmats)
    stacked = np.zeros((n, d, d))
    for i, cmat in enumerate(cmats):
        stacked[i, :cmat.shape[0], :cmat.shape[1]] = cmat

    # Sparse entries of A between dit strings within the Hamming distance,
    # computed in chunks of rows (measured dit strings x) to bound memory
    packed = _pack_dits(dits, d)
    dits_t = np.ascontiguousarray(dits.T)  # contiguous per-qudit gathers
    rows, cols, vals = [], [], []
    chunk = max(1, max_size // m)
    for start in range(0, m, chunk):
        x_t = dits_t[:, start:start + chunk]
        hamming = _hamming_distances(
            [plane[start:start + chunk] for plane in packed], packed
        )
        i, j = np.nonzero(hamming <= max_dist)
        rows.append(i + start)
        cols.append(j)
        # Multiply one qudit at a time, so that memory scales with the
        # number of pairs rather than pairs x qudits
        v = np.ones(len(i))
        for q in range(n):
            v *= stacked[q, dits_t[q, j], x_t[q, i]]
        vals.append(v)
    A = sp.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(m, m),
    )

    # Restore unit column sums, which truncation to the measured dit
    # strings breaks (weight leaking to unmeasured dit strings is dropped)
    A = A @ sp.diags(1. / np.asarray(A.sum(axis=0)).ravel())

    # Jacobi-preconditioned GMRES, starting from the measured distribution
    precond = sp.diags(1. / A.diagonal())
    tol_kwarg = 'rtol' if 'rtol' in signature(spla.gmres).parameters else 'tol'
    corrected, info = spla.gmres(
        A, probs, x0=probs, M=precond, atol=0., **{tol_kwarg: tol}
    )
    if info < 0:
        raise ValueError('M3 readout correction: the linear solver failed!')
    if info > 0:
        logger.warning(
            f' M3 readout correction did not converge to within tol = {tol}'
            f' after {info} iterations.'
        )
    return corrected


def _pack_dits(dits: np.ndarray, d: int) -> List[np.ndarray]:
    """Pack dit strings into bit planes for fast Hamming distances.

    Bit b of every dit is packed into its own array of 64-bit words (one
    bit per dit), so that two dit strings differ at a dit if any of their
    bit planes differ there.

    Qubits (d = 2) need a single plane, which is just the bitstring.
    Qutrits (d = 3) need two planes, since levels 0, 1, 2 are the binary
    numbers 00, 01, 10. For example, the qutrit strings '021', '011', and
    '120' are split into a plane for bit 0 and a plane for bit 1 of each
    dit::

        dit string   plane 0 (bit 0)   plane 1 (bit 1)
        '021'        0 0 1             0 1 0
        '011'        0 1 1             0 0 0
        '120'        1 0 0             0 1 0

    Each row of each plane is then packed into 64-bit words, padded with
    zeros, so that one word holds up to 64 dits. Comparing two dit strings
    then takes one XOR per word, rather than one comparison per dit.

    Example:
        >>> dits = np.array([[0, 2, 1], [0, 1, 1], [1, 2, 0]])
        >>> planes = _pack_dits(dits, d=3)
        >>> len(planes), planes[0].shape, planes[0].dtype
        (2, (3, 1), dtype('uint64'))
        >>> len(_pack_dits(np.zeros((5, 100), dtype=int), d=2))  # 2 words
        1

    Args:
        dits (np.ndarray): dit strings, with shape (m, n).
        d (int): number of levels per dit.

    Returns:
        List[np.ndarray]: one array of shape (m, ceil(n / 64)) of uint64
            words per bit plane.
    """
    m, n = dits.shape
    n_words = -(-n // 64)
    planes = []
    for b in range(max(1, int(d - 1).bit_length())):
        bits = np.zeros((m, 64 * n_words), dtype=np.uint8)
        bits[:, :n] = (dits >> b) & 1
        planes.append(
            np.packbits(bits, axis=1).view(np.uint64).reshape(m, n_words)
        )
    return planes


def _hamming_distances(
    planes1: List[np.ndarray], planes2: List[np.ndarray]
) -> np.ndarray:
    """Pairwise Hamming distances between packed dit strings.

    The Hamming distance between two dit strings is the number of dits at
    which they differ. For each 64-bit word, the bit planes of the two dit
    strings are XORed (1 where a bit differs) and ORed together across
    planes (1 where any bit of a dit differs, i.e. where the dit differs).
    The distance is the number of set bits, summed over all words. Using
    the bit planes from the ``_pack_dits`` example, '011' and '120' differ
    at every dit::

                        plane 0   plane 1
        '011'           0 1 1     0 0 0
        '120'           1 0 0     0 1 0
        XOR             1 1 1     0 1 0
        OR of planes    1 1 1               -> distance 3

    Note that a qutrit flip 1 <-> 2 changes both bits of the dit, but
    counts as a single differing dit, since the planes are ORed before
    counting.

    Example:
        >>> dits = np.array([[0, 2, 1], [0, 1, 1], [1, 2, 0]])
        >>> planes = _pack_dits(dits, d=3)
        >>> _hamming_distances(planes, planes)
        array([[0, 1, 2],
               [1, 0, 3],
               [2, 3, 0]], dtype=int32)
        >>> _hamming_distances([p[:1] for p in planes], planes)  # '021' only
        array([[0, 1, 2]], dtype=int32)

    Args:
        planes1 (List[np.ndarray]): bit planes of the first m1 dit strings,
            from ``_pack_dits``.
        planes2 (List[np.ndarray]): bit planes of the second m2 dit
            strings, from ``_pack_dits``.

    Returns:
        np.ndarray: number of differing dits, with shape (m1, m2).
    """
    # Accumulate one 64-bit word at a time, which is much faster than
    # summing over a trailing axis of words
    distances = np.zeros(
        (planes1[0].shape[0], planes2[0].shape[0]), dtype=np.int32
    )
    for w in range(planes1[0].shape[1]):
        diff = reduce(np.bitwise_or, [
            p1[:, None, w] ^ p2[None, :, w]
            for p1, p2 in zip(planes1, planes2, strict=True)
        ])
        distances += _popcount(diff)
    return distances


def _popcount(words: np.ndarray) -> np.ndarray:
    """Number of set bits in each 64-bit word.

    Uses ``np.bitwise_count`` if available (numpy >= 2.0), and otherwise
    looks up the number of set bits of each of the word's 8 bytes in a
    256-entry table.

    Example:
        >>> _popcount(np.array([0, 1, 7, 2**64 - 1], dtype=np.uint64))
        array([ 0,  1,  3, 64], dtype=uint8)

    Args:
        words (np.ndarray): array of uint64 words.

    Returns:
        np.ndarray: number of set bits, with the same shape as ``words``.
    """
    if hasattr(np, 'bitwise_count'):  # numpy >= 2.0
        return np.bitwise_count(words)
    table = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)
    return table[words.view(np.uint8)].reshape(*words.shape, 8).sum(axis=-1)
