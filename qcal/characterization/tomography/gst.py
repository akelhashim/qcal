"""Submodule for performing Gate Set Tomography (GST)

Relevant literature:
- https://quantum-journal.org/papers/q-2021-10-05-557/

Relevant code repos:
- https://www.pygsti.info/
- https://github.com/sandialabs/pyGSTi
"""
import logging
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import StrEnum
from functools import cache, cached_property, partial
from itertools import combinations
from typing import Any, Callable, Dict, List, NamedTuple, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pygsti
import pygsti.report.reportables as metrics
from IPython.display import clear_output, display
from matplotlib.colors import to_hex
from mpl_toolkits.axes_grid1 import make_axes_locatable
from numpy.typing import NDArray
from plotly.subplots import make_subplots
from pygsti.algorithms.fiducialpairreduction import (
    find_sufficient_fiducial_pairs_per_germ_greedy,
)
from pygsti.algorithms.fiducialselection import find_fiducials
from pygsti.algorithms.gaugeopt import gaugeopt_to_target
from pygsti.algorithms.germselection import find_germs
from pygsti.baseobjs import Basis
from pygsti.circuits.circuit import Circuit
from pygsti.data import DataSet
from pygsti.io import write_dataset, write_empty_protocol_data
from pygsti.modelmembers.instruments import Instrument
from pygsti.modelpacks import smq1Q_XYI, smq2Q_XYCPHASE
from pygsti.models.explicitmodel import ExplicitOpModel
from pygsti.models.modelconstruction import create_explicit_model
from pygsti.processors import QubitProcessorSpec
from pygsti.protocols import StandardGST, StandardGSTDesign
from pygsti.protocols.gst import ModelEstimateResults
from pygsti.protocols.protocol import ProtocolData
from pygsti.report.modelfunction import ModelFunction
from pygsti.tools import change_basis, ppvec_to_stdmx
from pygsti.tools.internalgates import standard_gatename_unitaries
from pygsti.tools.optools import (
    elementary_errorgens,
    elementary_errorgens_dual,
    fidelity,
    instrument_diamonddist,
    instrument_infidelity,
)
from pygsti.tools.optools import error_generator as op_error_generator
from pygsti.tools.optools import unitarity as op_unitarity
from scipy.stats import norm
from uncertainties import UFloat, ufloat, unumpy

from qcal.circuit import CircuitSet
from qcal.config import Config
from qcal.interface.pygsti.datasets import generate_pygsti_dataset
from qcal.interface.pygsti.transpiler import PyGSTiTranspiler
from qcal.plotting.utils import calculate_nrows_ncols
from qcal.post_processing.passes import (
    compute_conditional_counts,
    discard_heralded_shots,
    relabel_esp,
)
from qcal.post_processing.post_process import PostProcessor
from qcal.qpu.qpu import QPU
from qcal.results import Results
from qcal.settings import Settings
from qcal.transpilation.utils import GateMapper
from qcal.utils import (
    flatten,
    get_package_directory,
    save_init,
    save_to_pickle,
    split_ufloat_columns,
)

logger = logging.getLogger(__name__)


# Gate metric for each mode and gate: a float, or a ufloat if the mode has
# error bars.
GateMetrics = Dict[str, Dict[str, float | UFloat]]

# Gate metrics, each called as fn(target_op, op, basis).
_GATE_METRICS = {
    'avg_gate_infidelity': metrics.avg_gate_infidelity,
    'diamond_norm': metrics.half_diamond_norm,
    'eigenvalue_avg_gate_infidelity': metrics.eigenvalue_avg_gate_infidelity,
    'eigenvalue_diamond_norm': metrics.eigenvalue_diamondnorm,
    'eigenvalue_entanglement_infidelity': (
        metrics.eigenvalue_entanglement_infidelity
    ),
    'entanglement_infidelity': metrics.entanglement_infidelity,
    # (Lambdas defer the lookup of helpers defined at the bottom.)
    'generator_infidelity': lambda a, b, basis: _generator_infidelity(
        a, b, basis
    ),
    'jtrace_diff': metrics.jtrace_diff,
    'total_error': lambda a, b, basis: _total_error(a, b, basis),
}
# pyGSTi's instrument metrics, each called as fn(instrument,
# target_instrument, basis). Reported alongside the gates under the
# matching gate metric name. (The lambda defers the lookup of the helper,
# which is defined at the bottom of the module.)
_INSTRUMENT_METRICS = {
    'diamond_norm': lambda a, b, basis: _instrument_half_diamond_norm(
        a, b, basis
    ),
    'entanglement_infidelity': instrument_infidelity,
}
# Every quantity that GST error bars are computed for.
_ERROR_BAR_METRICS = (
    *_GATE_METRICS, 'unitarity', 'ptm', 'state_prep_fidelity',
    'error_generator_rates', 'error_budget'
)
# Types of elementary error generators, in the order of the rates in
# GST.error_generator_rates: Hamiltonian, Stochastic, Pauli-Correlation,
# and Active (anti-symmetric).
_ERRORGEN_TYPES = ('H', 'S', 'C', 'A')
# Types of elementary error generators in the error budget, in the order
# of its rows: coherent (Hamiltonian) and stochastic.
_BUDGET_TYPES = ('H', 'S', 'C+A')
# Legend names of the error budget types in plot_error_budget.
_BUDGET_TYPE_NAMES = {
    'H': 'Hamiltonian', 'S': 'Stochastic', 'C+A': 'Correlation + Active'
}
# Columns of the error budget: the two ways of totaling the errors.
_BUDGET_METRICS = ('generator_infidelity', 'total_error')
_BUDGET_BAR_WIDTH = 0.6
# Columns of the GST summary table.
_SUMMARY_METRICS = (*_GATE_METRICS, 'unitarity')
# Column labels of the displayed GST summary table.
_METRIC_LABELS = {
    'avg_gate_infidelity': 'Avg. Gate Infidelity',
    'diamond_norm': 'Diamond Norm',
    'eigenvalue_avg_gate_infidelity': 'Eigenvalue Avg. Gate Infidelity',
    'eigenvalue_diamond_norm': 'Eigenvalue Diamond Norm',
    'eigenvalue_entanglement_infidelity':
        'Eigenvalue Entanglement Infidelity',
    'entanglement_infidelity': 'Entanglement Infidelity',
    'generator_infidelity': 'Generator Infidelity',
    'jtrace_diff': 'Jamiolkowski Trace Distance',
    'total_error': 'Total Error',
    'unitarity': 'Unitarity',
}
# Confidence level (%) whose two-sided interval is +/- 1 sigma (68.27%).
_ONE_SIGMA_CONFIDENCE_LEVEL = 100 * (2 * norm.cdf(1) - 1)
# Confidence level (%) of the Hessian confidence intervals in the HTML
# report.
_REPORT_CONFIDENCE_LEVEL = 95.0
# Pauli labels of the rows/columns of a PTM, by its size.
_PTM_PAULI_LABELS = {
    4: ['I', 'X', 'Y', 'Z'],
    16: [
        'II', 'IX', 'IY', 'IZ', 'XI', 'XX', 'XY', 'XZ',
        'YI', 'YX', 'YY', 'YZ', 'ZI', 'ZX', 'ZY', 'ZZ'
    ],
}


class GSTMode(StrEnum):
    """Common GST modes: how the estimated model is parameterized.

    Each mode is fit separately, and the results (e.g. ``GST.models``) are
    keyed by mode. Every mode but 'Target' is the name of a pyGSTi model
    parameterization, so GST also accepts any other parameterization that
    pyGSTi supports, as a string. Members are strings, so they compare
    equal to their values, e.g. ``gst.models[GSTMode.CPTPLND]`` and
    ``gst.models['CPTPLND']`` are the same model.

    Example:
        >>> GSTMode.CPTPLND == 'CPTPLND'
        True
        >>> f'{GSTMode.H_S}'
        'H+S'
        >>> GSTMode('full TP')
        <GSTMode.FULL_TP: 'full TP'>

    Attributes:
        TARGET (str): the target (ideal) model, not fit to the data.
        FULL (str): fully unconstrained.
        TP (str): trace-preserving.
        FULL_TP (str): trace-preserving (same as 'TP').
        CPTP (str): completely positive and trace-preserving, as the
            exponential of a Lindbladian error generator.
        CPTPLND (str): CPTP, in pyGSTi's 'CPTPLND' Lindbladian
            parameterization.
        GLND (str): a general (not necessarily CP) Lindbladian error
            generator.
        H_S (str): Hamiltonian and stochastic Pauli errors only (CPTP).
        S (str): stochastic Pauli errors only (CPTP).
        H (str): Hamiltonian errors only (unitary).
        STATIC (str): no free parameters, so the target model is only
            tested against the data.
    """

    TARGET = 'Target'
    FULL = 'full'
    TP = 'TP'
    FULL_TP = 'full TP'
    CPTP = 'CPTP'
    CPTPLND = 'CPTPLND'
    GLND = 'GLND'
    H_S = 'H+S'
    S = 'S'
    H = 'H'
    STATIC = 'static'


class ErrorBarMethod(StrEnum):
    """How GST computes error bars (see ``GST``).

    Members are strings, so they compare equal to their values.

    Example:
        >>> ErrorBarMethod.HESSIAN == 'hessian'
        True
        >>> ErrorBarMethod('parametric bootstrap')
        <ErrorBarMethod.PARAMETRIC_BOOTSTRAP: 'parametric bootstrap'>

    Attributes:
        HESSIAN (str): linear propagation of the Hessian-based confidence
            region of the likelihood around each estimate (cheap).
        BOOTSTRAP (str): non-parametric bootstrap: refit GST to resampled
            measured counts.
        PARAMETRIC_BOOTSTRAP (str): parametric bootstrap: refit each mode
            to counts simulated from its own estimate.
    """

    HESSIAN = 'hessian'
    BOOTSTRAP = 'bootstrap'
    PARAMETRIC_BOOTSTRAP = 'parametric bootstrap'


def GST(
    qpu:              QPU,
    config:           Config,
    qubit_labels:     Sequence[int | Tuple[int]],
    pspec:            QubitProcessorSpec | None = None,
    target_model:     ExplicitOpModel | None = None,
    prep_fiducials:   Sequence[Circuit] | None = None,
    meas_fiducials:   Sequence[Circuit] | None = None,
    germs:            Sequence[Circuit] | None = None,
    circuit_depths:   Sequence[int] = (1, 2, 4, 8, 16, 32, 64, 128, 256),
    modes:            Sequence[GSTMode | str] = (
        'full TP', 'CPTPLND', 'Target', 'H+S', 'S'
    ),
    fpr:              bool = False,
    error_bar_method: ErrorBarMethod | str | None = None,
    n_bootstrap:      int = 30,
    **kwargs
) -> Callable:
    """Gate Set Tomography.

    Error bars on the estimated PTMs, gate metrics, error generator rates,
    and state-prep fidelity are computed in ``analyze()`` when
    ``error_bar_method`` is set. The metric properties (e.g.
    ``diamond_norm``) then hold ``uncertainties.ufloat`` values, and ``ptm``
    holds arrays of ufloats (``uncertainties.unumpy``), whose ``std_dev`` is one
    standard deviation (1 sigma), as ``uncertainties`` assumes. Modes without
    error bars (the 'Target' mode, or all modes when ``error_bar_method`` is
    None) hold plain floats and arrays.

    - 'hessian': linear propagation of the Hessian-based confidence
      region of the likelihood around each estimate (cheap). 95%
      confidence intervals are also added to the HTML report; note
      that these are wider than the 1-sigma ufloats (1.96 sigma).
    - 'bootstrap': non-parametric bootstrap. The measured counts are
      resampled ``n_bootstrap`` times and GST is refit to each resampled
      dataset. Each error bar is the standard deviation over the refits.
      Expensive: each sample is a full GST fit.
    - 'parametric bootstrap': as 'bootstrap', but the counts are
      simulated from each mode's own estimate and only that mode is
      refit. Costs one GST fit per mode per sample.

    Args:
        qpu (QPU): custom QPU object.
        config (Config): qcal Config object.
        qubit_labels (Sequence[int | Tuple[int]]): a list specifying
            sets of system labels on which to perform GST.
        pspec (QubitProcessorSpec | None, optional): a pyGSTi
            ProcessorSpec object. Defaults to None.
        target_model (ExplicitOpModel | None, optional): a pyGSTi
            Model object. Defaults to None.
        prep_fiducials (Sequence[Circuit] | None, optional): a list
            of pyGSTi fiducial circuits. Defaults to None.
        meas_fiducials (Sequence[Circuit] | None, optional): a list
            of pyGSTi fiducial circuits. Defaults to None.
        germs (Sequence[Circuit] | None, optional): a list of pyGSTi
            germ circuits. Defaults to None.
        circuit_depths (Sequence[int], optional): a list of positive
            integers specifying the circuit depths. Defaults to
            ``[1, 2, 4, 8, 16, 32, 64, 128, 256]``.
        modes (Sequence[GSTMode | str], optional): the modes to fit,
            i.e. the parameterizations/constraints of the estimated
            model. Each is a ``GSTMode`` (e.g. ``GSTMode.CPTPLND``), its
            string value (e.g. 'CPTPLND'), or the name of any other
            pyGSTi model parameterization. 'Target' uses the target
            (ideal) gates as the estimate. Bad or repeated modes raise a
            ValueError on construction. Defaults to
            ``('full TP', 'CPTPLND', 'Target', 'H+S', 'S')``.
        fpr (bool, optional): whether to use Fiducial Pair Reduction
            (FPR). Defaults to False.
        error_bar_method (ErrorBarMethod | str | None, optional): how to
            compute error bars: an ``ErrorBarMethod`` or its value
            ('hessian', 'bootstrap', 'parametric bootstrap'), or None
            for no error bars. Defaults to None.
        n_bootstrap (int, optional): number of bootstrap samples. Only
            used by the bootstrap methods. Defaults to 30.

    Returns:
        Callable: GST class instance.
    """

    class GST(qpu):
        """GST protocol."""

        @save_init
        def __init__(
            self,
            config:           Config,
            qubit_labels:     Sequence[int | Tuple[int]],
            pspec:            QubitProcessorSpec | None = None,
            target_model:     ExplicitOpModel | None = None,
            prep_fiducials:   Sequence[Circuit] | None = None,
            meas_fiducials:   Sequence[Circuit] | None = None,
            germs:            Sequence[Circuit] | None = None,
            circuit_depths:   Sequence[int] = (
                1, 2, 4, 8, 16, 32, 64, 128, 256
            ),
            modes:            Sequence[GSTMode | str] = (
                'full TP', 'CPTPLND', 'Target', 'H+S', 'S'
            ),
            fpr:              bool = False,
            error_bar_method: ErrorBarMethod | str | None = None,
            n_bootstrap:      int = 30,
            **kwargs
        ) -> None:
            logger.info(f" pyGSTi version: {pygsti.__version__}\n")

            error_bar_method = _error_bar_method(error_bar_method)
            modes = _gst_modes(modes, target_model)
            if (
                error_bar_method in (
                    ErrorBarMethod.BOOTSTRAP,
                    ErrorBarMethod.PARAMETRIC_BOOTSTRAP,
                )
                and n_bootstrap < 2
            ):
                raise ValueError(
                    f"n_bootstrap must be at least 2. Got: {n_bootstrap}"
                )

            if len(circuit_depths) >= 2 and not np.allclose(
                circuit_depths,
                np.geomspace(
                    circuit_depths[0], circuit_depths[-1], len(circuit_depths)
                )
            ):
                raise ValueError(
                    "circuit_depths must be exponentially spaced "
                    f"(e.g., [1, 2, 4, 8, 16, ...]). Got: {circuit_depths}"
                )

            self._qubit_labels = qubit_labels
            self._qubits = sorted(flatten(qubit_labels))
            self._pspec = pspec
            self._target_model = target_model
            self._prep_fiducials = prep_fiducials
            self._meas_fiducials = meas_fiducials
            self._germs = germs
            self._circuit_depths = circuit_depths
            self._modes = modes
            self._fpr = fpr
            self._error_bar_method = error_bar_method
            self._n_bootstrap = n_bootstrap

            self._protocol = None
            self._edesign = None
            self._data = None
            self._dataset = None
            self._results = None
            self._circuits = None
            self._report = None
            self._error_bars = {}
            self._bootstrap_models = {}

            transpiler = kwargs.get('transpiler', PyGSTiTranspiler())
            kwargs.pop('transpiler', None)
            qpu.__init__(self, config=config, transpiler=transpiler, **kwargs)

        @cached_property
        def avg_gate_infidelity(self) -> GateMetrics:
            """Average gate infidelity for the gates in the gate set.

            Returns:
                Dict[str, Dict[str, float | UFloat]]: average gate infidelity
                    for each gate in the gate set for each model. Values are
                    ufloats for modes with error bars.
            """
            return self._metric_by_mode('avg_gate_infidelity')

        @property
        def bootstrap_models(self) -> Dict[str, List[ExplicitOpModel]]:
            """Gauge-optimized models refit to each bootstrap sample.

            Empty unless ``error_bar_method`` is a bootstrap method.

            Returns:
                Dict[str, List[ExplicitOpModel]]: bootstrap models for each
                    mode.
            """
            return self._bootstrap_models

        @property
        def circuit_depths(self) -> Sequence[int]:
            """GST circuit depths.

            Returns:
                Sequence[int]: GST max circuit depths.
            """
            return self._circuit_depths

        @property
        def data(self) -> ProtocolData | None:
            """pyGSTi data object.

            Returns:
                ProtocolData | None: pyGSTi data object.
            """
            return self._data

        @property
        def dataset(self) -> DataSet | None:
            """pyGSTi dataset object.

            Returns:
                DataSet | None: pyGSTi dataset object.
            """
            return self._dataset

        @cached_property
        def diamond_norm(self) -> GateMetrics:
            """Diamond norm for the gates in the gate set.

            Returns:
                Dict[str, Dict[str, float | UFloat]]: diamond norm for each
                    gate in the gate set for each model. Values are ufloats for
                    modes with error bars.
            """
            return self._metric_by_mode('diamond_norm')

        @property
        def edesign(self) -> StandardGSTDesign | None:
            """pyGSTi edesign.

            Returns:
                StandardGSTDesign | None: pyGSTi edesign.
            """
            return self._edesign

        @cached_property
        def eigenvalue_avg_gate_infidelity(self) -> GateMetrics:
            """Eigenvalue average gate infidelity for the gates in the gate set.

            Returns:
                Dict[str, Dict[str, float | UFloat]]: eigenvalue average gate
                    infidelity for each gate in the gate set for each model.
                    Values are ufloats for modes with error bars.
            """
            return self._metric_by_mode('eigenvalue_avg_gate_infidelity')

        @cached_property
        def eigenvalue_diamond_norm(self) -> GateMetrics:
            """Eigenvalue diamond norm for the gates in the gate set.

            Returns:
                Dict[str, Dict[str, float | UFloat]]: eigenvalue diamond norm
                    for each gate in the gate set for each model. Values are
                    ufloats for modes with error bars.
            """
            return self._metric_by_mode('eigenvalue_diamond_norm')

        @cached_property
        def eigenvalue_entanglement_infidelity(self) -> GateMetrics:
            """Eigenvalue entanglement infidelity for the gates in the gate set.

            Returns:
                Dict[str, Dict[str, float | UFloat]]: eigenvalue entanglement
                    infidelity for each gate in the gate set for each model.
                    Values are ufloats for modes with error bars.
            """
            return self._metric_by_mode('eigenvalue_entanglement_infidelity')

        @cached_property
        def entanglement_infidelity(self) -> GateMetrics:
            """Entanglement infidelity for the gates in the gate set.

            Returns:
                Dict[str, Dict[str, float | UFloat]]: entanglement infidelity
                    for each gate in the gate set for each model. Values are
                    ufloats for modes with error bars.
            """
            return self._metric_by_mode('entanglement_infidelity')

        @property
        def error_bar_method(self) -> ErrorBarMethod | None:
            """Method used to compute the error bars.

            Returns:
                ErrorBarMethod | None: the method (equal to its string,
                    e.g. 'hessian'), or None for no error bars.
            """
            return self._error_bar_method

        @cached_property
        def error_budget(self) -> pd.DataFrame:
            """Error budget of each gate, by error type and support.

            The error budget of Madzik et al., Nature 601, 348 (2022)
            (arXiv:2106.03082, Fig. 3 and Methods), with the error
            metrics of Blume-Kohout et al., PRX Quantum 3, 020335 (2022)
            (arXiv:2103.01928, Sec. V), built from all the rates in
            ``error_generator_rates``. Per gate, the J-probability
            ``eps = sum_P s_P`` and the J-amplitude ``theta`` (see
            below) total to either:

            - 'generator_infidelity': ``eps + theta^2``. To first order,
              the entanglement infidelity: the average error in a random
              circuit.
            - 'total_error': ``eps + theta``. Approximates the maximal
              rate at which errors can add up in any circuit (the diamond
              norm is ``O(eps + theta)``; see ``diamond_norm`` for its
              exact value).

            ``theta = ||(1 - |Psi><Psi|) rho_J(L) |Psi>||``, where
            ``rho_J(L)`` is the Choi state of the error generator ``L``.
            It is the norm of an amplitude ``alpha_R`` on each Pauli
            ``R``, to which each elementary generator contributes:
            ``H_R`` adds ``-i h_R``, a 'C' generator of commuting Paulis
            ``P, Q`` adds ``+-c_PQ`` to ``R ~ PQ``, and an 'A' generator
            of anticommuting ``P, Q`` adds ``+-a_PQ`` to ``R ~ PQ`` (the
            others add nothing). So ``theta^2 = sum_R (h_R^2 +
            ca_R^2)``, with ``ca_R`` the summed 'C' and 'A'
            contributions to ``R``. H never interferes with C or A, but C
            and A can cancel each other, so they are reported together.
            Without 'C' and 'A' rates, ``theta = sqrt(sum_P h_P^2)``, as
            in Madzik et al. The 'A' rates carry, e.g., the non-unital
            part of amplitude damping (T1).

            Rows are indexed by ('Mode', 'Gate', 'Type', 'Support'):
            'Type' is 'H' (Hamiltonian), 'S' (stochastic), or 'C+A'
            (Pauli-correlation and active), and 'Support' names the
            qubits that the Pauli ``P`` (for 'S') or ``R`` (for 'H' and
            'C+A') acts on, e.g. 'Q3', 'Q4', or 'Q3Q4' for a gate set on
            qubits (3, 4). The 'S' rows are ``sum s_P``. The 'H' and
            'C+A' rows of 'generator_infidelity' are ``sum h_R^2`` and
            ``sum ca_R^2``; those of 'total_error' split ``theta`` in
            proportion to these (e.g. ``sum h_R^2 / theta``), since
            amplitudes add in quadrature. So, for both columns, the rows
            of a gate add up to its ``generator_infidelity`` or
            ``total_error``, e.g. ``budget.loc[('CPTPLND',
            'CZ(3, 4)')].sum()``. Values are ufloats for modes with
            error bars.

            Returns:
                pd.DataFrame: 'generator_infidelity' and 'total_error'
                    contributions for each mode, gate, type, and support.
            """
            index, budgets = [], []
            for mode, gates in self._metric_by_mode('error_budget').items():
                model = self.models[mode]
                supports = _support_names(model)
                rows = [
                    (typ, support)
                    for typ in _BUDGET_TYPES for support in supports
                ]
                for gate, budget in gates.items():
                    index.extend((mode, gate, *row) for row in rows)
                    budgets.extend(budget)
            return pd.DataFrame(
                budgets if budgets else None,
                index=pd.MultiIndex.from_tuples(
                    index, names=['Mode', 'Gate', 'Type', 'Support']
                ),
                columns=list(_BUDGET_METRICS),
            )

        @cached_property
        def error_generator(self) -> Dict[str, Dict[str, NDArray]]:
            """Error generator of each gate in the gate set.

            The post-gate error generator ``L = log(G T^-1)`` of each
            estimated gate ``G`` relative to its target ``T``, so that
            ``G = exp(L) T`` (pyGSTi's 'logGTi' convention, which is also
            how its Lindbladian 'CPTPLND' models compose the error with
            the target). ``L`` is in the normalized Pauli-product ('pp')
            basis, like the PTMs. For a gate far from its target, pyGSTi
            falls back to an approximate real log (with a warning); if
            that fails too, the gate gets a NaN matrix.

            Returns:
                Dict[str, Dict[str, NDArray]]: error generator for each
                    gate in the gate set for each model.
            """
            return {
                mode: {
                    _gate_label(gl, model): _error_generator(
                        model.operations[gl].to_dense(),
                        self._target_model.operations[gl].to_dense()
                    )
                    for gl in model.operations
                }
                for mode, model in self.models.items()
            }

        @cached_property
        def error_generator_rates(self) -> pd.DataFrame:
            """Elementary error generator rates of each gate.

            ``error_generator`` projected onto the elementary error
            generators of Blume-Kohout et al., PRX Quantum 3, 020335
            (2022), built from the unnormalized Pauli operators ``P, Q``:

            - 'H' (Hamiltonian): ``H_P[rho] = -i[P, rho]``. A coherent
              rotation ``exp(-i theta/2 P)`` has rate ``theta / 2``.
            - 'S' (Pauli stochastic): ``S_P[rho] = P rho P - rho``. A
              Pauli channel that applies ``P`` with a small probability
              ``p`` has rate ``p``, to first order.
            - 'C' (Pauli-correlation): ``C_{P,Q}[rho] = P rho Q + Q rho P
              - 1/2 {{P, Q}, rho}``.
            - 'A' (active): ``A_{P,Q}[rho] = i(P rho Q - Q rho P + 1/2
              {[P, Q], rho})``.

            So that ``L = sum_P h_P H_P + s_P S_P + sum_{P<Q} c_PQ C_PQ +
            a_PQ A_PQ``. To first order, the ``generator_infidelity``
            (see ``error_budget``) is the entanglement infidelity.

            Rows are indexed by ('Mode', 'Gate', 'Type', 'Pauli'), where
            'Pauli' is the Pauli label ('XI') or, for 'C' and 'A', a
            comma-separated pair ('XI,YI'). The first character of a
            Pauli label acts on the first qubit of the gate set. The
            single 'Rate' column holds ufloats for modes with error bars,
            e.g. ``rates.loc[('CPTPLND', 'CZ(0, 1)', 'H', 'ZZ'),
            'Rate']``.

            Returns:
                pd.DataFrame: rate of every elementary error generator,
                    for each mode and gate.
            """
            index, rates = [], []
            for mode, gates in self._metric_by_mode(
                'error_generator_rates'
            ).items():
                labels = _errorgen_projector(self.models[mode].dim)[0]
                for gate, values in gates.items():
                    index.extend(
                        (mode, gate, typ, pauli) for typ, pauli in labels
                    )
                    rates.extend(values)
            return pd.DataFrame(
                {'Rate': rates},
                index=pd.MultiIndex.from_tuples(
                    index, names=['Mode', 'Gate', 'Type', 'Pauli']
                ),
            )

        @cached_property
        def generator_infidelity(self) -> GateMetrics:
            """Generator infidelity for the gates in the gate set.

            ``eps + theta^2`` (Madzik et al., arXiv:2106.03082;
            Blume-Kohout et al., arXiv:2103.01928), with the
            J-probability ``eps = sum_P s_P`` and the J-amplitude
            ``theta`` of the error generator, from all of its 'H', 'C',
            and 'A' rates (``theta = sqrt(sum_P h_P^2)`` if there are no
            'C' and 'A' rates). To first order, the entanglement
            infidelity. See ``error_budget`` for its definition and
            breakdown.

            Returns:
                Dict[str, Dict[str, float | UFloat]]: generator infidelity
                    for each gate in the gate set for each model. Values
                    are ufloats for modes with error bars.
            """
            return self._metric_by_mode('generator_infidelity')

        @property
        def germs(self) -> Sequence[Circuit] | None:
            """GST germs.

            Returns:
                Sequence[Circuit] | None: GST germs.
            """
            return self._germs

        @cached_property
        def jtrace_diff(self) -> GateMetrics:
            """Jamiolkowski trace distance for the gates in the gate set.

            Returns:
                Dict[str, Dict[str, float | UFloat]]: Jamiolkowski trace
                    distance for each gate in the gate set for each model.
                    Values are ufloats for modes with error bars.
            """
            return self._metric_by_mode('jtrace_diff')

        @property
        def meas_fiducials(self) -> Sequence[Circuit] | None:
            """GST measurement fiducials.

            Returns:
                Sequence[Circuit] | None: GST measurement fiducials.
            """
            return self._meas_fiducials

        @cached_property
        def models(self) -> Dict[str, ExplicitOpModel]:
            """pyGSTi models object.

            Returns:
                Dict[str, ExplicitOpModel]: pyGSTi models object.
            """
            return {
                mode: self._results.estimates[mode].models['stdgaugeopt']
                for mode in self._modes
            }

        @property
        def modes(self) -> Tuple[str, ...]:
            """GST model types.

            Returns:
                Tuple[str, ...]: GST modes, as plain strings.
            """
            return self._modes

        @cached_property
        def POVM(self) -> Dict[str, Dict[str, NDArray]]:
            """Estimated Hilbert-Schmidt vectors for the POVM effects.

            Returns:
                Dict[str, Dict[str, NDArray]]: POVM effects.
            """
            return {
                mode: {
                    effect: model.effects[effect].to_dense()
                    for effect in model.effects
                }
                for mode, model in self.models.items()
            }

        @property
        def prep_fiducials(self) -> Sequence[Circuit] | None:
            """GST preparation fiducials.

            Returns:
                Sequence[Circuit] | None: GST preparation fiducials.
            """
            return self._prep_fiducials

        @property
        def process_infidelity(self) -> GateMetrics:
            """Process infidelity for the gates in the gate set.

            Returns:
                Dict[str, Dict[str, float | UFloat]]: process infidelity for
                    each gate in the gate set for each model. Values are
                    ufloats for modes with error bars.
            """
            return self.entanglement_infidelity

        @property
        def protocol(self) -> Any:
            """pyGSTi protocol."""
            return self._protocol

        @property
        def pspec(self) -> QubitProcessorSpec | None:
            """pyGSTi processor spec.

            Returns:
                QubitProcessorSpec | None: pyGSTi processor spec.
            """
            return self._pspec

        @cached_property
        def ptm(self) -> Dict[str, Dict[str, NDArray]]:
            """Pauli Transfer Matrices for each gate in the gate set.

            Returns:
                Dict[str, Dict[str, NDArray]]: PTM for each gate in the gate
                    set for each fitted model. For modes with error bars,
                    each PTM is an array of ufloats (use
                    ``unumpy.nominal_values`` and ``unumpy.std_devs`` to
                    split it).
            """
            return self._metric_by_mode('ptm')

        @property
        def qubits(self) -> List[int]:
            """All qubits used in the GST experiment."""
            return self._qubits

        @property
        def qubit_labels(self) -> List[int | Tuple[int, int]]:
            """Qubit labels used in the GST experiment."""
            return self._qubit_labels

        @property
        def results(self) -> ModelEstimateResults | None:
            """pyGSTi results object.

            Returns:
                ModelEstimateResults | None: pyGSTi results object.
            """
            return self._results

        @cached_property
        def state_prep(self) -> Dict[str, NDArray]:
            """Estimated Hilbert-Schmidt vector for the initial state rho_0.

            Returns:
                Dict[str, NDArray]: rho_0.
            """
            return {
                mode: model.prep.to_dense()
                for mode, model in self.models.items()
            }

        @cached_property
        def state_prep_fidelity(self) -> Dict[str, float | UFloat]:
            """State fidelity for the initial state rho_0.

            Returns:
                Dict[str, float | UFloat]: state fidelity for each model.
                    Values are ufloats for modes with error bars.
            """
            return self._metric_by_mode('state_prep_fidelity')

        @property
        def summary(self) -> pd.DataFrame:
            """Summary table of every gate metric, for each mode and gate.

            Rows are indexed by ('Mode', 'Gate') and columns are the gate
            metrics (e.g. 'diamond_norm') and 'unitarity', so that e.g.
            ``summary.loc[('full TP', 'X90(0)'), 'diamond_norm']`` is
            ``diamond_norm['full TP']['X90(0)']``. Values are ufloats for
            modes with error bars. Quantum instruments only have the
            instrument metrics ('diamond_norm' and
            'entanglement_infidelity'); their other entries are NaN.

            Returns:
                pd.DataFrame: gate metrics for each mode and gate.
            """
            values = {
                name: getattr(self, name) for name in _SUMMARY_METRICS
            }
            index, rows = [], []
            for mode in self.models:
                labels = dict.fromkeys(
                    label
                    for name in _SUMMARY_METRICS
                    for label in values[name][mode]
                )
                for label in labels:
                    index.append((mode, label))
                    rows.append([
                        values[name][mode].get(label, np.nan)
                        for name in _SUMMARY_METRICS
                    ])
            return pd.DataFrame(
                rows,
                index=pd.MultiIndex.from_tuples(index, names=['Mode', 'Gate']),
                columns=list(_SUMMARY_METRICS),
            )

        @property
        def target_model(self) -> ExplicitOpModel | None:
            """GST target model.

            Returns:
                ExplicitOpModel | None: GST target model.
            """
            return self._target_model

        @cached_property
        def total_error(self) -> GateMetrics:
            """Total error for the gates in the gate set.

            ``eps + theta`` (Madzik et al., arXiv:2106.03082;
            Blume-Kohout et al., arXiv:2103.01928), with the
            J-probability ``eps = sum_P s_P`` and the J-amplitude
            ``theta`` of the error generator, from all of its 'H', 'C',
            and 'A' rates. It approximates the maximal rate at which the
            errors can add up in any circuit (worst case; the diamond
            norm is ``O(eps + theta)``), whereas ``generator_infidelity``
            is their average impact in a random circuit. It can
            underestimate the diamond norm, e.g. for commuting coherent
            errors or amplitude damping; see ``diamond_norm`` for its
            exact value. See ``error_budget`` for its breakdown.

            Returns:
                Dict[str, Dict[str, float | UFloat]]: total error for each
                    gate in the gate set for each model. Values are ufloats
                    for modes with error bars.
            """
            return self._metric_by_mode('total_error')

        @cached_property
        def unitarity(self) -> GateMetrics:
            """Unitarity for each gate in the gate set.

            Returns:
                Dict[str, Dict[str, float | UFloat]]: unitarity for each gate
                    in the gate set for each model. Values are ufloats for
                    modes with error bars.
            """
            return self._metric_by_mode('unitarity')

        def _metric_by_mode(self, name: str) -> Dict[str, Any]:
            """Evaluate a metric on the estimated model of each mode.

            Args:
                name (str): metric name, e.g. 'diamond_norm'.

            Returns:
                Dict[str, Any]: metric values for each mode, as ufloats
                    (or arrays of ufloats) for modes with error bars.
            """
            errors = self._error_bars.get(name, {})
            return {
                mode: _with_errors(
                    _metric_values(name, model, self._target_model),
                    errors.get(mode)
                )
                for mode, model in self.models.items()
            }

        def _compute_error_bars(self) -> None:
            """Compute error bars with ``self._error_bar_method``.

            A failure for one mode is logged and that mode is skipped, so
            that a failed error bar computation never discards the GST
            estimates.
            """
            fit_modes = [mode for mode in self._modes if mode != 'Target']
            logger.info(f" Computing {self._error_bar_method} error bars...")
            if self._error_bar_method == 'hessian':
                self._error_bars = self._hessian_error_bars(fit_modes)
            else:
                self._error_bars = self._bootstrap_error_bars(fit_modes)

        def _hessian_error_bars(
            self, fit_modes: Sequence[str]
        ) -> Dict[str, Dict[str, Any]]:
            """Error bars from the Hessian of the log-likelihood.

            Adds a confidence region factory to each estimate of
            ``self._results``, so that the HTML report includes confidence
            intervals as well. The returned error bars are 1 sigma.

            Args:
                fit_modes (Sequence[str]): modes to compute error bars for.

            Returns:
                Dict[str, Dict[str, Any]]: error bars for each quantity in
                    ``_ERROR_BAR_METRICS``, for each mode.
            """
            error_bars = {name: {} for name in _ERROR_BAR_METRICS}
            for mode in fit_modes:
                try:
                    estimate = self._results.estimates[mode]
                    crf = estimate.add_confidence_region_factory(
                        'stdgaugeopt', 'final'
                    )
                    crf.compute_hessian()
                    crf.project_hessian('intrinsic error', verbosity=0)
                    # 1-sigma view; the report makes its own view at
                    # _REPORT_CONFIDENCE_LEVEL.
                    view = crf.view(_ONE_SIGMA_CONFIDENCE_LEVEL)
                    for name in _ERROR_BAR_METRICS:
                        fns = _metric_model_functions(
                            name, self.models[mode], self._target_model
                        )
                        errors = {
                            label: metrics.evaluate(fn, view).errorbar
                            for label, fn in fns.items()
                        }
                        error_bars[name][mode] = (
                            next(iter(errors.values()))
                            if name == 'state_prep_fidelity' else errors
                        )
                except Exception:
                    logger.exception(
                        f" Hessian error bars failed for mode '{mode}'!"
                    )
            return error_bars

        def _bootstrap_error_bars(
            self, fit_modes: Sequence[str]
        ) -> Dict[str, Dict[str, Any]]:
            """Error bars from refitting GST to bootstrapped datasets.

            For 'bootstrap', each sample resamples the measured counts and
            refits all modes at once. For 'parametric bootstrap', each
            sample simulates counts from each mode's estimate and refits
            only that mode. Refits that did not converge are discarded
            (see ``_refit_converged``). Following pyGSTi's
            ``drivers.gauge_optimize_models``, the refits of each mode are
            then gauge-optimized to that mode's estimate, with the SPAM
            weight that minimizes their spread (see
            ``_gauge_optimize_to_estimate``).

            Args:
                fit_modes (Sequence[str]): modes to compute error bars for.

            Returns:
                Dict[str, Dict[str, Any]]: error bars for each quantity in
                    ``_ERROR_BAR_METRICS``, for each mode.
            """
            parametric = self._error_bar_method == 'parametric bootstrap'
            groups = (
                [(mode,) for mode in fit_modes] if parametric
                else [tuple(fit_modes)]
            )
            rng = np.random.default_rng()
            self._bootstrap_models = {mode: [] for mode in fit_modes}
            for i in range(self._n_bootstrap):
                logger.info(
                    f" Bootstrap sample {i + 1}/{self._n_bootstrap}..."
                )
                for modes in groups:
                    try:
                        dataset = _resample_dataset(
                            self._dataset,
                            rng,
                            self.models[modes[0]] if parametric else None
                        )
                        results = StandardGST(
                            modes=modes,
                            target_model=self._target_model,
                            verbosity=0
                        ).run(
                            ProtocolData(self._edesign, dataset),
                            disable_checkpointing=True
                        )
                        for mode in modes:
                            refit = results.estimates[mode].models[
                                'stdgaugeopt'
                            ]
                            if _refit_converged(
                                refit, self.models[mode], dataset
                            ):
                                self._bootstrap_models[mode].append(refit)
                            else:
                                logger.warning(
                                    f" Bootstrap refit {i + 1} of mode "
                                    f"'{mode}' did not converge (it fits "
                                    "its data worse than the original "
                                    "estimate does); discarding it."
                                )
                    except Exception:
                        logger.exception(
                            f" Bootstrap refit {i + 1} failed for modes "
                            f"{modes}!"
                        )

            error_bars = {name: {} for name in _ERROR_BAR_METRICS}
            for mode, models in self._bootstrap_models.items():
                if len(models) < 2:
                    logger.warning(
                        f" Fewer than 2 bootstrap refits succeeded for mode "
                        f"'{mode}'; skipping its error bars."
                    )
                    continue
                try:
                    models, spam_weight = _gauge_optimize_to_estimate(
                        models, self.models[mode], mode
                    )
                except Exception:
                    logger.exception(
                        f" Gauge-optimizing the bootstrap models to the "
                        f"estimate failed for mode '{mode}'!"
                    )
                    continue
                logger.info(
                    f" Mode '{mode}': bootstrap models gauge-optimized to "
                    f"the estimate with SPAM weight {spam_weight:.3g}."
                )
                self._bootstrap_models[mode] = models
                for name in _ERROR_BAR_METRICS:
                    samples = [
                        _metric_values(name, model, self._target_model)
                        for model in models
                    ]
                    if name == 'state_prep_fidelity':
                        error_bars[name][mode] = np.std(samples, ddof=1)
                    else:
                        error_bars[name][mode] = {
                            label: np.std(
                                [s[label] for s in samples], axis=0, ddof=1
                            )
                            for label in samples[0]
                        }
            return error_bars

        def _try_load_edesign(self) -> StandardGSTDesign | None:
            """Hook for subclasses to load a pre-generated edesign.

            Returns:
                StandardGSTDesign | None: loaded edesign, or None to trigger
                    full circuit generation.
            """
            return None

        def _generate_fiducials_and_germs(self) -> None:
            """Hook for subclasses to compute fiducials and germs on demand.

            Called by generate_circuits when edesign loading fails and
            self._prep_fiducials is None. Override in subclasses that defer
            fiducial/germ computation (e.g. SingleQubitGST 2-qubit path).
            """
            pass

        def generate_circuits(self):
            """Generate all GST circuits."""
            self._protocol = StandardGST(
                modes=self._modes,
                target_model=self._target_model
            )

            edesign = self._try_load_edesign()

            if edesign is None:
                if any(
                    x is None for x in (
                        self._prep_fiducials,
                        self._meas_fiducials,
                        self._germs,
                    )
                ):
                    self._generate_fiducials_and_germs()

                print("Prep fiducials:\n", self._prep_fiducials)
                print("Meas fiducials:\n", self._meas_fiducials)
                print("Germs:\n", self._germs)

                if self._fpr:
                    fiducial_pairs = (
                        find_sufficient_fiducial_pairs_per_germ_greedy(
                            target_model=self._target_model,
                            prep_fiducials=self._prep_fiducials,
                            meas_fiducials=self._meas_fiducials,
                            germs=self._germs,
                            prep_povm_tuples="first",
                            constrain_to_tp=True,
                            inv_trace_tol= 10,
                            initial_seed_mode='greedy',
                            evd_tol=1e-5,
                            sensitivity_threshold=1e-5,
                            # seed=1222022,
                            verbosity=1,
                            check_complete_fid_set=False
                        )
                    )
                else:
                    fiducial_pairs = None

                edesign = StandardGSTDesign(
                    processorspec_filename_or_obj=self._pspec,
                    # target_model=self._target_model,
                    prep_fiducial_list_or_filename=self._prep_fiducials,
                    meas_fiducial_list_or_filename=self._meas_fiducials,
                    germ_list_or_filename=self._germs,
                    max_lengths=list(self._circuit_depths),
                    fiducial_pairs=fiducial_pairs
                )

            self._edesign = edesign
            print(
                'Number of circuits: ',
                len(self._edesign.all_circuits_needing_data)
            )

            self._circuits = CircuitSet(
                list(self._edesign.all_circuits_needing_data)
            )
            self._circuits['pygsti_circuit'] = [
                circ.str for circ in self._edesign.all_circuits_needing_data
            ]

            self._data_manager._exp_id += (
                f'_GST_{"".join("Q" + str(q) for q in self._qubits)}'
            )
            if Settings.save_data:
                self._data_manager.create_data_path()
                write_empty_protocol_data(
                    self._data_manager._save_path,
                    self._edesign,
                    sparse=True,
                    clobber_ok=True
                )
                # Keep this exp_id (and the folder written above) for
                # the qpu.run() call about to happen -- otherwise its
                # _initialize() would overwrite _exp_id with a fresh
                # one before analyze()/save() write into this folder.
                self._data_manager.reserve_exp_id()

        def save(self):
            """Save all circuits and data."""
            clear_output(wait=True)
            if Settings.save_data:
                qpu.save(self, create_data_path=False)

        def analyze(self):
            """Analyze the GST results."""
            logger.info(' Analyzing the results...')
            self._dataset = (
                generate_pygsti_dataset(
                    self._circuits,
                    save_path=self._data_manager._save_path + 'data/'
                    if Settings.save_data else None
                ) if self._dataset is None else self._dataset
            )
            self._data = ProtocolData(self._edesign, self._dataset)

            self._results = self._protocol.run(
                self._data,
                disable_checkpointing=True if not Settings.save_data else False,
                checkpoint_path=self._data_manager._save_path
                + 'gst_checkpoints/checkpoint' if Settings.save_data else None
            )
            if self._error_bar_method is not None:
                self._compute_error_bars()

            if Settings.save_data:
                save_to_pickle(
                    self._results, self._data_manager._save_path + 'results'
                )
                save_to_pickle(
                    self.ptm, self._data_manager._save_path + 'PTMs'
                )
                # The csv splits the ufloats into value and uncertainty
                # columns.
                self._data_manager.save_to_csv(
                    split_ufloat_columns(self.summary), 'summary'
                )
                self._data_manager.save_to_csv(
                    split_ufloat_columns(self.error_budget), 'error_budget'
                )
                self._data_manager.save_to_csv(
                    split_ufloat_columns(self.error_generator_rates),
                    'error_generator_rates'
                )

                # Written last and allowed to fail, so that a pyGSTi
                # report error (e.g. pyGSTi 0.9.14.3 with NumPy 2.4
                # raises in tools/rbtheory.py) cannot lose the results.
                try:
                    self._report = pygsti.report.construct_standard_report(
                        self._results,
                        title="GST Report",
                        confidence_level=(
                            _REPORT_CONFIDENCE_LEVEL
                            if self._error_bar_method == 'hessian' else None
                        ),
                        verbosity=2
                    )
                    self._report.write_html(
                        self._data_manager._save_path, verbosity=2
                    )
                except Exception:
                    logger.exception(
                        " Writing the pyGSTi HTML report failed; the "
                        "results, PTMs, and summary were saved."
                    )

            clear_output(wait=True)

        def plot(self) -> None:
            """Display the summary table, then plot the error budget and
            the PTMs.
            """
            # Show every metric column, also when printed to a terminal.
            with pd.option_context('display.max_columns', None):
                display(
                    self.summary.map(_format_metric).rename(
                        columns=_METRIC_LABELS
                    )
                )
            print("\n")
            self.plot_error_budget()

            # The interactive plotly figures are always shown; the
            # matplotlib figures are only made to be saved.
            save_path = self._data_manager._save_path
            for model, gateset in self.ptm.items():
                gates = list(gateset.keys())
                ptms = list(gateset.values())
                _ptm_plotly_figure(model, gates, ptms).show(config={
                    'toImageButtonOptions': {
                        'format': 'png',
                        'filename': model.replace(' ', ''),
                        'scale': 10,
                    }
                })

                if Settings.save_data:
                    fig = _ptm_matplotlib_figure(model, gates, ptms)
                    name = save_path + model.replace(' ', '')
                    fig.savefig(name + '.png', dpi=600)
                    fig.savefig(name + '.pdf')
                    fig.savefig(name + '.svg')
                    plt.close(fig)

        def plot_error_budget(self) -> None:
            """Plot the error budget of each gate, for each fitted mode.

            As in Fig. 3a of Madzik et al. (arXiv:2106.03082): one bar per
            gate, whose height is its ``total_error``, stacked from the
            stochastic ('S', orange), Hamiltonian ('H', blue), and then
            correlation and active ('C+A', green) contributions of each
            support in ``error_budget``. A thick solid black line marks
            each gate's ``total_error`` (the top of its bar) and a thick
            dashed black line its ``generator_infidelity``. With error
            bars, both lines show their 1 sigma error bars. Negative
            stochastic rates (possible for non-CP modes such as 'full
            TP') stack below zero. The 'Target' mode, which has no
            errors, is not plotted.
            """
            modes = [mode for mode in self.models if mode != 'Target']
            if not modes:
                return
            budget = self.error_budget
            panels = []
            for mode in modes:
                gates, segments = _error_budget_segments(budget, mode)
                lines = [
                    (label, dash, [
                        getattr(self, metric)[mode][g] for g in gates
                    ])
                    for metric, dash, label in (
                        ('total_error', 'solid', 'Total Error'),
                        ('generator_infidelity', 'dash',
                         'Generator Infidelity'),
                    )
                ]
                panels.append(_BudgetPanel(
                    mode, gates, segments, lines,
                    len(_support_names(self.models[mode])),
                ))

            # The interactive plotly figure is always shown; the
            # matplotlib figure is only made to be saved.
            _error_budget_plotly_figure(panels).show(config={
                'toImageButtonOptions': {
                    'format': 'png', 'filename': 'error_budget', 'scale': 10
                }
            })
            if Settings.save_data:
                save_path = self._data_manager._save_path
                fig = _error_budget_matplotlib_figure(panels)
                fig.savefig(save_path + 'error_budget.png', dpi=600)
                fig.savefig(save_path + 'error_budget.pdf')
                fig.savefig(save_path + 'error_budget.svg')
                plt.close(fig)

        def final(self) -> None:
            """Final method."""
            print(f"\nRuntime: {repr(self._runtime)[8:]}\n")

        def run(self):
            """Run all experimental methods and analyze results."""
            self.generate_circuits()
            qpu.run(self, self._circuits, auto_save=False)
            self.save()
            self.analyze()
            self.plot()
            self.final()

    return GST(
        config=config,
        qubit_labels=qubit_labels,
        pspec=pspec,
        target_model=target_model,
        prep_fiducials=prep_fiducials,
        meas_fiducials=meas_fiducials,
        germs=germs,
        circuit_depths=circuit_depths,
        modes=modes,
        fpr=fpr,
        error_bar_method=error_bar_method,
        n_bootstrap=n_bootstrap,
        **kwargs
    )


def SimultaneousGST(
    qpu:              QPU,
    config:           Config,
    qubit_labels:     Sequence[int | Tuple[int]],
    pspec:            Dict[int | Tuple[int], QubitProcessorSpec] | None = None,
    target_model:     Dict[int | Tuple[int], ExplicitOpModel] | None = None,
    prep_fiducials:   Dict[int | Tuple[int], Sequence[Circuit]] | None = None,
    meas_fiducials:   Dict[int | Tuple[int], Sequence[Circuit]] | None = None,
    germs:            Dict[int | Tuple[int], Sequence[Circuit]] | None = None,
    circuit_depths:   Sequence[int] = (1, 2, 4, 8, 16, 32, 64, 128, 256),
    modes:            Sequence[GSTMode | str] = (
        'full TP', 'CPTPLND', 'Target', 'H+S', 'S'
    ),
    fpr:              bool = False,
    gst_factory:      Callable | None = None,
    error_bar_method: ErrorBarMethod | str | None = None,
    n_bootstrap:      int = 30,
    **kwargs
) -> Callable:
    """Simultaneous Gate Set Tomography.

    This protocol requires a valid pyGSTi installation.

    Args:
        qpu (QPU): custom QPU object.
        config (Config): qcal Config object.
        qubit_labels (Sequence[int | Tuple[int]]): a list specifying
            sets of system labels on which to perform GST.
        pspec (Dict[int | Tuple[int], QubitProcessorSpec] | None,
            optional): a dictionary of pyGSTi ProcessorSpec objects.
            Defaults to None.
        target_model (Dict[int | Tuple[int], ExplicitOpModel] | None,
            optional): a dictionary of pyGSTi Model objects. Defaults
            to None.
        prep_fiducials (Dict[int | Tuple[int], Sequence[Circuit]] |
            None, optional): a dictionary of lists of pyGSTi fiducial
            circuits. Defaults to None.
        meas_fiducials (Dict[int | Tuple[int], Sequence[Circuit]] |
            None, optional): a dictionary of lists of pyGSTi fiducial
            circuits. Defaults to None.
        germs (Dict[int | Tuple[int], Sequence[Circuit]] | None,
            optional): a dictionary of lists of pyGSTi germ circuits.
            Defaults to None.
        circuit_depths (Sequence[int], optional): a list of positive
            integers specifying the circuit depths. Defaults to
            ``[1, 2, 4, 8, 16, 32, 64, 128, 256]``.
        modes (Sequence[GSTMode | str], optional): the modes to fit,
            i.e. the parameterizations/constraints of the estimated
            model. Each is a ``GSTMode`` (e.g. ``GSTMode.CPTPLND``), its
            string value (e.g. 'CPTPLND'), or the name of any other
            pyGSTi model parameterization. 'Target' uses the target
            (ideal) gates as the estimate. Bad or repeated modes raise a
            ValueError on construction. Defaults to
            ``('full TP', 'CPTPLND', 'Target', 'H+S', 'S')``.
        fpr (bool, optional): whether to use Fiducial Pair Reduction
            (FPR). Defaults to False.
        gst_factory (Callable | None, optional): factory used to create
            the GST object for each qubit label. Defaults to None
            (``GST``).
        error_bar_method (ErrorBarMethod | str | None, optional): how to
            compute error bars for each qubit label. See ``GST``.
            Defaults to None.
        n_bootstrap (int, optional): number of bootstrap samples. Only
            used by the bootstrap methods. Defaults to 30.

    Returns:
        Callable: SimultaneousGST class instance.
    """

    class SimultaneousGST(qpu):
        """Simultanous GST protocol."""

        @save_init
        def __init__(
            self,
            config:           Config,
            qubit_labels:     Sequence[int | Tuple[int]],
            pspec:            (
                Dict[int | Tuple[int], QubitProcessorSpec] | None
            ) = None,
            target_model:     (
                Dict[int | Tuple[int], ExplicitOpModel] | None
            ) = None,
            prep_fiducials:   (
                Dict[int | Tuple[int], Sequence[Circuit]] | None
            ) = None,
            meas_fiducials:   (
                Dict[int | Tuple[int], Sequence[Circuit]] | None
            ) = None,
            germs:            (
                Dict[int | Tuple[int], Sequence[Circuit]] | None
            ) = None,
            circuit_depths:   Sequence[int] = (
                1, 2, 4, 8, 16, 32, 64, 128, 256
            ),
            modes:            Sequence[GSTMode | str] = (
                'full TP', 'CPTPLND', 'Target', 'H+S', 'S'
            ),
            fpr:              bool = False,
            gst_factory:      Callable | None = None,
            error_bar_method: ErrorBarMethod | str | None = None,
            n_bootstrap:      int = 30,
            **kwargs
        ) -> None:
            self._qubit_labels = qubit_labels
            self._qubits = sorted(flatten(qubit_labels))
            self._pspec = (
                pspec if pspec is not None else dict.fromkeys(qubit_labels)
            )
            self._target_model = (
                target_model if target_model is not None
                else dict.fromkeys(qubit_labels)
            )
            self._prep_fiducials = (
                prep_fiducials if prep_fiducials is not None
                else dict.fromkeys(qubit_labels)
            )
            self._meas_fiducials = (
                meas_fiducials if meas_fiducials is not None
                else dict.fromkeys(qubit_labels)
            )
            self._germs = (
                germs if germs is not None
                else dict.fromkeys(qubit_labels)
            )
            self._circuit_depths = circuit_depths
            # Each GST checks the modes against its own target model.
            self._modes = _gst_modes(modes)
            self._fpr = fpr

            _factory = gst_factory or GST
            self._gst = {}
            for ql in self._qubit_labels:
                self._gst[ql] = _factory(
                    qpu=qpu,
                    config=config,
                    qubit_labels=[ql],
                    pspec=self._pspec[ql],
                    target_model=self._target_model[ql],
                    prep_fiducials=self._prep_fiducials[ql],
                    meas_fiducials=self._meas_fiducials[ql],
                    germs=self._germs[ql],
                    circuit_depths=self._circuit_depths,
                    modes=self._modes,
                    fpr=self._fpr,
                    error_bar_method=error_bar_method,
                    n_bootstrap=n_bootstrap,
                    **kwargs
                )

            # Don't need to pass a transpiler because the circuits are already
            # in qcal format.
            kwargs.pop('transpiler', None)
            qpu.__init__(self, config=config, transpiler=None, **kwargs)

        def __getitem__(self, ql: int | Tuple[int]) -> GST:
            """Get the GST object for a given qubit label."""
            return self._gst[ql]

        def _gst_property_by_qubit_label(
            self, property_name: str
        ) -> Dict[Any, Any]:
            """Get a property of the GST object for a given qubit label."""
            return {
                ql: getattr(self[ql], property_name)
                for ql in self._qubit_labels
            }

        @property
        def avg_gate_infidelity(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('avg_gate_infidelity')

        @property
        def bootstrap_models(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('bootstrap_models')

        @property
        def circuit_depths(self) -> Sequence[int]:
            return self._circuit_depths

        @property
        def data(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('data')

        @property
        def diamond_norm(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('diamond_norm')

        @property
        def edesign(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('edesign')

        @property
        def eigenvalue_avg_gate_infidelity(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label(
                'eigenvalue_avg_gate_infidelity'
            )

        @property
        def eigenvalue_diamond_norm(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('eigenvalue_diamond_norm')

        @property
        def eigenvalue_entanglement_infidelity(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label(
                'eigenvalue_entanglement_infidelity'
            )

        @property
        def entanglement_infidelity(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('entanglement_infidelity')

        @property
        def error_budget(self) -> pd.DataFrame:
            """Error budget of each gate, for each qubit label.

            The ``error_budget`` of each qubit label's GST, stacked with an
            extra outer 'Qubits' row level.

            Returns:
                pd.DataFrame: 'generator_infidelity' and 'total_error'
                    contributions for each qubit label, mode, gate, type,
                    and support.
            """
            return pd.concat(
                self._gst_property_by_qubit_label('error_budget'),
                names=['Qubits'],
            )

        @property
        def error_generator(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('error_generator')

        @property
        def error_generator_rates(self) -> pd.DataFrame:
            """Elementary error generator rates, for each qubit label.

            The ``error_generator_rates`` of each qubit label's GST,
            stacked with an extra outer 'Qubits' row level.

            Returns:
                pd.DataFrame: error generator rates for each qubit label,
                    mode, gate, type, and Pauli.
            """
            return pd.concat(
                self._gst_property_by_qubit_label('error_generator_rates'),
                names=['Qubits'],
            )

        @property
        def generator_infidelity(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('generator_infidelity')

        @property
        def germs(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('germs')

        @property
        def jtrace_diff(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('jtrace_diff')

        @property
        def meas_fiducials(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('meas_fiducials')

        @property
        def models(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('models')

        @property
        def modes(self) -> Tuple[str, ...]:
            return self._modes

        @property
        def POVM(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('POVM')

        @property
        def prep_fiducials(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('prep_fiducials')

        @property
        def process_infidelity(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('process_infidelity')

        @property
        def protocol(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('protocol')

        @property
        def pspec(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('pspec')

        @property
        def ptm(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('ptm')

        @property
        def results(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('results')

        @property
        def state_prep(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('state_prep')

        @property
        def state_prep_fidelity(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('state_prep_fidelity')

        @property
        def summary(self) -> pd.DataFrame:
            """Summary table of every gate metric, for each qubit label.

            The ``summary`` of each qubit label's GST, stacked with an
            extra outer 'Qubits' row level, e.g.
            ``summary.loc[(0, 'full TP', 'X90(0)'), 'diamond_norm']``.

            Returns:
                pd.DataFrame: gate metrics for each qubit label, mode, and
                    gate.
            """
            return pd.concat(
                self._gst_property_by_qubit_label('summary'),
                names=['Qubits'],
            )

        @property
        def target_model(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('target_model')

        @property
        def total_error(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('total_error')

        @property
        def unitarity(self) -> Dict[Any, Any]:
            return self._gst_property_by_qubit_label('unitarity')

        def generate_circuits(self):
            """Generate all GST circuits."""
            transpiler = PyGSTiTranspiler()
            max_workers = len(self._qubit_labels)

            def _generate_one(ql):
                self._gst[ql].generate_circuits()
                return ql

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(_generate_one, ql)
                    for ql in self._qubit_labels
                ]
                for f in as_completed(futures):
                    f.result()

                csets = [self._gst[ql].circuits for ql in self._qubit_labels]

                tcsets = list(executor.map(transpiler.transpile, csets))

            lengths = [len(cs) for cs in tcsets]
            if len(set(lengths)) != 1:
                msg = (
                    'Inconsistent number of circuits across qubit labels: '
                    f'{dict(zip(self._qubit_labels, lengths, strict=False))}. '
                    'This breaks simultaneous circuit joining.'
                )
                if self._fpr:
                    msg += ' Try setting fpr=False.'
                raise ValueError(msg)

            # Merge per-index circuits into one CircuitSet
            logger.info(' Joining circuits across qubit labels...')
            self._circuits = CircuitSet()
            for circuits_i in zip(*tcsets, strict=False):
                base = circuits_i[0].copy()
                for c in circuits_i[1:]:
                    base.join(c, how="outer")
                self._circuits.append(base)

            self._data_manager._save_path = (
                self[self._qubit_labels[0]].data_manager.save_path
            )

        def save(self):
            """Save all circuits and data."""
            clear_output(wait=True)

            def _save_one(ql):
                if isinstance(ql, Iterable):
                    qidx = tuple([self._qubits.index(q) for q in ql])
                else:
                    qidx = (self._qubits.index(ql),)

                marginalized_results = []
                for result in self.circuits.results:
                    marginalized_results.append(
                        Results(result).marginalize(qidx).dict
                    )

                self._gst[ql]._circuits.results = marginalized_results
                self._gst[ql]._runtime = self._runtime
                self._gst[ql].save()
                return ql

            max_workers = len(self._qubit_labels)
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(_save_one, ql) for ql in self._qubit_labels
                ]
                for f in as_completed(futures):
                    f.result()

        def analyze(self):
            """Analyze the GST results."""

            def _analyze_one(ql):
                self._gst[ql].analyze()
                return ql

            max_workers = len(self._qubit_labels)
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(_analyze_one, ql)
                    for ql in self._qubit_labels
                ]
                for f in as_completed(futures):
                    f.result()

        def plot(self):
            """Plot the GST results."""
            for ql in self._qubit_labels:
                print('-------------------------------------------------------')
                print(f'Qubit Label: {ql}')
                print('-------------------------------------------------------')
                self._gst[ql].plot()

        def final(self) -> None:
            """Final method."""
            print(f"\nRuntime: {repr(self._runtime)[8:]}\n")

        def run(self):
            """Run all experimental methods and analyze results."""
            self.generate_circuits()
            qpu.run(self, self._circuits, auto_save=False)
            self.save()
            self.analyze()
            self.plot()
            self.final()

    return SimultaneousGST(
        config=config,
        qubit_labels=qubit_labels,
        pspec=pspec,
        target_model=target_model,
        prep_fiducials=prep_fiducials,
        meas_fiducials=meas_fiducials,
        germs=germs,
        circuit_depths=circuit_depths,
        modes=modes,
        fpr=fpr,
        gst_factory=gst_factory,
        error_bar_method=error_bar_method,
        n_bootstrap=n_bootstrap,
        **kwargs
    )


def SingleQubitGST(
    qpu:            QPU,
    config:         Config,
    qubits:         Sequence[int],
    pspec:          (
        QubitProcessorSpec | Dict[int, QubitProcessorSpec] | None
    ) = None,
    target_model:   (
        ExplicitOpModel | Dict[int, ExplicitOpModel] | None
    ) = None,
    prep_fiducials: (
        Sequence[Circuit] | Dict[int, Sequence[Circuit]] | None
    ) = None,
    meas_fiducials: (
        Sequence[Circuit] | Dict[int, Sequence[Circuit]] | None
    ) = None,
    germs:          (
        Sequence[Circuit] | Dict[int, Sequence[Circuit]] | None
    ) = None,
    circuit_depths: Sequence[int] = (1, 2, 4, 8, 16, 32, 64, 128, 256),
    modes:          Sequence[GSTMode | str] = (
        'full TP', 'CPTPLND', 'Target', 'H+S', 'S'
    ),
    fpr:            bool = False,
    **kwargs
) -> Callable:
    """Single-Qubit Gate Set Tomography.

    This protocol requires a valid pyGSTi installation.

    Args:
        qpu (QPU): custom QPU object.
        config (Config): qcal Config object.
        qubits (Sequence[int]): a list specifying the qubits on which
            to perform GST.
        pspec (QubitProcessorSpec | Dict[int, QubitProcessorSpec] |
            None, optional): a pyGSTi ProcessorSpec object or a
            dictionary of such objects. Defaults to None.
        target_model (ExplicitOpModel | Dict[int, ExplicitOpModel] |
            None, optional): a pyGSTi Model object or a dictionary of
            such objects. Defaults to None.
        prep_fiducials (Sequence[Circuit] |
            Dict[int, Sequence[Circuit]] | None, optional): a list of
            pyGSTi fiducial circuits or a dictionary of such objects.
            Defaults to None.
        meas_fiducials (Sequence[Circuit] |
            Dict[int, Sequence[Circuit]] | None, optional): a list of
            pyGSTi fiducial circuits or a dictionary of such objects.
            Defaults to None.
        germs (Sequence[Circuit] | Dict[int, Sequence[Circuit]] |
            None, optional): a list of pyGSTi germ circuits or a
            dictionary of such objects. Defaults to None.
        circuit_depths (Sequence[int], optional): a list of positive
            integers specifying the circuit depths. Defaults to
            ``[1, 2, 4, 8, 16, 32, 64, 128, 256]``.
        modes (Sequence[GSTMode | str], optional): the modes to fit,
            i.e. the parameterizations/constraints of the estimated
            model. Each is a ``GSTMode`` (e.g. ``GSTMode.CPTPLND``), its
            string value (e.g. 'CPTPLND'), or the name of any other
            pyGSTi model parameterization. 'Target' uses the target
            (ideal) gates as the estimate. Bad or repeated modes raise a
            ValueError on construction. Defaults to
            ``('full TP', 'CPTPLND', 'Target', 'H+S', 'S')``.
        fpr (bool, optional): whether to use Fiducial Pair Reduction
            (FPR). Defaults to False.

    Returns:
        Callable: SingleQubitGST class instance.
    """
    if len(qubits) <= 2:
        gst = type(GST(
            qpu=qpu,
            config=config,
            qubit_labels=qubits,
            pspec=pspec,
            target_model=target_model,
            prep_fiducials=prep_fiducials,
            meas_fiducials=meas_fiducials,
            germs=germs,
            circuit_depths=circuit_depths,
            modes=modes,
            fpr=fpr,
            **kwargs
        ))
    else:
        gst = type(SimultaneousGST(
            qpu=qpu,
            config=config,
            qubit_labels=qubits,
            pspec=pspec,
            target_model=target_model,
            prep_fiducials=prep_fiducials,
            meas_fiducials=meas_fiducials,
            germs=germs,
            circuit_depths=circuit_depths,
            modes=modes,
            fpr=fpr,
            **kwargs
        ))
    class SingleQubitGST(gst):
        """GST protocol."""

        @save_init
        def __init__(
            self,
            config:         Config,
            qubits:         Sequence[int],
            pspec:          (
                QubitProcessorSpec | Dict[int, QubitProcessorSpec] | None
            ) = None,
            target_model:   (
                ExplicitOpModel | Dict[int, ExplicitOpModel] | None
            ) = None,
            prep_fiducials: (
                Sequence[Circuit] | Dict[int, Sequence[Circuit]] | None
            ) = None,
            meas_fiducials: (
                Sequence[Circuit] | Dict[int, Sequence[Circuit]] | None
            ) = None,
            germs: (
                Sequence[Circuit] | Dict[int, Sequence[Circuit]] | None
            ) = None,
            circuit_depths: Sequence[int] = (1, 2, 4, 8, 16, 32, 64, 128, 256),
            modes:          Sequence[GSTMode | str] = (
                'full TP', 'CPTPLND', 'Target', 'H+S', 'S'
            ),
            fpr:            bool = False,
            **kwargs
        ) -> None:
            if len(qubits) == 1:
                pspec = (
                    smq1Q_XYI.processor_spec(qubits) if pspec is None
                    else pspec
                )

                target_model = (
                    smq1Q_XYI.target_model(qubit_labels=qubits) if target_model
                    is None else target_model
                )

                prep_fiducials = (
                    smq1Q_XYI.prep_fiducials(qubits) if prep_fiducials is None
                    else prep_fiducials
                )

                meas_fiducials = (
                    smq1Q_XYI.meas_fiducials(qubits) if meas_fiducials is None
                    else meas_fiducials
                )

                germs = smq1Q_XYI.germs(qubits) if germs is None else germs

            elif len(qubits) == 2:
                self._use_default_circuits = (
                    pspec is None
                    and prep_fiducials is None
                    and meas_fiducials is None
                    and germs is None
                )

                if pspec is None:
                    gate_names = [
                        'Gxpi2', 'Gypi2', 'Gii', 'Gxx', 'Gxy', 'Gyx', 'Gyy'
                    ]

                    # Define a global 2-qubit idle
                    global_idle = np.eye(4)

                    # Define the unitaries for the parallel gates
                    standard_gate_unitaries = standard_gatename_unitaries()
                    gxpi2 = standard_gate_unitaries['Gxpi2']
                    gypi2 = standard_gate_unitaries['Gypi2']

                    gxx = np.kron(gxpi2, gxpi2)
                    gxy = np.kron(gxpi2, gypi2)
                    gyx = np.kron(gypi2, gxpi2)
                    gyy = np.kron(gypi2, gypi2)

                    nonstd_gate_unitaries = {
                        'Gii': global_idle,
                        'Gxx': gxx,
                        'Gxy': gxy,
                        'Gyx': gyx,
                        'Gyy': gyy
                    }

                    pspec = QubitProcessorSpec(
                        num_qubits=len(qubits),
                        gate_names=gate_names,
                        nonstd_gate_unitaries=nonstd_gate_unitaries,
                        prep_names=['rho0'],
                        povm_names=['Mdefault'],
                        availability={
                            'Gxpi2': [(q,) for q in qubits],
                            'Gypi2': [(q,) for q in qubits],
                            'Gii':   [tuple(qubits)],
                            'Gxx':   [tuple(qubits)],
                            'Gxy':   [tuple(qubits)],
                            'Gyx':   [tuple(qubits)],
                            'Gyy':   [tuple(qubits)]
                        },
                        qubit_labels=qubits
                    )

                if target_model is None:
                    target_model = create_explicit_model(
                        pspec,
                        ideal_gate_type='full TP',
                        ideal_spam_type='full TP',
                        basis='pp',
                    )

                if not self._use_default_circuits:
                    if prep_fiducials is None and meas_fiducials is None:
                        prep_fiducials, meas_fiducials = find_fiducials(
                            target_model,
                            candidate_fid_counts={3: 'all upto'},
                            assume_clifford=True,
                            verbosity=2
                        )

                    if germs is None:
                        germs = find_germs(
                            target_model,
                            randomize=False,
                            algorithm='greedy',
                            assume_real=True,
                            mode='compactEVD',
                            float_type=np.double,
                            candidate_germ_counts={4:'all upto'},
                            verbosity=2
                        )

            elif len(qubits) > 2:
                if pspec is None:
                    pspec = {
                        q: smq1Q_XYI.processor_spec((q,)) for q in qubits
                    }

                if target_model is None:
                    target_model = {
                        q: smq1Q_XYI.target_model(qubit_labels=(q,))
                        for q in qubits
                }

                if prep_fiducials is None:
                    prep_fiducials = {
                        q: smq1Q_XYI.prep_fiducials((q,)) for q in qubits
                    }

                if meas_fiducials is None:
                    meas_fiducials = {
                        q: smq1Q_XYI.meas_fiducials((q,)) for q in qubits
                    }

                if germs is None:
                    germs = {
                        q: smq1Q_XYI.germs((q,)) for q in qubits
                    }

            gst.__init__(self,
                config=config,
                qubit_labels=qubits,
                pspec=pspec,
                target_model=target_model,
                prep_fiducials=prep_fiducials,
                meas_fiducials=meas_fiducials,
                germs=germs,
                circuit_depths=circuit_depths,
                modes=modes,
                fpr=fpr,
                **kwargs
            )

        @staticmethod
        def _load_sim1q_edesign(
            qubits:         Sequence[int],
            circuit_depths: Sequence[int],
            fpr:            bool
        ) -> StandardGSTDesign | None:
            """Load a pre-generated simultaneous single-qubit GST edesign.

            Only applicable when exactly two qubits are passed to
            SingleQubitGST and no custom fiducials/germs were provided.

            Args:
                qubits (Sequence[int]): the two qubit labels.
                circuit_depths (Sequence[int]): GST max circuit depths.
                fpr (bool): whether FPR was requested.

            Returns:
                StandardGSTDesign | None: pre-generated edesign, or None if
                    not found (triggers full circuit generation).
            """
            d = '_'.join(str(depth) for depth in circuit_depths)
            path = (
                get_package_directory()
                / 'qcal'
                / 'default_experiments'
                / f'GST_sim1Q_depths_{d}'
            )
            if fpr:
                path = path.with_name(path.name + '_fpr')

            if not path.exists():
                return None

            try:
                logger.info(
                    f" Loading pre-generated edesign from {path}/..."
                )
                protocol_data = pygsti.io.read_data_from_dir(path)
                edesign = protocol_data.edesign
                if list(qubits) != [0, 1]:
                    edesign = edesign.map_qubit_labels(
                        {0: qubits[0], 1: qubits[1]}
                    )
                return edesign
            except Exception as e:
                logger.warning(
                    f" Failed to load pre-generated edesign from "
                    f"{path}: {e}. Regenerating..."
                )
                return None

        def _try_load_edesign(self) -> StandardGSTDesign | None:
            """Load a pre-generated edesign when using default circuits.

            Returns:
                StandardGSTDesign | None: pre-generated edesign, or None if
                    custom circuit kwargs were provided or no matching
                    pre-generated directory exists.
            """
            if getattr(self, '_use_default_circuits', False):
                return self._load_sim1q_edesign(
                    self._qubits, self._circuit_depths, self._fpr
                )
            return None

        def _generate_fiducials_and_germs(self) -> None:
            """Compute fiducials and germs for the 2-qubit simultaneous case.

            Called by generate_circuits when the pre-generated edesign could
            not be loaded and fiducials/germs were not pre-computed at init
            time because _use_default_circuits was True.
            """
            self._prep_fiducials, self._meas_fiducials = find_fiducials(
                self._target_model,
                candidate_fid_counts={3: 'all upto'},
                assume_clifford=True,
                verbosity=2
            )
            self._germs = find_germs(
                self._target_model,
                randomize=False,
                algorithm='greedy',
                assume_real=True,
                mode='compactEVD',
                float_type=np.double,
                candidate_germ_counts={4: 'all upto'},
                verbosity=2
            )

    return SingleQubitGST(
        config=config,
        qubits=qubits,
        pspec=pspec,
        target_model=target_model,
        prep_fiducials=prep_fiducials,
        meas_fiducials=meas_fiducials,
        germs=germs,
        circuit_depths=circuit_depths,
        modes=modes,
        fpr=fpr,
        **kwargs
    )


def TwoQubitGST(
    qpu:            QPU,
    config:         Config,
    qubit_labels:   Sequence[Tuple[int]],
    pspec: (
        QubitProcessorSpec | Dict[Tuple[int], QubitProcessorSpec] | None
    ) = None,
    target_model: (
        ExplicitOpModel | Dict[Tuple[int], ExplicitOpModel] | None
    ) = None,
    prep_fiducials: (
        Sequence[Circuit] | Dict[Tuple[int], Sequence[Circuit]] | None
    ) = None,
    meas_fiducials: (
        Sequence[Circuit] | Dict[Tuple[int], Sequence[Circuit]] | None
    ) = None,
    germs: (
        Sequence[Circuit] | Dict[Tuple[int], Sequence[Circuit]] | None
    ) = None,
    circuit_depths: Sequence[int] = (1, 2, 4, 8, 16, 32, 64, 128),
    modes:          Sequence[GSTMode | str] = (
        'full TP', 'CPTPLND', 'Target', 'H+S', 'S'
    ),
    fpr:            bool = False,
    **kwargs
) -> Callable:
    """Two-Qubit Gate Set Tomography.

    This protocol requires a valid pyGSTi installation.

    Args:
        qpu (QPU): custom QPU object.
        config (Config): qcal Config object.
        qubit_labels (Sequence[Tuple[int]]): a list of tuples of ints
            specifying sets of qubit labels on which to perform
            two-qubit GST.
        pspec (QubitProcessorSpec |
            Dict[Tuple[int], QubitProcessorSpec] | None, optional): a
            pyGSTi ProcessorSpec object or a dictionary of such
            objects. Defaults to None.
        target_model (ExplicitOpModel |
            Dict[Tuple[int], ExplicitOpModel] | None, optional): a
            pyGSTi Model object or a dictionary of such objects.
            Defaults to None.
        prep_fiducials (Sequence[Circuit] |
            Dict[Tuple[int], Sequence[Circuit]] | None, optional): a
            list of pyGSTi fiducial circuits or a dictionary of such
            objects. Defaults to None.
        meas_fiducials (Sequence[Circuit] |
            Dict[Tuple[int], Sequence[Circuit]] | None, optional): a
            list of pyGSTi fiducial circuits or a dictionary of such
            objects. Defaults to None.
        germs (Sequence[Circuit] |
            Dict[Tuple[int], Sequence[Circuit]] | None, optional): a
            list of pyGSTi germ circuits or a dictionary of such
            objects. Defaults to None.
        circuit_depths (Sequence[int], optional): a list of positive
            integers specifying the circuit depths. Defaults to
            ``[1, 2, 4, 8, 16, 32, 64, 128]``.
        modes (Sequence[GSTMode | str], optional): the modes to fit,
            i.e. the parameterizations/constraints of the estimated
            model. Each is a ``GSTMode`` (e.g. ``GSTMode.CPTPLND``), its
            string value (e.g. 'CPTPLND'), or the name of any other
            pyGSTi model parameterization. 'Target' uses the target
            (ideal) gates as the estimate. Bad or repeated modes raise a
            ValueError on construction. Defaults to
            ``('full TP', 'CPTPLND', 'Target', 'H+S', 'S')``.
        fpr (bool, optional): whether to use Fiducial Pair Reduction
            (FPR). Defaults to False.

    Returns:
        Callable: TwoQubitGST class instance.
    """
    if len(qubit_labels) == 1:
        gst = type(GST(
            qpu=qpu,
            config=config,
            qubit_labels=qubit_labels,
            pspec=pspec,
            target_model=target_model,
            prep_fiducials=prep_fiducials,
            meas_fiducials=meas_fiducials,
            germs=germs,
            circuit_depths=circuit_depths,
            modes=modes,
            fpr=fpr,
            **kwargs
        ))
    elif len(qubit_labels) > 1:
        gst = type(SimultaneousGST(
            qpu=qpu,
            config=config,
            qubit_labels=qubit_labels,
            pspec=pspec,
            target_model=target_model,
            prep_fiducials=prep_fiducials,
            meas_fiducials=meas_fiducials,
            germs=germs,
            circuit_depths=circuit_depths,
            modes=modes,
            fpr=fpr,
            gst_factory=globals()['TwoQubitGST'],
            **kwargs
        ))

    class TwoQubitGST(gst):
        """GST protocol."""

        @save_init
        def __init__(
            self,
            config:         Config,
            qubit_labels:   Sequence[Tuple[int]],
            pspec:          (
                QubitProcessorSpec
                | Dict[Tuple[int], QubitProcessorSpec]
                | None
            ) = None,
            target_model:   (
                ExplicitOpModel | Dict[Tuple[int], ExplicitOpModel] | None
            ) = None,
            prep_fiducials: (
                Sequence[Circuit]
                | Dict[Tuple[int], Sequence[Circuit]]
                | None
            ) = None,
            meas_fiducials: (
                Sequence[Circuit]
                | Dict[Tuple[int], Sequence[Circuit]]
                | None
            ) = None,
            germs: (
                Sequence[Circuit]
                | Dict[Tuple[int], Sequence[Circuit]]
                | None
            ) = None,
            circuit_depths: Sequence[int] = (1, 2, 4, 8, 16, 32, 64, 128, 256),
            modes:          Sequence[GSTMode | str] = (
                'full TP', 'CPTPLND', 'Target', 'H+S', 'S'
            ),
            fpr:            bool = False,
            **kwargs
        ) -> None:
            if len(qubit_labels) == 1:
                self._use_default_circuits = (
                    pspec is None
                    and prep_fiducials is None
                    and meas_fiducials is None
                    and germs is None
                )

                pspec = (
                    smq2Q_XYCPHASE.processor_spec(qubit_labels[0])
                    if pspec is None else pspec
                )

                target_model = (
                    smq2Q_XYCPHASE.target_model(qubit_labels=qubit_labels[0])
                    if target_model is None else target_model
                )

                prep_fiducials = (
                    smq2Q_XYCPHASE.prep_fiducials(qubit_labels[0])
                    if prep_fiducials is None else prep_fiducials
                )

                meas_fiducials = (
                    smq2Q_XYCPHASE.meas_fiducials(qubit_labels[0])
                    if meas_fiducials is None else meas_fiducials
                )

                germs = (
                    smq2Q_XYCPHASE.germs(qubit_labels[0])
                    if germs is None else germs
                )

                gst.__init__(self,
                    config=config,
                    qubit_labels=qubit_labels,
                    pspec=pspec,
                    target_model=target_model,
                    prep_fiducials=prep_fiducials,
                    meas_fiducials=meas_fiducials,
                    germs=germs,
                    circuit_depths=circuit_depths,
                    modes=modes,
                    fpr=fpr,
                    **kwargs
                )

            elif len(qubit_labels) > 1:
                gst.__init__(self,
                    config=config,
                    qubit_labels=qubit_labels,
                    pspec=pspec,
                    target_model=target_model,
                    prep_fiducials=prep_fiducials,
                    meas_fiducials=meas_fiducials,
                    germs=germs,
                    circuit_depths=circuit_depths,
                    modes=modes,
                    fpr=fpr,
                    gst_factory=globals()['TwoQubitGST'],
                    **kwargs
                )

        @staticmethod
        def _load_2q_edesign(
            qubit_pair:     Tuple[int, int],
            circuit_depths: Sequence[int],
            fpr:            bool
        ) -> StandardGSTDesign | None:
            """Load a pre-generated two-qubit GST edesign.

            Pre-generated 2Q edesigns only exist with FPR; returns None
            immediately when fpr=False.

            Args:
                qubit_pair (Tuple[int, int]): the two qubit labels.
                circuit_depths (Sequence[int]): GST max circuit depths.
                fpr (bool): whether FPR was requested.

            Returns:
                StandardGSTDesign | None: pre-generated edesign, or None if
                    fpr=False, not found, or loading fails (triggers full
                    circuit generation).
            """
            if not fpr:
                return None

            d = '_'.join(str(depth) for depth in circuit_depths)
            path = (
                get_package_directory()
                / 'qcal'
                / 'default_experiments'
                / f'GST_2Q_depths_{d}_fpr'
            )

            if not path.exists():
                return None

            try:
                logger.info(
                    f" Loading pre-generated edesign from {path}/..."
                )
                protocol_data = pygsti.io.read_data_from_dir(path)
                edesign = protocol_data.edesign
                if list(qubit_pair) != [0, 1]:
                    edesign = edesign.map_qubit_labels(
                        {0: qubit_pair[0], 1: qubit_pair[1]}
                    )
                return edesign
            except Exception as e:
                logger.warning(
                    f" Failed to load pre-generated edesign from "
                    f"{path}: {e}. Regenerating..."
                )
                return None

        def _try_load_edesign(self) -> StandardGSTDesign | None:
            """Load a pre-generated edesign when using default circuits.

            Returns:
                StandardGSTDesign | None: pre-generated edesign, or None if
                    custom circuit kwargs were provided, fpr=False, or no
                    matching pre-generated directory exists.
            """
            if getattr(self, '_use_default_circuits', False):
                return self._load_2q_edesign(
                    self._qubit_labels[0], self._circuit_depths, self._fpr
                )
            return None

    return TwoQubitGST(
        config=config,
        qubit_labels=qubit_labels,
        pspec=pspec,
        target_model=target_model,
        prep_fiducials=prep_fiducials,
        meas_fiducials=meas_fiducials,
        germs=germs,
        circuit_depths=circuit_depths,
        modes=modes,
        fpr=fpr,
        **kwargs
    )


def QuantumInstrumentGST(
    qpu:            QPU,
    config:         Config,
    qubits:         Sequence[int],
    pspec:          (
        QubitProcessorSpec | Dict[int, QubitProcessorSpec] | None
    ) = None,
    target_model:   (
        ExplicitOpModel | Dict[int, ExplicitOpModel] | None
    ) = None,
    prep_fiducials: (
        Sequence[Circuit] | Dict[int, Sequence[Circuit]] | None
    ) = None,
    meas_fiducials: (
        Sequence[Circuit] | Dict[int, Sequence[Circuit]] | None
    ) = None,
    germs:          (
        Sequence[Circuit] | Dict[int, Sequence[Circuit]] | None
    ) = None,
    circuit_depths: Sequence[int] = (1,),
    modes:          Sequence[GSTMode | str] = ('Target', 'full TP'),
    **kwargs
) -> Callable:
    """Quantum Instrument Gate Set Tomography.

    This protocol requires a valid pyGSTi installation.

    Args:
        qpu (QPU): custom QPU object.
        config (Config): qcal Config object.
        qubits (Sequence[int]): a list specifying the qubits on which
            to perform GST.
        pspec (QubitProcessorSpec | Dict[int, QubitProcessorSpec] |
            None, optional): a pyGSTi ProcessorSpec object or a
            dictionary of such objects. Defaults to None.
        target_model (ExplicitOpModel | Dict[int, ExplicitOpModel] |
            None, optional): a pyGSTi Model object or a dictionary of
            such objects. Defaults to None.
        prep_fiducials (Sequence[Circuit] |
            Dict[int, Sequence[Circuit]] | None, optional): a list of
            pyGSTi fiducial circuits or a dictionary of such objects.
            Defaults to None.
        meas_fiducials (Sequence[Circuit] |
            Dict[int, Sequence[Circuit]] | None, optional): a list of
            pyGSTi fiducial circuits or a dictionary of such objects.
            Defaults to None.
        germs (Sequence[Circuit] | Dict[int, Sequence[Circuit]] |
            None, optional): a list of pyGSTi germ circuits or a
            dictionary of such objects. Defaults to None.
        circuit_depths (Sequence[int], optional): a list of positive
            integers specifying the circuit depths. Defaults to
            ``[1]``.
        modes (Sequence[GSTMode | str], optional): the modes to fit
            (see ``GST``). Defaults to
            ``('Target', 'full TP')``. Only 'Target' and 'full TP'
            are currently supported for Quantum Instrument GST.
    """
    if len(qubits) == 1:
        gst = type(GST(
            qpu=qpu,
            config=config,
            qubit_labels=qubits,
            pspec=pspec,
            target_model=target_model,
            prep_fiducials=prep_fiducials,
            meas_fiducials=meas_fiducials,
            germs=germs,
            circuit_depths=circuit_depths,
            modes=modes,
            **kwargs
        ))
    else:
        gst = type(SimultaneousGST(
            qpu=qpu,
            config=config,
            qubit_labels=qubits,
            pspec=pspec,
            target_model=target_model,
            prep_fiducials=prep_fiducials,
            meas_fiducials=meas_fiducials,
            germs=germs,
            circuit_depths=circuit_depths,
            modes=modes,
            **kwargs
        ))

    class QuantumInstrumentGST(gst):
        """QI GST protocol."""

        @save_init
        def __init__(
            self,
            config:         Config,
            qubits:         Sequence[int],
            pspec:          (
                QubitProcessorSpec | Dict[int, QubitProcessorSpec] | None
            ) = None,
            target_model:   (
                ExplicitOpModel | Dict[int, ExplicitOpModel] | None
            ) = None,
            prep_fiducials: (
                Sequence[Circuit] | Dict[int, Sequence[Circuit]] | None
            ) = None,
            meas_fiducials: (
                Sequence[Circuit] | Dict[int, Sequence[Circuit]] | None
            ) = None,
            germs: (
                Sequence[Circuit] | Dict[int, Sequence[Circuit]] | None
            ) = None,
            circuit_depths: Sequence[int] = (1,),
            modes:          Sequence[GSTMode | str] = ('Target', 'full TP'),
            **kwargs
        ) -> None:
            if len(circuit_depths) > 1 or circuit_depths[0] != 1:
                raise ValueError(
                    'Long-sequence GST is not currently supported for '
                    'Quantum Instrument GST!'
                )

            if len(modes) > 2 or 'full TP' not in modes:
                raise ValueError(
                    "Only 'Target' and 'full TP' modes are currently supported "
                    "for Quantum Instrument GST!"
                )

            if len(qubits) == 1:
                pspec = (
                    smq1Q_XYI.processor_spec(qubits) if pspec is None
                    else pspec
                )

                target_model = (
                    smq1Q_XYI.target_model(qubit_labels=qubits) if target_model
                    is None else target_model
                )
                target_model.set_all_parameterizations("full TP") # TODO: CPTP
                # Create and add the ideal quantum instrument to the target model
                target_model[('Iz', qubits[0])] = _ideal_z_instrument(
                    target_model
                )

                prep_fiducials = (
                    smq1Q_XYI.prep_fiducials(qubits) if prep_fiducials is None
                    else prep_fiducials
                )

                meas_fiducials = (
                    smq1Q_XYI.meas_fiducials(qubits) if meas_fiducials is None
                    else meas_fiducials
                )

                germs = smq1Q_XYI.germs(qubits) if germs is None else germs
                germs += [ # Add the instrument as a germ
                    pygsti.circuits.Circuit([('Iz', qubits[0])])
                ]

            elif len(qubits) > 1:
                if pspec is None:
                    pspec = {
                        q: smq1Q_XYI.processor_spec((q,)) for q in qubits
                    }

                if target_model is None:
                    target_model = {
                        q: smq1Q_XYI.target_model(qubit_labels=(q,))
                        for q in qubits
                    }
                    for q in qubits: # TODO: CPTP
                        target_model[q].set_all_parameterizations("full TP")
                        target_model[q][('Iz', q)] = _ideal_z_instrument(
                            target_model[q]
                        )

                if prep_fiducials is None:
                    prep_fiducials = {
                        q: smq1Q_XYI.prep_fiducials((q,)) for q in qubits
                    }

                if meas_fiducials is None:
                    meas_fiducials = {
                        q: smq1Q_XYI.meas_fiducials((q,)) for q in qubits
                    }

                if germs is None:
                    germs = {
                        q: smq1Q_XYI.germs((q,)) for q in qubits
                    }
                    for q in qubits:
                        germs[q] += [ # Add the instrument as a germ
                            pygsti.circuits.Circuit([('Iz', q)])
                        ]

            gst.__init__(self,
                config=config,
                qubit_labels=qubits,
                pspec=pspec,
                target_model=target_model,
                prep_fiducials=prep_fiducials,
                meas_fiducials=meas_fiducials,
                germs=germs,
                circuit_depths=circuit_depths,
                modes=modes,
                # fpr=fpr,
                **kwargs
            )

        def save(self):
            """Save all circuits and data."""
            clear_output(wait=True)

            if self._classified_results is None:
                raise ValueError(
                    "No classified results found. Cannot post-process the data!"
                )

            def _run_post_processing(gst_obj, results):
                pp = PostProcessor(
                    self._config,
                    results,
                    passes=[discard_heralded_shots, relabel_esp],
                    aggregate=compute_conditional_counts,
                )
                pp.run()

                # Old way
                # results_df = pd.DataFrame(pp.tm_results)
                # results_df.index = gst_obj._circuits['pygsti_circuit'].values
                # results_df = results_df.apply(
                #     lambda col: col.round().astype('Int64')
                # ).astype(object)
                # results_df = results_df.fillna('--')
                # results_df = results_df.rename(
                #     columns=lambda col: col + ' count'
                # )
                # logger.info(" Saving the pyGSTi results...")
                # filepath = gst_obj.data_manager.save_path + 'data/dataset.txt'
                # with open(filepath, 'w') as f:
                #     f.write(
                #         '## Columns = ' + ', '.join(results_df.columns) + '\n'
                #     )
                #     f.close()
                # results_df.to_csv(filepath, sep=' ', mode='a', header=False)

                # New way
                gst_obj._dataset = DataSet(
                    outcome_labels=[
                        ('0',), ('1',),
                        ('p0', '0'), ('p0', '1'),
                        ('p1', '0'), ('p1', '1')
                    ]
                )
                for i, circuit in enumerate(
                    gst_obj._circuits['pygsti_circuit'].values
                ):
                    results = pp.tm_results[i]
                    results = {
                        tuple(str(k).split(':')): v for k, v in results.items()
                    }
                    gst_obj._dataset[circuit] = results

                if Settings.save_data:
                    logger.info(" Saving the pyGSTi results...")
                    filepath = (
                        gst_obj.data_manager.save_path + 'data/dataset.txt'
                    )
                    write_dataset(filepath, gst_obj._dataset)

                gst_obj._runtime = self._runtime
                if Settings.save_data:
                    qpu.save(gst_obj, create_data_path=False)

            if hasattr(self, '_gst'):
                def _process_qubit_label(ql):
                    gst_obj = self[ql]
                    qset = set(ql) if isinstance(ql, tuple) else {ql}
                    filtered_results = [
                        {q: res[q] for q in qset}
                        for res in self._classified_results
                    ]
                    _run_post_processing(gst_obj, filtered_results)

                max_workers = len(self._qubit_labels)
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = {
                        executor.submit(_process_qubit_label, ql): ql
                        for ql in self._qubit_labels
                    }
                    for future in as_completed(futures):
                        ql = futures[future]
                        try:
                            future.result()
                        except Exception:
                            logger.exception(
                                " Post-processing failed for qubit label %s!",
                                ql
                            )
                            raise

            else:
                _run_post_processing(self, self._classified_results)

    return QuantumInstrumentGST(
        config=config,
        qubits=qubits,
        pspec=pspec,
        target_model=target_model,
        prep_fiducials=prep_fiducials,
        meas_fiducials=meas_fiducials,
        germs=germs,
        circuit_depths=circuit_depths,
        modes=modes,
        **kwargs
    )


def _metric_values(
    name: str, model: ExplicitOpModel, target: ExplicitOpModel
) -> Dict[str, float | NDArray] | float:
    """Evaluate a GST metric on every gate (and instrument) of a model.

    Example:
        >>> from pygsti.modelpacks import smq1Q_XYI
        >>> target = smq1Q_XYI.target_model()
        >>> noisy = target.depolarize(op_noise=0.01)
        >>> ei = _metric_values('entanglement_infidelity', noisy, target)
        >>> {gate: round(float(v), 6) for gate, v in ei.items()}
        {'I(0)': 0.0075, 'X90(0)': 0.0075, 'Y90(0)': 0.0075}
        >>> _metric_values('ptm', noisy, target)['X90(0)'].shape
        (4, 4)
        >>> f = _metric_values('state_prep_fidelity', noisy, target)
        >>> round(float(f), 6)
        1.0

    Args:
        name (str): one of ``_ERROR_BAR_METRICS``.
        model (ExplicitOpModel): estimated model.
        target (ExplicitOpModel): target model.

    Returns:
        Dict[str, float | NDArray] | float: value for each gate label
            (and instrument, for instrument metrics and PTMs), or a single
            float for 'state_prep_fidelity'.
    """
    values = {
        label: fn(model)
        for label, (_, fn) in _metric_label_functions(
            name, model, target
        ).items()
    }
    if name == 'state_prep_fidelity':
        return next(iter(values.values()))
    return values


def _ideal_z_instrument(target_model: ExplicitOpModel) -> Instrument:
    """Ideal Z-basis measure-and-reprepare instrument of a 1Q model.

    Member ``'p<k>'`` maps a state to the post-measurement state of
    outcome ``k``, i.e. the outer product of effect ``E_k`` with itself
    (in the Pauli-product basis).

    Example:
        >>> from pygsti.modelpacks import smq1Q_XYI
        >>> instrument = _ideal_z_instrument(smq1Q_XYI.target_model())
        >>> np.round(instrument['p0'].to_dense(), 3)
        array([[0.5, 0. , 0. , 0.5],
               [0. , 0. , 0. , 0. ],
               [0. , 0. , 0. , 0. ],
               [0.5, 0. , 0. , 0.5]])

    Args:
        target_model (ExplicitOpModel): 1Q target model with effects
            '0' and '1'.

    Returns:
        Instrument: the instrument, with members 'p0' and 'p1'.
    """
    effects = {k: target_model.effects[k].to_dense() for k in ('0', '1')}
    return Instrument({
        f'p{k}': np.outer(effect, effect) for k, effect in effects.items()
    })


def _format_metric(value: float | UFloat) -> str:
    """Format a GST metric for the displayed summary table.

    Ufloats are shown with a one-significant-digit uncertainty and the
    value rounded to match; NaNs (metrics a quantum instrument does not
    have) are shown as '—'.

    Example:
        >>> _format_metric(ufloat(0.012345, 0.00076))
        '0.0123±0.0008'
        >>> _format_metric(0.012345)
        '0.01235'
        >>> _format_metric(np.nan)
        '—'

    Args:
        value (float | UFloat): metric value.

    Returns:
        str: formatted value.
    """
    if isinstance(value, UFloat):
        return format(value, '.1uP')
    if np.isnan(value):
        return '—'
    return f'{value:.4g}'


def _error_bar_method(
    method: ErrorBarMethod | str | None
) -> ErrorBarMethod | None:
    """Check an error bar method and convert it to an ``ErrorBarMethod``.

    Example:
        >>> _error_bar_method('hessian')
        <ErrorBarMethod.HESSIAN: 'hessian'>
        >>> _error_bar_method(None) is None
        True

    Args:
        method (ErrorBarMethod | str | None): error bar method, or None.

    Returns:
        ErrorBarMethod | None: the method, or None.

    Raises:
        ValueError: if ``method`` is not an ``ErrorBarMethod`` value.
    """
    if method is None:
        return None
    try:
        return ErrorBarMethod(method)
    except ValueError:
        raise ValueError(
            "error_bar_method must be one of "
            f"{[str(m) for m in ErrorBarMethod]} or None. Got: {method!r}"
        ) from None


def _gst_modes(
    modes: GSTMode | str | Iterable[GSTMode | str],
    target_model: ExplicitOpModel | None = None,
) -> Tuple[str, ...]:
    """Check GST modes and convert them to a tuple of plain strings.

    A single mode is accepted in place of a sequence. Every mode but
    'Target' must be a pyGSTi model parameterization (see ``GSTMode``),
    which is checked by parameterizing a copy of ``target_model`` with it,
    so that a bad mode fails here rather than in the middle of the GST
    fit. Without a target model, only duplicates are checked.

    Example:
        >>> from pygsti.modelpacks import smq1Q_XYI
        >>> target = smq1Q_XYI.target_model()
        >>> _gst_modes([GSTMode.TARGET, 'CPTPLND'], target)
        ('Target', 'CPTPLND')
        >>> _gst_modes(GSTMode.H_S, target)
        ('H+S',)
        >>> _gst_modes(['CPTPLD'], target)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        ValueError: 'CPTPLD' is not a GST mode. ...

    Args:
        modes (GSTMode | str | Iterable[GSTMode | str]): GST mode(s).
        target_model (ExplicitOpModel | None, optional): target model to
            check the parameterizations against. Defaults to None.

    Returns:
        Tuple[str, ...]: the modes, as plain strings.

    Raises:
        ValueError: if a mode is repeated or is not a parameterization.
    """
    if isinstance(modes, str):  # Includes GSTMode members
        modes = (modes,)
    modes = tuple(str(mode) for mode in modes)
    if len(set(modes)) != len(modes):
        raise ValueError(f"GST modes must be unique. Got: {modes}")
    if target_model is None:
        return modes
    for mode in modes:
        if mode == GSTMode.TARGET:
            continue
        try:
            target_model.copy().set_all_parameterizations(mode)
        except ValueError as error:
            raise ValueError(
                f"{mode!r} is not a GST mode. Use 'Target' or a pyGSTi "
                f"model parameterization, e.g. one of "
                f"{[str(m) for m in GSTMode]}. pyGSTi: {error}"
            ) from None
    return modes


def _with_errors(values: Any, errors: Any) -> Any:
    """Attach error bars to metric values as ufloats.

    ``values`` and ``errors`` have the same structure: a float, an array
    (e.g. a PTM), or a dict of these. Floats become ``ufloat``s and arrays
    become arrays of ufloats. Values with no error (``errors`` is None)
    are returned unchanged.

    Example:
        >>> v = _with_errors({'Gx': 0.0123, 'Gy': 0.02}, {'Gx': 0.0011})
        >>> v['Gx'], v['Gy']
        (0.0123+/-0.0011, 0.02)
        >>> ptm = _with_errors(np.eye(2), np.full((2, 2), 0.01))
        >>> ptm.shape, unumpy.std_devs(ptm)[0, 1]
        ((2, 2), np.float64(0.01))

    Args:
        values (Any): metric values.
        errors (Any): error bars, or None.

    Returns:
        Any: values with error bars attached.
    """
    if errors is None:
        return values
    if isinstance(values, dict):
        return {
            key: _with_errors(value, errors.get(key))
            for key, value in values.items()
        }
    if isinstance(values, np.ndarray):
        return unumpy.uarray(values, errors)
    return ufloat(values, errors)


def _metric_model_functions(
    name: str, model: ExplicitOpModel, target: ExplicitOpModel
) -> Dict[str, ModelFunction]:
    """pyGSTi ModelFunctions for a GST metric, for Hessian error bars.

    Each function depends only on the parameters of its own gate,
    instrument, or state prep, so that the finite-difference gradient
    only varies those parameters. Diamond norms of gates use pyGSTi's
    ``HalfDiamondNorm``, whose gradient avoids one SDP per parameter.

    Args:
        name (str): one of ``_ERROR_BAR_METRICS``.
        model (ExplicitOpModel): estimated model (the center of the
            confidence region).
        target (ExplicitOpModel): target model.

    Returns:
        Dict[str, ModelFunction]: a ModelFunction for each label returned
            by ``_metric_values``. 'state_prep_fidelity' has a single
            entry keyed by the state prep label.
    """
    functions = {}
    for label, (dependency, fn) in _metric_label_functions(
        name, model, target
    ).items():
        if (
            name == 'diamond_norm'
            and dependency[0] == 'gate'
            and hasattr(metrics, 'HalfDiamondNorm')  # requires cvxpy
        ):
            functions[label] = metrics.HalfDiamondNorm(
                model, target, dependency[1]
            )
        else:
            functions[label] = _LabelFunction(model, dependency, fn)
    return functions


class _LabelFunction(ModelFunction):
    """ModelFunction wrapping ``fn(model)`` with a single dependency.

    Args:
        model (ExplicitOpModel): model at which the function is centered.
        dependency (Tuple[str, Any]): (type, label) of the model member
            the function depends on, e.g. ``('gate', Label('Gxpi2', 0))``.
        fn (Callable): function of a model.
    """

    def __init__(
        self,
        model:      ExplicitOpModel,
        dependency: Tuple[str, Any],
        fn:         Callable[[ExplicitOpModel], Any]
    ) -> None:
        self._fn = fn
        ModelFunction.__init__(self, model, [dependency])

    def evaluate(self, model: ExplicitOpModel) -> Any:
        """Evaluate the function at ``model``.

        Args:
            model (ExplicitOpModel): model to evaluate at.

        Returns:
            Any: function value.
        """
        return self._fn(model)


def _metric_label_functions(
    name: str, model: ExplicitOpModel, target: ExplicitOpModel
) -> Dict[str, Tuple[Tuple[str, Any], Callable[[ExplicitOpModel], Any]]]:
    """Per-label functions that evaluate a GST metric.

    The functions take the model to evaluate at, so that they can be
    evaluated on bootstrap models or on models near ``model`` (for
    finite-difference gradients). ``model`` only sets which labels exist.
    Gate metrics are called as ``metric(target_op, op, 'pp')``, and
    instrument metrics as ``metric(instrument, target_instrument, 'pp')``
    (see ``_INSTRUMENT_METRICS``).

    Example:
        >>> from pygsti.modelpacks import smq1Q_XYI
        >>> target = smq1Q_XYI.target_model()
        >>> fns = _metric_label_functions('unitarity', target, target)
        >>> list(fns)
        ['I(0)', 'X90(0)', 'Y90(0)']
        >>> dependency, fn = fns['X90(0)']
        >>> dependency[0], str(dependency[1])
        ('gate', 'Gxpi2:0')
        >>> round(float(fn(target.depolarize(op_noise=0.1))), 6)
        0.81

    Args:
        name (str): one of ``_ERROR_BAR_METRICS``.
        model (ExplicitOpModel): model whose labels are used.
        target (ExplicitOpModel): target model.

    Returns:
        Dict[str, Tuple[Tuple[str, Any], Callable[[ExplicitOpModel], Any]]]:
            for each label, the (type, label) of the model member the
            metric depends on and a function of a model that evaluates it.
    """
    if name == 'state_prep_fidelity':
        prep_label = next(iter(model.preps))
        rho_target = ppvec_to_stdmx(target.prep.to_dense())
        return {
            str(prep_label): (
                ('prep', prep_label),
                lambda m: fidelity(
                    rho_target, ppvec_to_stdmx(m.prep.to_dense())
                )
            )
        }

    functions = {}
    for gl in model.operations:
        if name == 'ptm':
            fn = partial(_dense_op, gl=gl)
        elif name == 'error_generator_rates':
            fn = partial(
                _op_errorgen_rates,
                target_op=target.operations[gl].to_dense(),
                gl=gl
            )
        elif name == 'error_budget':
            fn = partial(
                _op_error_budget,
                target_op=target.operations[gl].to_dense(),
                gl=gl
            )
        elif name == 'unitarity':
            fn = partial(_op_unitarity, gl=gl)
        else:
            fn = partial(
                _op_metric,
                metric=_GATE_METRICS[name],
                target_op=target.operations[gl].to_dense(),
                gl=gl
            )
        functions[_gate_label(gl, model)] = (('gate', gl), fn)

    instruments = getattr(model, 'instruments', {})
    if name == 'ptm':
        for instr, effects in instruments.items():
            for p in effects:
                functions[f'{_gate_label(instr, model)}.{p}'] = (
                    ('instrument', instr),
                    partial(_dense_instrument_member, instr=instr, p=p)
                )
    elif name in _INSTRUMENT_METRICS:
        for instr in instruments:
            if instr not in getattr(target, 'instruments', {}):
                continue
            functions[_gate_label(instr, model)] = (
                ('instrument', instr),
                partial(
                    _instrument_metric,
                    metric=_INSTRUMENT_METRICS[name],
                    target_instrument=target.instruments[instr],
                    instr=instr
                )
            )
    return functions


def _dense_op(model: ExplicitOpModel, gl: Any) -> NDArray:
    """PTM of gate ``gl`` of ``model``."""
    return model.operations[gl].to_dense()


def _op_unitarity(model: ExplicitOpModel, gl: Any) -> float:
    """Unitarity of gate ``gl`` of ``model``."""
    return op_unitarity(model.operations[gl].to_dense())


def _op_metric(
    model:     ExplicitOpModel,
    metric:    Callable,
    target_op: NDArray,
    gl:        Any
) -> float:
    """``metric(target_op, op, 'pp')`` for gate ``gl`` of ``model``."""
    return metric(target_op, model.operations[gl].to_dense(), 'pp')


def _op_errorgen_rates(
    model: ExplicitOpModel, target_op: NDArray, gl: Any
) -> NDArray:
    """Elementary error generator rates of gate ``gl`` of ``model``.

    Args:
        model (ExplicitOpModel): model containing gate ``gl``.
        target_op (NDArray): target PTM of the gate, in the 'pp' basis.
        gl (Any): gate label.

    Returns:
        NDArray: rates, ordered as the labels of ``_errorgen_projector``.
    """
    return _errorgen_rates(
        _error_generator(model.operations[gl].to_dense(), target_op)
    )


def _op_error_budget(
    model: ExplicitOpModel, target_op: NDArray, gl: Any
) -> NDArray:
    """Error budget of gate ``gl`` of ``model`` (see ``_error_budget``).

    Args:
        model (ExplicitOpModel): model containing gate ``gl``.
        target_op (NDArray): target PTM of the gate, in the 'pp' basis.
        gl (Any): gate label.

    Returns:
        NDArray: error budget, of shape ``(3 * n_supports, 2)``.
    """
    return _error_budget(_op_errorgen_rates(model, target_op, gl))


def _generator_infidelity(
    target_op: NDArray, op: NDArray, mx_basis: str = 'pp'
) -> float:
    """Generator infidelity ``eps + theta^2`` of ``op``.

    With the J-probability ``eps = sum_P s_P`` and J-amplitude ``theta``
    of its error generator (arXiv:2103.01928; see ``_error_budget``).
    Called like the pyGSTi gate metrics in ``_GATE_METRICS``.

    Example:
        >>> from pygsti.modelpacks import smq1Q_XYI
        >>> target = smq1Q_XYI.target_model()
        >>> T = target.operations['Gxpi2', 0].to_dense()
        >>> G = target.depolarize(op_noise=0.03).operations[
        ...     'Gxpi2', 0].to_dense()
        >>> round(_generator_infidelity(T, G), 6)  # 3 * -log(0.97) / 4
        0.022844

    Args:
        target_op (NDArray): target PTM, in the 'pp' basis.
        op (NDArray): estimated PTM, in the 'pp' basis.
        mx_basis (str, optional): basis of the PTMs; must be 'pp'.
            Defaults to 'pp'.

    Returns:
        float: generator infidelity.
    """
    _check_pp_basis(mx_basis)
    budget = _error_budget(_errorgen_rates(_error_generator(op, target_op)))
    return float(budget[:, 0].sum())


def _total_error(
    target_op: NDArray, op: NDArray, mx_basis: str = 'pp'
) -> float:
    """Total error ``eps + theta`` of ``op``.

    With the J-probability ``eps = sum_P s_P`` and J-amplitude ``theta``
    of its error generator (arXiv:2103.01928; see ``_error_budget``).
    Called like the pyGSTi gate metrics in ``_GATE_METRICS``.

    Example:
        >>> import scipy.linalg as sl
        >>> from pygsti.tools import unitary_to_pauligate
        >>> # Z over-rotation by 0.02 rad: theta = h_Z = 0.01.
        >>> U = sl.expm(-1j * 0.01 * np.diag([1, -1]))
        >>> G = unitary_to_pauligate(U)
        >>> round(_total_error(np.eye(4), G), 6)
        0.01
        >>> round(_generator_infidelity(np.eye(4), G), 6)
        0.0001

    Args:
        target_op (NDArray): target PTM, in the 'pp' basis.
        op (NDArray): estimated PTM, in the 'pp' basis.
        mx_basis (str, optional): basis of the PTMs; must be 'pp'.
            Defaults to 'pp'.

    Returns:
        float: total error.
    """
    _check_pp_basis(mx_basis)
    budget = _error_budget(_errorgen_rates(_error_generator(op, target_op)))
    return float(budget[:, 1].sum())


def _check_pp_basis(mx_basis: Any) -> None:
    """Raise unless ``mx_basis`` is the Pauli-product basis 'pp'.

    Args:
        mx_basis (Any): basis of a PTM.

    Raises:
        ValueError: if ``mx_basis`` is not 'pp'.
    """
    if mx_basis != 'pp':
        raise ValueError(
            f"Error generator rates need PTMs in the 'pp' basis, not "
            f"{mx_basis!r}."
        )


def _error_budget(rates: NDArray) -> NDArray:
    """Error budget of a gate, by error type and support.

    Rows are ``(type, support)`` for each type in ``_BUDGET_TYPES`` and
    each support of ``_error_budget_supports``; columns are the
    contributions to ``_BUDGET_METRICS``. With the J-amplitudes
    ``alpha_R`` of the rates (``_jamiolkowski_amplitudes``), whose
    imaginary part ``-h_R`` comes from the 'H' rates and real part
    ``ca_R`` from the 'C' and 'A' rates:

    ::

        row (type, support)   generator_infidelity   total_error
        ('H', support)        sum_R h_R^2            sum_R h_R^2 / theta
        ('S', support)        sum_P s_P              sum_P s_P
        ('C+A', support)      sum_R ca_R^2           sum_R ca_R^2 / theta

    summed over the Paulis ``P`` or ``R`` acting on that support, with
    ``theta^2 = sum_R |alpha_R|^2`` over all Paulis. Each column sums to
    ``eps + theta^2`` and ``eps + theta``, respectively.

    Example:
        >>> labels, _ = _errorgen_projector(16)
        >>> _error_budget_supports(16)  # Q_a, Q_b, Q_aQ_b
        ((0,), (1,), (0, 1))
        >>> # A(IX,IY) adds an amplitude on IZ (support Q_b); C(XI,YI) of
        >>> # anticommuting Paulis adds none.
        >>> known = {('H', 'ZZ'): 0.03, ('H', 'IZ'): 0.024,
        ...          ('S', 'ZI'): 0.001, ('A', 'IX,IY'): 0.032,
        ...          ('C', 'XI,YI'): 0.5}
        >>> rates = np.array([known.get(label, 0.0) for label in labels])
        >>> _error_budget(rates).round(6)  # theta = 0.05
        array([[0.      , 0.      ],
               [0.000576, 0.01152 ],
               [0.0009  , 0.018   ],
               [0.001   , 0.001   ],
               [0.      , 0.      ],
               [0.      , 0.      ],
               [0.      , 0.      ],
               [0.001024, 0.02048 ],
               [0.      , 0.      ]])

    Args:
        rates (NDArray): error generator rates, ordered as the labels of
            ``_errorgen_projector``.

    Returns:
        NDArray: error budget, of shape ``(3 * n_supports, 2)``.
    """
    dim = int(round(np.sqrt(len(rates) + 0.25) + 0.5))  # n = d2 (d2 - 1)
    labels = _errorgen_projector(dim)[0]
    supports = _error_budget_supports(dim)
    paulis, amplitudes = _jamiolkowski_amplitudes(dim)
    sums = {
        (typ, support): 0.0 for typ in _BUDGET_TYPES for support in supports
    }
    for (typ, pauli), rate in zip(labels, rates, strict=True):
        if typ == 'S':
            sums['S', _pauli_support(pauli)] += rate
    for pauli, alpha in zip(paulis, amplitudes @ rates, strict=True):
        sums['H', _pauli_support(pauli)] += alpha.imag**2
        sums['C+A', _pauli_support(pauli)] += alpha.real**2
    theta = np.sqrt(sum(
        value for (typ, _), value in sums.items() if typ != 'S'
    ))
    budget = np.empty((len(sums), 2))
    for k, ((typ, _), value) in enumerate(sums.items()):
        amplitude_share = 0.0 if theta == 0 else value / theta
        budget[k] = (value, value if typ == 'S' else amplitude_share)
    return budget


@cache
def _jamiolkowski_amplitudes(dim: int) -> Tuple[List[str], NDArray]:
    """J-amplitude of each elementary error generator, on each Pauli.

    The J-amplitude of an error generator ``L`` (arXiv:2103.01928, Eq.
    41) is ``theta = ||(1 - |Psi><Psi|) rho_J(L) |Psi>||``, with
    ``rho_J(L) = (L x 1)[|Psi><Psi|]`` its Choi state and ``|Psi>`` the
    maximally entangled state. Expanding ``rho_J(L) |Psi>`` in the
    orthonormal states ``(R x 1)|Psi>`` of the non-identity Paulis ``R``
    gives ``theta^2 = sum_R |alpha_R|^2``, where

    ::

        alpha_R = <Psi| (R x 1) rho_J(L) |Psi>
                = (1/d^2) sum_ij <i| R L(|i><j|) |j>

    is linear in ``L``. Row ``R``, column ``k`` of the returned matrix is
    ``alpha_R`` of the ``k``-th elementary generator, so that ``matrix @
    rates`` gives the amplitudes of a rate vector. ``H_R`` contributes
    ``-i`` to ``R``, 'C' (for commuting) and 'A' (for anticommuting)
    generators of ``P, Q`` contribute ``+-1`` to ``R ~ PQ``, and 'S'
    generators contribute nothing (they only shift the identity, i.e.
    the J-probability).

    Example:
        >>> paulis, amplitudes = _jamiolkowski_amplitudes(4)
        >>> labels, _ = _errorgen_projector(4)
        >>> paulis, amplitudes.shape
        (['X', 'Y', 'Z'], (3, 12))
        >>> for label in [('H', 'X'), ('S', 'X'), ('C', 'X,Y'),
        ...               ('A', 'X,Y')]:
        ...     print(label, amplitudes[:, labels.index(label)].round(3))
        ('H', 'X') [0.-1.j 0.+0.j 0.+0.j]
        ('S', 'X') [0.+0.j 0.+0.j 0.+0.j]
        ('C', 'X,Y') [0.+0.j 0.+0.j 0.+0.j]
        ('A', 'X,Y') [ 0.+0.j  0.+0.j -1.+0.j]

    Args:
        dim (int): superoperator dimension, e.g. 4 for one qubit.

    Returns:
        Tuple[List[str], NDArray]: the non-identity Paulis ``R``, and the
            (read-only) matrix of shape ``(len(R), n_rates)``.
    """
    labels = _errorgen_projector(dim)[0]
    generators = {
        (typ, ','.join(label.basis_element_labels)): np.asarray(generator)
        for typ in _ERRORGEN_TYPES
        for label, generator in elementary_errorgens(dim, typ, 'PP').items()
    }
    d = int(round(np.sqrt(dim)))
    basis = Basis.cast('PP', dim)
    paulis = list(basis.labels[1:])
    pauli_matrices = np.array(basis.elements[1:])
    superops = np.array(
        [generators[label] for label in labels]
    ).reshape(len(labels), d, d, d, d)
    amplitudes = np.einsum(
        'rim,kmjij->rk', pauli_matrices, superops
    ) / d**2
    amplitudes.flags.writeable = False
    return paulis, amplitudes


def _pauli_support(pauli: str) -> Tuple[int, ...]:
    """Positions of the non-identity factors of a Pauli label.

    Example:
        >>> _pauli_support('XIZ')
        (0, 2)

    Args:
        pauli (str): Pauli label, e.g. 'XI'.

    Returns:
        Tuple[int, ...]: qubit positions the Pauli acts on.
    """
    return tuple(i for i, p in enumerate(pauli) if p != 'I')


def _error_budget_segments(
    budget: pd.DataFrame, mode: str
) -> Tuple[List[str], List[Tuple[str, str, NDArray]]]:
    """Stacked-bar segments of the error budget of one mode.

    The 'total_error' contributions of ``GST.error_budget`` for ``mode``,
    as one segment per (type, support): stochastic ('S') first, then
    Hamiltonian ('H'), then correlation and active ('C+A'), each over
    the supports in budget order (types missing from ``budget`` are
    skipped). Each segment holds the contribution of every gate (ufloats
    when the budget has error bars).

    Example:
        >>> budget = pd.DataFrame(
        ...     {'generator_infidelity': [1e-6, 0.002, 4e-6, 0.001],
        ...      'total_error': [0.001, 0.002, 0.002, 0.001]},
        ...     index=pd.MultiIndex.from_tuples(
        ...         [('CPTPLND', g, t, 'Q0') for g in ('Gx', 'Gy')
        ...          for t in ('H', 'S')],
        ...         names=['Mode', 'Gate', 'Type', 'Support'],
        ...     ),
        ... )
        >>> gates, segments = _error_budget_segments(budget, 'CPTPLND')
        >>> gates
        ['Gx', 'Gy']
        >>> [(typ, support, values.tolist())
        ...  for typ, support, values in segments]
        [('S', 'Q0', [0.002, 0.001]), ('H', 'Q0', [0.001, 0.002])]

    Args:
        budget (pd.DataFrame): ``GST.error_budget``.
        mode (str): GST mode.

    Returns:
        Tuple[List[str], List[Tuple[str, str, NDArray]]]: the gates, and
            the (type, support, contribution of each gate) segments.
    """
    total = budget.loc[mode, 'total_error']
    gates = list(total.index.unique('Gate'))
    supports = list(total.index.unique('Support'))
    types = set(total.index.unique('Type'))
    segments = []
    for typ in [typ for typ in ('S', 'H', 'C+A') if typ in types]:
        for support in supports:
            values = [total.loc[(gate, typ, support)] for gate in gates]
            segments.append((typ, support, np.array(values)))
    return gates, segments


def _gate_label(label: Any, model: ExplicitOpModel) -> str:
    """qcal label of a pyGSTi gate or instrument label, e.g. 'X90(0)'.

    The pyGSTi gate is mapped to qcal gates with the default
    ``PyGSTiTranspiler`` gate mapper (pyGSTi's gate names, e.g. 'Gxpi2',
    have a fixed meaning), and labeled with ``str`` of the qcal gate.
    Parallel gates (e.g. 'Gxx', or the idle '[]' on several qubits) are
    joined with spaces, in qubit order. Labels that do not map to a single
    layer of gates (e.g. the Cliffords 'Gc0', ..., which map to several
    layers), that have arguments, or that the mapper does not know keep
    their pyGSTi label.

    Example:
        >>> from pygsti.baseobjs import Label
        >>> from pygsti.modelpacks import smq2Q_XYCPHASE
        >>> model = smq2Q_XYCPHASE.target_model(qubit_labels=(0, 1))
        >>> [_gate_label(gl, model) for gl in model.operations]
        ['X90(1)', 'Y90(1)', 'X90(0)', 'Y90(0)', 'CZ(0, 1)']
        >>> _gate_label(Label(()), model)  # Idle layer
        'I(0) I(1)'
        >>> _gate_label(Label('Iz', 0), model)
        'MCM(0)'
        >>> _gate_label(Label('Gc3', 0), model)  # Several layers
        'Gc3:0'

    Args:
        label (Any): pyGSTi label of a gate, layer, or instrument.
        model (ExplicitOpModel): model, whose qubits the idle acts on.

    Returns:
        str: the qcal label.
    """
    if label.name == 'COMPOUND' and len(label.components) == 0:  # Idle
        name = 'Empty'
        qubits = model.state_space.sole_tensor_product_block_labels
    else:
        name, qubits = label.name, label.sslbls
    if qubits is None or label.args:
        return str(label)
    qubits = tuple(int(str(q).replace('Q', '')) for q in qubits)
    try:
        if name == 'Empty':
            gates = set().union(
                *(_pygsti_gate_mapper().call(name, q) for q in qubits)
            )
        else:
            gates = _pygsti_gate_mapper().call(name, qubits)
    except Exception:  # Unknown to the mapper
        return str(label)
    if not isinstance(gates, set):  # Maps to several layers
        return str(label)
    return ' '.join(
        str(gate) for gate in sorted(gates, key=lambda gate: gate.qubits)
    )


@cache
def _pygsti_gate_mapper() -> GateMapper:
    """Default map from pyGSTi gate names to qcal gates.

    Returns:
        GateMapper: ``PyGSTiTranspiler().gate_mapper``.
    """
    return PyGSTiTranspiler().gate_mapper


def _hover_text(gate: str, name: str, value: float, err: float) -> str:
    """Hover text of one gate's value in the error budget plot.

    Example:
        >>> _hover_text('X90(0)', 'Total Error', 7.83112, 0.26201)
        'X90(0)<br>Total Error: 7.8311 ± 0.2620%'
        >>> _hover_text('X90(0)', 'Total Error', 7.83112, 0.0)
        'X90(0)<br>Total Error: 7.8311%'

    Args:
        gate (str): gate label.
        name (str): name of the plotted quantity.
        value (float): value, in %.
        err (float): 1 sigma error bar, in % (omitted when 0).

    Returns:
        str: the hover text.
    """
    text = f'{gate}<br>{name}: {value:.4f}'
    if err > 0:
        text += f' ± {err:.4f}'
    return text + '%'


class _BudgetPanel(NamedTuple):
    """Data of one mode's panel in the error budget plot.

    Attributes:
        mode (str): GST mode (the panel title).
        gates (List[str]): gate labels, one bar each.
        segments (List[Tuple[str, str, NDArray]]): the (type, support,
            contribution of each gate) bar segments, from
            ``_error_budget_segments``.
        lines (List[Tuple[str, str, List[float | UFloat]]]): the (label,
            plotly dash style, value of each gate) of the total error and
            generator infidelity lines.
        n_supports (int): number of supports, i.e. shades of each type.
    """

    mode: str
    gates: List[str]
    segments: List[Tuple[str, str, NDArray]]
    lines: List[Tuple[str, str, List[float | UFloat]]]
    n_supports: int


def _budget_colors(panel: _BudgetPanel) -> List[Tuple[float, ...]]:
    """RGBA color of each bar segment of an error budget panel.

    Each type has its own colormap (S orange, H blue, C+A green), with one
    shade per support.

    Args:
        panel (_BudgetPanel): error budget panel.

    Returns:
        List[Tuple[float, ...]]: the color of each segment.
    """
    shades = np.linspace(0.4, 0.8, panel.n_supports)
    colormaps = {
        'S': plt.cm.Oranges, 'H': plt.cm.Blues, 'C+A': plt.cm.Greens
    }
    return [
        colormaps[typ](shades[i % panel.n_supports])
        for i, (typ, _, _) in enumerate(panel.segments)
    ]


def _error_budget_plotly_figure(panels: List[_BudgetPanel]) -> go.Figure:
    """Interactive (plotly) figure of the error budget.

    Each metric is a thick line across its gate's bar, drawn through 3
    points (left edge, center, right edge) with a gap (NaN) between gates,
    and with the error bar on the center point. The x axis is numeric
    (bar centers at 0, 1, ...), with the gates as tick labels.

    Args:
        panels (List[_BudgetPanel]): one panel per mode.

    Returns:
        go.Figure: the figure.
    """
    fig = make_subplots(
        rows=1, cols=len(panels), shared_yaxes=True,
        subplot_titles=[panel.mode for panel in panels],
        horizontal_spacing=0.05,
    )
    half = _BUDGET_BAR_WIDTH / 2
    for k, panel in enumerate(panels):
        gates = panel.gates
        x = np.arange(len(gates))
        for (typ, support, segment), color in zip(
            panel.segments, _budget_colors(panel), strict=True
        ):
            values = 100 * unumpy.nominal_values(segment)  # %
            errs = 100 * unumpy.std_devs(segment)
            name = f'{_BUDGET_TYPE_NAMES[typ]} {support}'
            fig.add_trace(
                go.Bar(
                    x=x, y=values, name=name, customdata=gates,
                    width=_BUDGET_BAR_WIDTH, marker_color=to_hex(color),
                    legendgroup=name, showlegend=k == 0,
                    hovertext=[
                        _hover_text(gate, name, value, err)
                        for gate, value, err
                        in zip(gates, values, errs, strict=True)
                    ],
                    hovertemplate='%{hovertext}<extra></extra>',
                ),
                row=1, col=k + 1,
            )

        gap = np.full(len(x), np.nan)
        line_x = np.column_stack([x - half, x, x + half, gap]).ravel()
        for label, dash, values in panel.lines:
            y = 100 * unumpy.nominal_values(values)
            err = 100 * unumpy.std_devs(values)
            zeros = np.zeros(len(err))
            texts = [
                _hover_text(gate, label, value, e)
                for gate, value, e in zip(gates, y, err, strict=True)
            ]
            fig.add_trace(
                go.Scatter(
                    x=line_x,
                    y=np.column_stack([y, y, y, gap]).ravel(),
                    mode='lines', name=label,
                    line={'color': 'black', 'width': 4, 'dash': dash},
                    error_y={
                        'array': np.column_stack(
                            [zeros, err, zeros, zeros]
                        ).ravel(),
                        'visible': bool(np.any(err > 0)),
                        'color': 'black',
                    },
                    connectgaps=False,
                    legendgroup=label, showlegend=k == 0,
                    hovertext=[
                        t for text in texts for t in (text, text, text, '')
                    ],
                    hovertemplate='%{hovertext}<extra></extra>',
                ),
                row=1, col=k + 1,
            )
        fig.update_xaxes(
            tickvals=x, ticktext=gates, tickangle=-45, row=1, col=k + 1
        )

    n_gates = max(len(panel.gates) for panel in panels)
    fig.update_layout(
        barmode='relative',
        title={'text': 'Error Budget'},
        height=450,
        width=max(450, 80 * n_gates + 200) * len(panels) + 200,
    )
    fig.update_yaxes(title_text='Error (%)', row=1, col=1)
    return fig


def _error_budget_matplotlib_figure(
    panels: List[_BudgetPanel]
) -> plt.Figure:
    """Static (matplotlib) figure of the error budget, for saving.

    The same plot as ``_error_budget_plotly_figure``: stacked bars, with
    positive and negative segments stacked separately, and the metrics
    as thick horizontal lines across the bars.

    Args:
        panels (List[_BudgetPanel]): one panel per mode.

    Returns:
        plt.Figure: the figure. The caller closes it.
    """
    n_gates = max(len(panel.gates) for panel in panels)
    fig, axes = plt.subplots(
        1, len(panels), squeeze=False, sharey=True, layout='constrained',
        figsize=(max(4, 0.9 * n_gates + 2) * len(panels), 4.5),
    )
    half = _BUDGET_BAR_WIDTH / 2
    for k, panel in enumerate(panels):
        ax = axes[0, k]
        x = np.arange(len(panel.gates))
        positive = np.zeros(len(x))
        negative = np.zeros(len(x))
        for (typ, support, segment), color in zip(
            panel.segments, _budget_colors(panel), strict=True
        ):
            values = 100 * unumpy.nominal_values(segment)  # %
            ax.bar(
                x, values, width=_BUDGET_BAR_WIDTH, color=color,
                bottom=np.where(values >= 0, positive, negative),
                label=f'{_BUDGET_TYPE_NAMES[typ]} {support}'
                if k == 0 else None,
            )
            positive += np.where(values >= 0, values, 0)
            negative += np.where(values < 0, values, 0)

        for label, dash, values in panel.lines:
            y = 100 * unumpy.nominal_values(values)
            err = 100 * unumpy.std_devs(values)
            ax.hlines(
                y, x - half, x + half, colors='k', linewidth=3,
                linestyles='solid' if dash == 'solid' else 'dashed',
                label=label if k == 0 else None, zorder=3,
            )
            if np.any(err > 0):
                ax.errorbar(
                    x, y, yerr=err, fmt='none', ecolor='k', capsize=3,
                    zorder=3,
                )

        # Zero-height segments on top of a bar make its top a sticky
        # y-limit, which would clip the total error line.
        ax.use_sticky_edges = False
        ax.margins(y=0.05)
        ax.axhline(0, color='k', linewidth=0.5)
        ax.set_xticks(x, panel.gates, rotation=45, ha='right')
        ax.set_title(panel.mode)
    axes[0, 0].set_ylabel('Error (%)')
    fig.legend(loc='outside right center', frameon=False)
    fig.suptitle('Error Budget', fontsize=15)
    return fig


def _ptm_plotly_figure(
    model: str, gates: List[str], ptms: List[NDArray]
) -> go.Figure:
    """Interactive (plotly) heatmaps of the PTMs of one mode.

    With error bars (arrays of ufloats), the hover text shows each
    entry's 1 sigma error.

    Args:
        model (str): GST mode (the title).
        gates (List[str]): gate labels.
        ptms (List[NDArray]): the PTM of each gate.

    Returns:
        go.Figure: the figure.
    """
    dim = ptms[0].shape[0]
    labels = _PTM_PAULI_LABELS[dim]
    nrows, ncols = calculate_nrows_ncols(
        len(gates), max_ncols={4: 3, 16: 2}[dim]
    )
    fig = make_subplots(
        rows=nrows, cols=ncols, vertical_spacing=0.15,
        horizontal_spacing=0.05, subplot_titles=gates,
    )
    fig.update_annotations(font_size=12, yshift=5)
    for k in range(nrows * ncols):
        row, col = k // ncols + 1, k % ncols + 1
        if k >= len(gates):
            fig.update_xaxes(visible=False, row=row, col=col)
            fig.update_yaxes(visible=False, row=row, col=col)
            continue
        hover = {}
        if ptms[k].dtype == object:  # Arrays of ufloats with error bars
            hover = {
                'customdata': unumpy.std_devs(ptms[k]),
                'hovertemplate': (
                    '%{y}, %{x}: %{z:.4f} ± %{customdata:.4f}'
                    '<extra></extra>'
                ),
            }
        fig.add_trace(
            go.Heatmap(
                z=unumpy.nominal_values(ptms[k]), x=labels, y=labels,
                coloraxis='coloraxis', **hover
            ),
            row=row, col=col,
        )
        fig.update_yaxes(
            categoryorder='array', categoryarray=list(reversed(labels)),
            row=row, col=col,
        )
    fig.update_layout(
        coloraxis={
            'colorscale': 'RdBu', 'cmin': -1, 'cmax': 1,
            'colorbar': {'title': 'Value'},
        },
        height=350 * nrows + 50,
        width=350 * ncols,
        title={'text': model, 'pad': {'t': 10, 'b': 10}},
        margin={'t': 100},
    )
    return fig


def _ptm_matplotlib_figure(
    model: str, gates: List[str], ptms: List[NDArray]
) -> plt.Figure:
    """Static (matplotlib) heatmaps of the PTMs of one mode, for saving.

    Each entry is annotated with its (nominal) value.

    Args:
        model (str): GST mode (the title).
        gates (List[str]): gate labels.
        ptms (List[NDArray]): the PTM of each gate.

    Returns:
        plt.Figure: the figure. The caller closes it.
    """
    dim = ptms[0].shape[0]
    labels = _PTM_PAULI_LABELS[dim]
    size = {4: 5, 16: 7.5}[dim]  # Size of each subplot
    nrows, ncols = calculate_nrows_ncols(
        len(gates), max_ncols={4: 3, 16: 2}[dim]
    )
    fig, axes = plt.subplots(
        nrows, ncols, squeeze=False, layout='constrained',
        figsize=(size * ncols, size * nrows),
    )
    fig.suptitle(model, fontsize=15)
    for k, ax in enumerate(axes.flat):
        if k >= len(gates):
            ax.axis('off')
            continue
        ptm = unumpy.nominal_values(ptms[k])
        im = ax.imshow(ptm, cmap='RdBu', vmin=-1, vmax=1)
        ax.set_xticks(range(dim), labels, fontsize=12)
        ax.set_yticks(range(dim), labels, fontsize=12)
        cax = make_axes_locatable(ax).append_axes(
            'right', size='3%', pad=0.05
        )
        cb = fig.colorbar(im, cax=cax)
        cb.set_ticks([-1, 0, 1])
        cb.set_ticklabels(['-1', '0', '1'])
        for m in range(dim):
            for n in range(dim):
                ax.text(
                    n, m, f'{ptm[m, n]:.2f}', ha='center', va='center',
                    color='w' if abs(ptm[m, n]) > 0.5 else 'k',
                )
        ax.set_title(gates[k])
    return fig


@cache
def _error_budget_supports(dim: int) -> Tuple[Tuple[int, ...], ...]:
    """Supports of the error budget: every nonempty set of qubits.

    Each support is a tuple of qubit positions in the Pauli labels of
    ``_errorgen_projector(dim)``, ordered by size, then lexicographically.

    Example:
        >>> _error_budget_supports(4)
        ((0,),)
        >>> _error_budget_supports(64)
        ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2))

    Args:
        dim (int): superoperator dimension, e.g. 4 for one qubit.

    Returns:
        Tuple[Tuple[int, ...], ...]: supports.
    """
    n_qubits = len(_errorgen_projector(dim)[0][0][1])
    return tuple(
        support
        for size in range(1, n_qubits + 1)
        for support in combinations(range(n_qubits), size)
    )


def _support_names(model: ExplicitOpModel) -> List[str]:
    """Names of the error budget supports of a model, e.g. 'Q3Q4'.

    Each support is named by the labels of its qubits in the model's state
    space, falling back to their positions if the state space has no
    single set of qubit labels.

    Example:
        >>> from pygsti.modelpacks import smq2Q_XYCPHASE
        >>> _support_names(smq2Q_XYCPHASE.target_model(qubit_labels=(3, 4)))
        ['Q3', 'Q4', 'Q3Q4']

    Args:
        model (ExplicitOpModel): GST model.

    Returns:
        List[str]: name of each support of ``_error_budget_supports``.
    """
    supports = _error_budget_supports(model.dim)
    try:
        qubits = model.state_space.sole_tensor_product_block_labels
    except (AttributeError, AssertionError, ValueError):
        qubits = range(len(supports[-1]))
    if len(qubits) != len(supports[-1]):
        qubits = range(len(supports[-1]))
    return [
        ''.join(f'Q{qubits[i]}' for i in support) for support in supports
    ]


def _error_generator(op: NDArray, target_op: NDArray) -> NDArray:
    """Post-gate error generator ``L = log(op target_op^-1)``.

    pyGSTi's 'logGTi' error generator, so that ``op = exp(L) target_op``.
    If ``op`` is far from ``target_op``, pyGSTi falls back to an
    approximate real log (with a warning). If that fails too, a warning
    is logged and a NaN matrix returned, so that one bad gate does not
    stop the rates of the others.

    Example:
        >>> from pygsti.modelpacks import smq1Q_XYI
        >>> target = smq1Q_XYI.target_model()
        >>> T = target.operations['Gxpi2', 0].to_dense()
        >>> G = target.depolarize(op_noise=0.03).operations[
        ...     'Gxpi2', 0].to_dense()
        >>> np.round(np.diag(_error_generator(G, T)), 4)  # log(0.97)
        array([ 0.    , -0.0305, -0.0305, -0.0305])

    Args:
        op (NDArray): estimated PTM, in the 'pp' basis.
        target_op (NDArray): target PTM, in the 'pp' basis.

    Returns:
        NDArray: error generator, in the 'pp' basis.
    """
    try:
        return op_error_generator(op, target_op, 'pp', 'logGTi')
    except (ValueError, np.linalg.LinAlgError):
        logger.warning(
            " Could not take the error generator (matrix log) of a gate; "
            "its error generator rates are NaN."
        )
        return np.full(op.shape, np.nan)


def _errorgen_rates(errorgen: NDArray) -> NDArray:
    """Project an error generator onto the elementary error generators.

    Equivalent to pyGSTi's ``project_errorgen(errorgen, typ, 'PP', 'pp')``
    for each type in ``_ERRORGEN_TYPES``, concatenated, but with the dual
    elementary error generators precomputed (``_errorgen_projector``),
    which keeps the finite-difference Hessian error bars cheap.

    Example:
        >>> import scipy.linalg as sl
        >>> from pygsti.tools import unitary_to_pauligate
        >>> # A Z over-rotation by 0.02 rad, exp(-i 0.01 Z):
        >>> U = sl.expm(-1j * 0.01 * np.diag([1, -1]))
        >>> L = sl.logm(unitary_to_pauligate(U)).real
        >>> labels, _ = _errorgen_projector(4)
        >>> rates = _errorgen_rates(L)
        >>> {
        ...     lbl: round(float(r), 6)
        ...     for lbl, r in zip(labels, rates) if abs(r) > 1e-9
        ... }
        {('H', 'Z'): 0.01}

    Args:
        errorgen (NDArray): error generator, in the 'pp' basis.

    Returns:
        NDArray: rates, ordered as the labels of ``_errorgen_projector``.
    """
    projector = _errorgen_projector(errorgen.shape[0])[1]
    return (projector @ change_basis(errorgen, 'pp', 'std').ravel()).real


@cache
def _errorgen_projector(
    dim: int
) -> Tuple[List[Tuple[str, str]], NDArray]:
    """Labels and stacked duals of the elementary error generators.

    Row ``k`` of the projector is the complex conjugate of the flattened
    dual of the ``k``-th elementary error generator (in the 'std' basis),
    so that ``projector @ L_std.ravel()`` gives every rate of ``L`` at
    once. The labels are ``(type, paulis)`` for each type in
    ``_ERRORGEN_TYPES``, in pyGSTi's order, with the pair of Paulis of a
    'C' or 'A' generator joined by a comma.

    Example:
        >>> labels, projector = _errorgen_projector(16)  # two qubits
        >>> len(labels), projector.shape  # 15 H + 15 S + 105 C + 105 A
        (240, (240, 256))
        >>> labels[0], labels[15], labels[30]
        (('H', 'IX'), ('S', 'IX'), ('C', 'IX,IY'))

    Args:
        dim (int): superoperator dimension, e.g. 4 for one qubit.

    Returns:
        Tuple[List[Tuple[str, str]], NDArray]: the labels, and the
            (read-only) projector of shape ``(len(labels), dim**2)``.
    """
    labels, rows = [], []
    for typ in _ERRORGEN_TYPES:
        for label, dual in elementary_errorgens_dual(dim, typ, 'PP').items():
            labels.append((typ, ','.join(label.basis_element_labels)))
            rows.append(np.conj(np.asarray(dual)).ravel())
    projector = np.array(rows)
    projector.flags.writeable = False
    return labels, projector


def _dense_instrument_member(
    model: ExplicitOpModel, instr: Any, p: str
) -> NDArray:
    """PTM of member ``p`` of instrument ``instr`` of ``model``."""
    return model.instruments[instr][p].to_dense()


def _instrument_half_diamond_norm(
    a: Instrument, b: Instrument, mx_basis: str
) -> float:
    """Half the diamond distance between two instruments.

    pyGSTi's ``instrument_diamonddist`` returns the full diamond
    distance; halving it puts instruments on the same scale as the
    gates' ``half_diamond_norm`` in ``GST.diamond_norm``.

    Args:
        a (Instrument): first instrument.
        b (Instrument): second instrument.
        mx_basis (str): basis of the instruments, e.g. 'pp'.

    Returns:
        float: half the diamond distance.
    """
    return 0.5 * instrument_diamonddist(a, b, mx_basis)


def _instrument_metric(
    model:             ExplicitOpModel,
    metric:            Callable,
    target_instrument: Instrument,
    instr:             Any
) -> float:
    """``metric(instrument, target_instrument, 'pp')`` for ``instr``.

    Args:
        model (ExplicitOpModel): model containing instrument ``instr``.
        metric (Callable): instrument metric, called as
            ``metric(a, b, 'pp')`` with pyGSTi Instruments.
        target_instrument (Instrument): target instrument.
        instr (Any): instrument label.

    Returns:
        float: metric value.
    """
    return metric(model.instruments[instr], target_instrument, 'pp')


def _refit_converged(
    refit:    ExplicitOpModel,
    estimate: ExplicitOpModel,
    dataset:  DataSet
) -> bool:
    """Whether a bootstrap refit reached the maximum of its likelihood.

    The original estimate is in the same model class as the refit, so
    it is a candidate solution for the refit's (bootstrap) dataset. A
    refit that explains its dataset worse than the estimate does has not
    found the maximum likelihood, i.e. its optimizer got stuck. pyGSTi's
    CPTPLND fit does this occasionally (e.g. returning an idle with
    infidelity 0.5), and a single such refit inflates the bootstrap
    error bars by orders of magnitude. In simulations, converged refits
    fit their data better than the estimate by about +7 to +24, and
    stuck ones worse by 9,000 or more.

    The models are compared with the multinomial log-likelihood (see
    ``_multinomial_logl``), not ``pygsti.tools.logl``: non-CP models
    such as 'full TP' can predict slightly negative probabilities for
    outcomes that were never observed, which ``pygsti.tools.logl``
    penalizes heavily, so it rejected about half of the converged
    'full TP' refits.

    Args:
        refit (ExplicitOpModel): model fit to ``dataset``.
        estimate (ExplicitOpModel): original GST estimate, of the same
            mode as ``refit``.
        dataset (DataSet): bootstrap dataset ``refit`` was fit to.

    Returns:
        bool: True unless the refit's log-likelihood on ``dataset`` is
            below the estimate's (beyond a small numerical tolerance).
    """
    logl_refit = _multinomial_logl(refit, dataset)
    logl_estimate = _multinomial_logl(estimate, dataset)
    tolerance = max(1.0, 1e-6 * abs(logl_estimate))
    return logl_refit >= logl_estimate - tolerance


def _multinomial_logl(model: ExplicitOpModel, dataset: DataSet) -> float:
    """Multinomial log-likelihood of a dataset under a model.

    ``sum(n * log(p))`` over the observed outcomes (``n > 0``) of every
    circuit, where ``p`` is the outcome probability predicted by
    ``model``, clipped below at 1e-12. Outcomes that were never
    observed do not contribute, so a model is not penalized for
    predicting a (slightly negative) probability for them.

    Example:
        >>> from pygsti.circuits import Circuit
        >>> ds = DataSet(outcome_labels=['0', '1'])
        >>> c = Circuit([], line_labels=(0,))
        >>> ds.add_count_dict(c, {'0': 90, '1': 10})
        >>> ds.done_adding_data()
        >>> from pygsti.modelpacks import smq1Q_XYI
        >>> noisy = smq1Q_XYI.target_model().depolarize(spam_noise=0.2)
        >>> round(_multinomial_logl(noisy, ds), 2)  # p('0') = 0.9
        -32.51

    Args:
        model (ExplicitOpModel): model.
        dataset (DataSet): dataset.

    Returns:
        float: log-likelihood.
    """
    circuits = list(dataset.keys())
    probs = model.sim.bulk_probs(circuits)
    logl = 0.0
    for circuit in circuits:
        for outcome, count in dataset[circuit].counts.items():
            if count > 0:
                logl += count * np.log(max(probs[circuit][outcome], 1e-12))
    return float(logl)


def _gauge_optimize_to_estimate(
    models:   Sequence[ExplicitOpModel],
    estimate: ExplicitOpModel,
    mode:     str
) -> Tuple[List[ExplicitOpModel], float]:
    """Gauge-optimize bootstrap models to the estimate they resample.

    Follows pyGSTi's ``drivers.gauge_optimize_models``: for each SPAM
    weight ``w`` in ``logspace(-4, 0, 13)``, every model is
    gauge-optimized to ``estimate`` (Frobenius metrics, ``item_weights=
    {'spam': w}``), and the weight that minimizes
    ``mean(std of SPAM params) * mean(std of gate params)`` across the
    models is kept. Unlike pyGSTi, the SPAM and gate parameters are found
    from the model's own labels (pyGSTi assumes the first 8 parameters
    are SPAM, which only holds for 1Q), and copies of the models are
    first converted to 'full TP' ('full' for the unconstrained 'full'
    mode), because gauge transformations of Lindbladian (CPTP) models can
    fail. The conversion keeps the dense operators, and hence every
    metric, unchanged.

    Args:
        models (Sequence[ExplicitOpModel]): bootstrap models (at least 2).
        estimate (ExplicitOpModel): gauge-optimized GST estimate.
        mode (str): GST mode of ``models`` and ``estimate``.

    Returns:
        Tuple[List[ExplicitOpModel], float]: the gauge-optimized models,
            and the SPAM weight used.
    """
    parameterization = 'full' if mode == 'full' else 'full TP'
    reference = estimate.copy()
    reference.set_all_parameterizations(parameterization)
    converted = []
    for model in models:
        model = model.copy()
        model.set_all_parameterizations(parameterization)
        converted.append(model)

    spam = np.zeros(reference.num_params, dtype=bool)
    for member in (*reference.preps.values(), *reference.povms.values()):
        spam[member.gpindices_as_array()] = True

    best = None
    for spam_weight in np.logspace(-4, 0, 13):
        gauged = [
            gaugeopt_to_target(
                model,
                reference,
                item_weights={'spam': spam_weight},
                gates_metric='frobenius',
                spam_metric='frobenius'
            )
            for model in converted
        ]
        std = np.std([m.to_vector() for m in gauged], axis=0, ddof=1)
        score = np.mean(std[spam]) * np.mean(std[~spam])
        if best is None or score < best[0]:
            best = (score, float(spam_weight), gauged)
    return best[2], best[1]


def _resample_dataset(
    dataset: DataSet,
    rng:     np.random.Generator,
    model:   ExplicitOpModel | None = None
) -> DataSet:
    """Bootstrap resample of a GST dataset.

    The counts of each circuit are redrawn from a multinomial with the
    same number of shots. The outcome probabilities are the observed
    frequencies (non-parametric bootstrap) or, if ``model`` is given, the
    probabilities predicted by ``model`` (parametric bootstrap).

    Example:
        >>> from pygsti.circuits import Circuit
        >>> ds = DataSet(outcome_labels=['0', '1'])
        >>> c0 = Circuit([], line_labels=(0,))
        >>> c1 = Circuit([('Gxpi2', 0)], line_labels=(0,))
        >>> ds.add_count_dict(c0, {'0': 100, '1': 0})
        >>> ds.add_count_dict(c1, {'0': 52, '1': 48})
        >>> ds.done_adding_data()
        >>> boot = _resample_dataset(ds, np.random.default_rng(0))
        >>> {str(k[0]): int(v) for k, v in boot[c0].counts.items()}
        {'0': 100, '1': 0}
        >>> int(boot[c1].total)
        100

    Args:
        dataset (DataSet): measured dataset.
        rng (np.random.Generator): random number generator.
        model (ExplicitOpModel | None, optional): model for a parametric
            bootstrap. Defaults to None (non-parametric).

    Returns:
        DataSet: resampled dataset with the same circuits and shots.
    """
    circuits = list(dataset.keys())
    probs = model.sim.bulk_probs(circuits) if model is not None else None
    resampled = DataSet(outcome_labels=dataset.outcome_labels)
    for circuit in circuits:
        row = dataset[circuit]
        p = probs[circuit] if probs is not None else row.fractions
        labels = list(p.keys())
        pvec = np.clip(np.array([p[lbl] for lbl in labels], float), 0, None)
        counts = rng.multinomial(int(round(row.total)), pvec / pvec.sum())
        resampled.add_count_dict(
            circuit, dict(zip(labels, counts.tolist(), strict=True))
        )
    resampled.done_adding_data()
    return resampled
