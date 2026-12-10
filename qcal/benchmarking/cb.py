"""Submodule for cycle benchmarking.

See:
https://www.nature.com/articles/s41467-019-13068-7
https://trueq.quantumbenchmark.com/guides/error_diagnostics/cb.html
https://trueq.quantumbenchmark.com/api/protocols.html#trueq.make_cb

NOTE: we do not use TYPE_CHECKING for trueq types because this might fail if
trueq is not installed when building docs.
"""
from __future__ import annotations

import itertools
import logging
from collections.abc import Iterable, Sequence
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from IPython.display import clear_output, display
from matplotlib.lines import Line2D
from plotly.colors import qualitative
from uncertainties import ufloat, unumpy
from uncertainties.umath import exp as uexp

from qcal.analysis.leakage import analyze_leakage
from qcal.benchmarking.utils import (
    PauliString,
    _check_gate_body_unions,
    _gate_bodies,
    _name_subsystems_by_gates,
    _pad_pauli,
    generate_n_qubit_pauli_measurement_groups,
    generate_random_n_qubit_paulis,
    sample_distinct_n_qubit_paulis,
)
from qcal.characterization.readout import RandomizedReadout
from qcal.circuit import Barrier, Circuit, CircuitSet, Cycle
from qcal.compilation.decompositions import decompose_cycle, pauli_to_cycle
from qcal.compilation.merge import merge_cycles
from qcal.compilation.pauli_conjugation import conjugate_pauli
from qcal.compilation.utils import composes_to_identity
from qcal.config import Config
from qcal.fitting.fit import FitExponential
from qcal.gates.single_qubit import Meas, basis_rotation, prep_rotation
from qcal.math.utils import round_to_order_error
from qcal.plotting.graphs import draw_qpu_heatmap
from qcal.plotting.utils import set_category_xticks
from qcal.qpu.qpu import QPU
from qcal.results import PerShotResults, Results
from qcal.settings import Settings
from qcal.utils import split_ufloat_columns

logger = logging.getLogger(__name__)


__all__ = ['CB', 'CB1', 'SC']


# Separates the Pauli and the MCM mask in the key of a decay that includes
# the MCM outcomes, e.g. 'IX:ZI' (see CB.pauli_decays)
_MASK_SEPARATOR = ':'


def compute_cycle_infidelity(
    f_D: ufloat, f_ref: ufloat, n_qubits: int
) -> ufloat:
    """Estimate the bare infidelity of an interleaved cycle.

    Divides out the average Pauli fidelity of the reference (empty)
    cycle from that of the interleaved (dressed) cycle, isolating the
    infidelity contributed by cycle_or_circuit itself from that of the
    random Pauli twirling gates.

    Args:
        f_D (ufloat): average Pauli fidelity of the interleaved
            (dressed) cycle.
        f_ref (ufloat): average Pauli fidelity of the reference (empty)
            cycle.
        n_qubits (int): number of qubits the cycle acts on.

    Returns:
        ufloat: estimated bare process infidelity of cycle_or_circuit.
    """
    d = 2 ** n_qubits
    return (d**2 - 1) / d**2 * (1 - f_D / f_ref)


def compute_cycle_infidelity1(
    circs_D: trueq.CircuitCollection, circs_ref: trueq.CircuitCollection  # noqa: F821 # type: ignore
) -> tuple:
    """Compute the infidelity of the interleaved Cycle.

    Args:
        circs_D (trueq.CircuitCollection): dressed circuits
        circs_ref (trueq.CircuitCollection): reference circuits

    Returns:
        tuple: (cycle infidelity, error)
    """
    n_qubits = len(circs_D.labels)
    d = 2**n_qubits
    fit_D = circs_D.fit(analyze_dim=2)[0].e_F
    fit_ref = circs_ref.fit(analyze_dim=2)[0].e_F
    F_D = 1 - ufloat(fit_D.val, fit_D.std)
    F_ref = 1 - ufloat(fit_ref.val, fit_ref.std)

    f_D = (d**2 * F_D - 1) / (d**2 - 1)
    f_ref = (d**2 * F_ref - 1) / (d**2 - 1)

    e_C = (d**2 - 1) / d**2 * (1 - f_D / f_ref)

    e_C_val, e_C_err = round_to_order_error(e_C.n, e_C.s)

    return (e_C_val, e_C_err)


def CB(
    qpu:                QPU,
    config:             Config,
    cycle_or_circuit:   Cycle | Circuit,
    circuit_depths:     Iterable[int],
    n_decays:           int = 20,
    n_randomizations:   int = 30,
    decompose_to_zxzxz: bool = False,
    include_ref_cycle:  bool = False,
    targeted_decays:    Sequence[str] | None = None,
    analyze_subsystems: bool | Sequence[int | Sequence[int]] = False,
    readout_correction: bool = False,
    **kwargs,
) -> QPU:
    """Cycle Benchmarking (CB) without mirror inversion.

    Estimates per-Pauli decay rates for a target cycle or circuit by twirling
    with random Pauli layers and measuring expectation-value decay vs depth.

    Protocol overview (depth d, Pauli decay string P):
      1. Sample n_decays random n-qubit Pauli strings; group by QWC measurement
         basis.
      2. For each Pauli P, depth d, and randomization index r:
           a. Build a preparation cycle that rotates |0...0> to the +1
           eigenstate of P:
                I, Z  →  identity (|0> is already the +1 eigenstate)
                X     →  Ry(π/2)
                Y     →  Rx(-π/2)
           b. Insert d instances of cycle_or_circuit, with a random Pauli
              twirl cycle before the first, between each adjacent pair,
              and after the last (d+1 twirls total).
           c. Apply the inverse preparation to rotate back to the Z basis.
           d. Measure all qubits in Z.
           e. Compute the expected eigenstate sign ±1 by propagating P through
              the Pauli twirl layers: each twirl Q_i flips the sign if P and Q_i
              anticommute (odd number of qubit-positions with distinct
              non-identity Paulis).
      3. Track per-circuit metadata in the CircuitSet: pauli, depth,
         randomization, sign.
      4. For analysis, group circuits by Pauli, depth, and sign, and then sum
         results, and fit <P>(d) = A * f_P^d to extract the per-Pauli fidelity
         f_P.

    Prerequisite: cycle_or_circuit composed depth times must equal the identity
    (up to global phase) for every depth in circuit_depths.

    Mid-circuit measurements (MCMs): if cycle_or_circuit contains MCMs, the
    decay Paulis are restricted to I/Z on the measured qubits. By default,
    the MCM outcomes are ignored, which makes CB blind to pure assignment
    (misclassification) errors of the MCMs. If the backend reports per-shot
    results for every circuit (circuit.per_shot_results, e.g. with
    keep_per_shot_results=True), the MCM outcomes are also used, following
    MCM cycle benchmarking (Hines & Proctor, arXiv:2406.09299): each final
    parity is additionally combined with the parity of the MCM outcomes of
    every nonzero subset (mask) of the measured qubits, and the process
    fidelity is the average over all (Pauli, mask) pairs. This captures the
    full error of the (randomly compiled) MCM layer, including assignment
    errors, and needs no extra circuits. It requires every circuit depth to
    be even, and the MCMs to be Z-basis measurements without feedforward,
    each measuring a qubit once per application of cycle_or_circuit, on
    qubits that no other (non-identity) gate in cycle_or_circuit acts on;
    otherwise the MCM outcomes are ignored with a warning. The decays that
    include the MCM outcomes are reported in pauli_decays and
    pauli_fidelities alongside the ordinary ones, keyed by '<Pauli>:<mask>'
    (e.g. 'IX:ZI'), and uses_mcm_outcomes reports whether they were used.

    Args:
        qpu (QPU): custom QPU object.
        config (Config): qcal Config object.
        cycle_or_circuit (Cycle | Circuit): the cycle or sub-circuit to
            benchmark.
        circuit_depths (Iterable[int]): positive numbers of interleaved
            cycle_or_circuit instances per circuit, e.g. [1, 2, 4, 8, 16].
        n_decays (int): number of randomly sampled Pauli decay strings.
            Defaults to 20. Warning: values below min(20, 4^n - 1) may bias
            the process fidelity estimate.
        n_randomizations (int): number of random Pauli twirl instances per
            (Pauli, depth) pair. Defaults to 30.
        decompose_to_zxzxz (bool): whether to decompose all single-qubit gates
            to ZXZXZ decomposition. Defaults to False. Setting to True can be
            useful when implementing CB using hardware-efficient randomization.
        include_ref_cycle (bool): whether to additionally benchmark the
            empty (all-identity) cycle on the same qubits. Defaults to
            False. The reference circuits are identical to the
            interleaved ones except that cycle_or_circuit is never
            inserted, so they measure the decay due to the random Pauli
            twirls alone. When True, self._e_F reports the estimated
            bare infidelity of cycle_or_circuit (the interleaved decay
            with the reference decay divided out); when False, self._e_F
            reports the dressed infidelity, as before.
        targeted_decays (Sequence[str] | None): an explicit set of Pauli
            decay strings to prepare and measure, e.g. ['XII', 'ZZY'],
            ordered by cycle_or_circuit.qubits. Defaults to None. If given,
            this is used instead of randomly sampling n_decays Pauli decay
            strings, and each string must have length equal to the number
            of qubits in cycle_or_circuit.
        analyze_subsystems (bool | Sequence[int | Sequence[int]]):
            whether to additionally compute a marginal process
            infidelity for each individual gate body (subsystem) in
            cycle_or_circuit, e.g. each disjoint CZ pair in a
            multi-qubit CZ cycle. Defaults to False. Requires
            cycle_or_circuit to be a Cycle (not a multi-cycle Circuit);
            True additionally requires at least two gates. Instead of
            True, a list of custom subsystems can be given, e.g.
            [(0, 1, 2, 3), (4, 5)] to analyze two CZ pairs jointly
            (a single qubit can be given as an int). Each must be a
            union of whole gate bodies, since a subsystem that cuts a
            multi-qubit gate has no well-defined marginal decay. One
            that spans several gates is named 'Subcycle' in the
            summary table and plots. Besides
            the whole cycle, which is always analyzed, only the listed
            subsystems are analyzed, so include individual gate bodies
            in the list to analyze them too. Custom subsystems
            can also be added after the run, with add_subsystems, which
            re-analyzes the existing data. When analyzing
            subsystems, every sampled decay
            Pauli is marginalized and refit per subsystem: e.g. a decay
            of 'IXYZ' on two disjoint pairs contributes an 'IX'
            measurement of the first pair and a 'YZ' measurement of the
            second, regardless of what the other pair's substring is,
            since the cycle's gates act on disjoint qubits (no new
            circuits are generated for this). Data sharing the same
            local substring on a subsystem, from otherwise-different
            decay strings, is pooled together and refit, kept separate
            from the whole-cycle Pauli fidelities (mixing them would
            bias the whole-cycle average toward the higher-fidelity
            low-weight patterns marginalization manufactures). Results
            are available via self.subsystem_infidelities (bare if
            include_ref_cycle, else dressed, mirroring
            process_infidelity) and self.subsystem_summary (the full
            per-subsystem dressed/reference/bare breakdown). Caveat: a
            marginal fit cannot see errors correlated across subsystems
            (e.g. crosstalk between two CZ pairs); it only reports each
            subsystem's own local Pauli error rate, the same limitation
            as marginal RB/GST.
        readout_correction (bool): whether to correct the measured
            expectation values for readout error. Defaults to False.
            When True, run() first runs a RandomizedReadout experiment
            on all qubits in cycle_or_circuit (with the same QPU
            kwargs, but with max(1024, n_shots) shots), and analyze()
            then divides every signed EV by the
            all-zero-state parity <Z...Z> of that experiment,
            marginalized onto the qubits with support in the Pauli
            decay (or local subsystem pattern) being fit. Under
            randomized readout the readout error is a stochastic
            bit-flip channel, which rescales each Z-type parity by
            exactly that factor, so the corrected decays start near 1.
            This requires the CB circuits themselves to be measured
            with randomized readout, e.g. by passing
            randomized_readout=True to a backend that supports it.
            Note: since the fit amplitude A is a free parameter, this
            rescales A but leaves the fitted Pauli fidelities
            unchanged.

    Returns:
        QPU: CB instance.
    """

    return _cb_class(qpu)(
        config=config,
        cycle_or_circuit=cycle_or_circuit,
        circuit_depths=circuit_depths,
        n_decays=n_decays,
        n_randomizations=n_randomizations,
        decompose_to_zxzxz=decompose_to_zxzxz,
        include_ref_cycle=include_ref_cycle,
        targeted_decays=targeted_decays,
        analyze_subsystems=analyze_subsystems,
        readout_correction=readout_correction,
        **kwargs,
    )


def CB1(
    qpu:                  QPU,
    config:               Config,
    cycle:                dict | trueq.Cycle,  # noqa: F821 # type: ignore
    circuit_depths:       Iterable[int],
    tq_config:            str | trueq.Config | None = None,  # noqa: F821 # type: ignore
    n_circuits:           int = 30,
    n_decays:             int = 20,
    targeted_errors:      Iterable[str] | trueq.math.Weyls | None = None,  # noqa: F821 # type: ignore
    twirl:                str | trueq.Twirl = "P",  # noqa: F821 # type: ignore
    propogate_correction: bool = False,
    compiled_pauli:       bool = True,
    include_ref_cycle:    bool = False,
    include_rcal:         bool = False,
    **kwargs,
) -> QPU:
    """Cycle Benchmarking.

    This is a True-Q protocol and requires a valid True-Q license.

    Args:
        qpu (QPU): custom QPU object.
        config (Config): qcal Config object.
        cycle (dict, trueq.Cycle): cycle (or subcircuit) to benchmark.
        circuit_depths (Iterable[int]): a list of positive integers specifying
            how many interleaved cycles of the target cycle and
            random Pauli operators to generate, for example, [4, 16, 64].
        tq_config (str | trueq.Config | None, optional): True-Q config yaml file
            or config object. Defaults to None.
        n_circuits (int, optional): the number of circuits for each circuit
            depth. Defaults to 30.
        n_decays (int, optional): an integer specifying the total number of
            randomly  chosen Pauli decay strings used to measure the process
            infidelity or the probability of each error. Defaults to 20.
            Warning: Setting this value lower than min(20, 4 ** n_qubits - 1)
            may result in a biased estimate of the process fidelity, and
            setting this value lower than min(40, 4 ** n_qubits - 1) may result
            in a biased estimate of the probability for non-identity errors.
        targeted_errors (Iterable[str] | trueq.math.Weyls | None, optional): A
            True-Q Weyls instance, where each row specifies an error to measure.
            Defaults to None. The identity Pauli will always be added to the
            list of errors (or be the sole target if None is the argument),
            which corresponds to measuring the process fidelity of the cycle.
            For convenience, a list of strings can be given, e.g. ["XII",
            "ZZY"], which will be used to instantiate a Weyls object.
        twirl (str | trueq.Twirl, optional): The Twirl to use in this protocol.
            Defaults to 'P'. You can also specify a twirling group that will be
            used to automatically instantiate a twirl based on the labels in
            the given cycles.
        propagate_correction (bool, optional): whether to propagate correction
            gates to the end of the circuit or compile them into neighbouring
            cycles. Defaults to False. Warning: this can result in arbitrary
            multi-qubit gates at the end of the circuit!
        compiled_pauli (bool, optional): whether or not to compile a random
            Pauli gate for each qubit in the cycle preceding a measurement
            operation. Defaults to True.
        include_ref_cycle (bool, optional): whether to benchmark the reference
            cycle for the qubits in the target cycle. Defaults to False. This
            is useful when one wants to benchmark the process fidelity of the
            interleaved cycle, as opposed to the dressed cycle.
        include_rcal (bool, optional): whether to measure RCAL circuits in the
            same circuit collection as the SRB circuit. Defaults to False. If
            True, readout correction will be apply to the fit results
            automatically.

    Returns:
        QPU: CB instance.
    """

    class CB(qpu):
        """True-Q CB protocol."""

        def __init__(
            self,
            config:               Config,
            cycle:                dict | trueq.Cycle,  # noqa: F821 # type: ignore
            circuit_depths:       Iterable[int],
            tq_config:            str | trueq.Config = None,  # noqa: F821 # type: ignore
            n_circuits:           int = 30,
            n_decays:             int = 20,
            targeted_errors:      Iterable[str] | trueq.math.Weyls | None = None,  # noqa: F821 # type: ignore
            twirl:                str | trueq.Twirl = "P",  # noqa: F821 # type: ignore
            propogate_correction: bool = False,
            compiled_pauli:       bool = True,
            include_ref_cycle:    bool = False,
            include_rcal:         bool = False,
            **kwargs,
        ) -> None:
            from qcal.interface.trueq.compiler import TrueqCompiler
            from qcal.interface.trueq.transpiler import TrueqTranspiler

            try:
                import trueq as tq
                logger.info(f" True-Q version: {tq.__version__}")
            except ImportError:
                logger.warning(" Unable to import trueq!")

            self._cycle = cycle
            self._circuit_depths = circuit_depths
            self._n_circuits = n_circuits
            self._n_decays = n_decays
            self._targeted_errors = targeted_errors
            self._twirl = twirl
            self._propagate_correction = propogate_correction
            self._compiled_pauli = compiled_pauli
            self._include_ref_cycle = include_ref_cycle
            self._include_rcal = include_rcal

            compiler = kwargs.get(
                "compiler", TrueqCompiler(
                    config if tq_config is None else tq_config
                )
            )
            kwargs.pop("compiler", None)

            transpiler = kwargs.get("transpiler", TrueqTranspiler())
            kwargs.pop("transpiler", None)

            qpu.__init__(
                self, config=config, compiler=compiler, transpiler=transpiler,
                **kwargs
            )

        def generate_circuits(self):
            """Generate all True-Q CB circuits."""
            logger.info(" Generating circuits from True-Q...")
            import trueq as tq

            self._circuits = tq.make_cb(
                cycles=self._cycle,
                n_random_cycles=self._circuit_depths,
                n_circuits=self._n_circuits,
                n_decays=self._n_decays,
                targeted_errors=self._targeted_errors,
                twirl=self._twirl,
                propagate_correction=self._propagate_correction,
                compiled_pauli=self._compiled_pauli,
            )

            if self._include_ref_cycle:
                self._circuits += tq.make_cb(
                    cycles=tq.Cycle({}),
                    n_random_cycles=self._circuit_depths,
                    n_circuits=self._n_circuits,
                    n_decays=self._n_decays,
                    targeted_errors=self._targeted_errors,
                    twirl=self._twirl,
                    compiled_pauli=self._compiled_pauli,
                )

            if self._include_rcal:
                self._circuits += tq.make_rcal(self._circuits.labels)

            self._circuits.shuffle()

        def analyze(self):
            """Analyze the CB results."""
            logger.info(" Analyzing the results...")
            import trueq as tq

            print("")
            if self._include_ref_cycle:
                cycle_subset = self._circuits.subset(cycles=[(tq.Cycle({}),)])
                ref_subset = self._circuits.subset(
                    cycles=[
                        (self._cycle,)
                        if isinstance(self._cycle, tq.Cycle)
                        else (tq.Cycle(self._cycle),)
                    ]
                )
                try:
                    print(cycle_subset.fit(analyze_dim=2))
                    print(ref_subset.fit(analyze_dim=2))
                    e_C, err = compute_cycle_infidelity1(
                        cycle_subset, ref_subset
                    )
                    print(
                        f"Bare cycle infidelity: e_C = {e_C} ({err})\n"
                    )
                except Exception:
                    logger.warning(" Unable to fit the estimate collection!")

            else:
                try:
                    print(self._circuits.fit(analyze_dim=2))
                except Exception:
                    logger.warning(" Unable to fit the estimate collection!")

        def save(self):
            """Save all circuits and data."""
            clear_output(wait=True)
            self._data_manager._exp_id += (
                f"_CB1{''.join('Q' + str(q) for q in self._circuits.labels)}"
            )
            if Settings.save_data:
                qpu.save(self)

        def plot(self) -> None:
            """Plot the CB fit results."""
            # Plot the raw curves
            ncols = 2 if self._include_ref_cycle else 1
            figsize = (6 * ncols, 5)
            fig, axes = plt.subplots(
                1, ncols, figsize=figsize, layout="constrained"
            )
            self._circuits.plot.raw(axes=axes)
            for i in range(ncols):
                if ncols == 1:
                    ax = axes
                elif ncols == 2:
                    ax = axes[i]
                ax.set_title(ax.get_title(), fontsize=20)
                ax.xaxis.get_label().set_fontsize(15)
                ax.yaxis.get_label().set_fontsize(15)
                ax.tick_params(axis="both", which="major", labelsize=12)
                handles, labels = ax.get_legend_handles_labels()
                ax.legend(handles[:5], labels[:5], fontsize=12)
                # ax.legend(prop=dict(size=12))
                ax.grid(True)

            fig.set_tight_layout(True)
            if Settings.save_data:
                fig.savefig(
                    self._data_manager._save_path + "CB_decays.png", dpi=300
                )
            plt.show()

            # Plot the CB infidelities
            nrows = 2 if self._include_ref_cycle else 1
            figsize = (8, 5 * nrows)
            fig, axes = plt.subplots(
                nrows, 1, figsize=figsize, layout="constrained"
            )
            self._circuits.plot.compare_pauli_infidelities(axes=axes)
            for i in range(nrows):
                if nrows == 1:
                    ax = axes
                elif nrows == 2:
                    ax = axes[i]
                ax.set_title(ax.get_title(), fontsize=18)
                ax.xaxis.get_label().set_fontsize(15)
                ax.yaxis.get_label().set_fontsize(15)
                ax.tick_params(axis="both", which="major", labelsize=12)
                ax.legend(prop={"size": 12})
                ax.grid(True)

            fig.set_tight_layout(True)
            if Settings.save_data:
                fig.savefig(
                    self._data_manager._save_path + "CB_infidelities.png",
                    dpi=600
                )
                fig.savefig(
                    self._data_manager._save_path + "CB_infidelities.pdf"
                )
                fig.savefig(
                    self._data_manager._save_path + "CB_infidelities.svg"
                )
            plt.show()

            if any(res.dim == 3 for res in self._circuits.results):
                analyze_leakage(
                    self._circuits, filename=self._data_manager._save_path
                )

        def final(self) -> None:
            """Final benchmarking method."""
            print(f"\nRuntime: {repr(self._runtime)[8:]}\n")

        def run(self):
            """Run all experimental methods and analyze results."""
            self.generate_circuits()
            qpu.run(self, self._circuits, auto_save=False)
            self.save()
            self.analyze()
            self.plot()
            self.final()

    return CB(
        qpu=qpu,
        config=config,
        cycle=cycle,
        circuit_depths=circuit_depths,
        tq_config=tq_config,
        n_circuits=n_circuits,
        n_decays=n_decays,
        targeted_errors=targeted_errors,
        twirl=twirl,
        propogate_correction=propogate_correction,
        compiled_pauli=compiled_pauli,
        include_ref_cycle=include_ref_cycle,
        include_rcal=include_rcal,
        **kwargs,
    )


def SC(
    qpu:                  QPU,
    config:               Config,
    cycle:                dict | trueq.Cycle,  # noqa: F821 # type: ignore
    circuit_depths:       Iterable[int],
    tq_config:            str | trueq.Config = None,  # noqa: F821 # type: ignore
    n_circuits:           int = 30,
    pauli_decays:         Iterable[str] | trueq.math.Weyls | None = None,  # noqa: F821 # type: ignore
    twirl:                str | trueq.Twirl = "P",  # noqa: F821 # type: ignore
    propogate_correction: bool = False,
    compiled_pauli:       bool = True,
    include_rcal:         bool = False,
    **kwargs,
) -> QPU:
    """Stochastic Calibration.

    SC is nearly identical to CB. The only difference is that in SC measurement
    bases (specified as eigenbases of Pauli operators) are explicitly chosen
    rather than randomly sampled. The measurement bases to be characterized
    should be selected so that they anticommute with some error(s) which are of
    concern so that the error(s) contribute(s) to the element of the process
    matrix corresponding to the Pauli decay.

    This is a True-Q protocol and requires a valid True-Q license.

    Args:
        qpu (QPU): custom QPU object.
        config (Config): qcal Config object.
        cycle (dict, trueq.Cycle): cycle (or subcircuit) to benchmark.
        circuit_depths (Iterable[int]): iterable of positive integers
            specifying how many interleaved cycles of the target cycle and
            random Pauli operators to generate, for example, [4, 16, 64].
        tq_config (str | trueq.Config, optional): True-Q config yaml file or
            config object. Defaults to None.
        n_circuits (int, optional): the number of circuits for each circuit
            depth. Defaults to 30.
        pauli_decays (Iterable[str] | trueq.math.Weyls | None, optional): A
            True-Q Weyls instance, where the rows specify which elements of the
            diagonalized error channel should be estimated. These should be
            chosen to anticommute with the Hamiltonian terms of a known noise
            source to be optimized. As a convenience, a list of strings can be
            given, e.g. ["XII", "ZZY"], which will be used to instantiate a
            Weyls object.
        twirl (str | trueq.Twirl, optional): The Twirl to use in this protocol.
            Defaults to 'P'. You can also specify a twirling group that will be
            used to automatically instantiate a twirl based on the labels in
            the given cycles.
        propagate_correction (bool, optional): whether to propagate correction
            gates to the end of the circuit or compile them into neighbouring
            cycles. Defaults to False. Warning: this can result in arbitrary
            multi-qubit gates at the end of the circuit!
        compiled_pauli (bool, optional): whether or not to compile a random
            Pauli gate for each qubit in the cycle preceding a measurement
            operation. Defaults to True.
        include_rcal (bool, optional): whether to measure RCAL circuits in the
            same circuit collection as the SRB circuit. Defaults to False. If
            True, readout correction will be apply to the fit results
            automatically.

    Returns:
        QPU: SC instance.
    """

    class SC(qpu):
        """True-Q SC protocol."""

        def __init__(
            self,
            config:               Config,
            cycle:                dict | trueq.Cycle,  # noqa: F821 # type: ignore
            circuit_depths:       Iterable[int],
            tq_config:            str | trueq.Config = None,  # noqa: F821 # type: ignore
            n_circuits:           int = 30,
            pauli_decays:         Iterable[str] | trueq.math.Weyls | None = None,  # noqa: F821 # type: ignore
            twirl:                str | trueq.Twirl = "P",  # noqa: F821 # type: ignore
            propogate_correction: bool = False,
            compiled_pauli:       bool = True,
            include_rcal:         bool = False,
            **kwargs,
        ) -> None:
            from qcal.interface.trueq.compiler import TrueqCompiler
            from qcal.interface.trueq.transpiler import TrueqTranspiler

            try:
                import trueq as tq
                logger.info(f" True-Q version: {tq.__version__}")
            except ImportError:
                logger.warning(" Unable to import trueq!")

            self._cycle = cycle
            self._circuit_depths = circuit_depths
            self._n_circuits = n_circuits
            self._pauli_decays = pauli_decays
            self._twirl = twirl
            self._propagate_correction = propogate_correction
            self._compiled_pauli = compiled_pauli
            self._include_rcal = include_rcal

            compiler = kwargs.get(
                "compiler", TrueqCompiler(
                    config if tq_config is None else tq_config
                )
            )
            kwargs.pop("compiler", None)

            transpiler = kwargs.get("transpiler", TrueqTranspiler())
            kwargs.pop("transpiler", None)

            qpu.__init__(
                self, config=config, compiler=compiler, transpiler=transpiler,
                **kwargs
            )

        def generate_circuits(self):
            """Generate all True-Q SC circuits."""
            logger.info(" Generating circuits from True-Q...")
            import trueq as tq

            self._circuits = tq.make_sc(
                cycles=self._cycle,
                n_random_cycles=self._circuit_depths,
                n_circuits=self._n_circuits,
                pauli_decays=self._pauli_decays,
                twirl=self._twirl,
                propagate_correction=self._propagate_correction,
                compiled_pauli=self._compiled_pauli,
            )

            if self._include_rcal:
                self._circuits += tq.make_rcal(self._circuits.labels)

            self._circuits.shuffle()

        def analyze(self):
            """Analyze the SC results."""
            logger.info(" Analyzing the results...")

            try:
                print(self._circuits.fit(analyze_dim=2))
            except Exception:
                logger.warning(" Unable to fit the estimate collection!")

        def save(self):
            """Save all circuits and data."""
            clear_output(wait=True)
            self._data_manager._exp_id += (
                f"_SC{''.join('Q' + str(q) for q in self._circuits.labels)}"
            )
            if Settings.save_data:
                qpu.save(self)

        def plot(self) -> None:
            """Plot the SC fit results."""
            # Plot the raw curves
            ncols = 1
            figsize = (6 * ncols, 5)
            fig, axes = plt.subplots(
                1, ncols, figsize=figsize, layout="constrained"
            )
            self._circuits.plot.raw(axes=axes)
            for i in range(ncols):
                if ncols == 1:
                    ax = axes
                elif ncols == 2:
                    ax = axes[i]
                ax.set_title(ax.get_title(), fontsize=20)
                ax.xaxis.get_label().set_fontsize(15)
                ax.yaxis.get_label().set_fontsize(15)
                ax.tick_params(axis="both", which="major", labelsize=12)
                handles, labels = ax.get_legend_handles_labels()
                ax.legend(handles[:5], labels[:5], fontsize=12)
                # ax.legend(prop=dict(size=12))
                ax.grid(True)

            fig.set_tight_layout(True)
            if Settings.save_data:
                fig.savefig(
                    self._data_manager._save_path + "SC_decays.png", dpi=300
                )
            plt.show()

            # Plot the SC infidelities
            nrows = 1
            figsize = (8, 5 * nrows)
            fig, axes = plt.subplots(
                nrows, 1, figsize=figsize, layout="constrained"
            )
            self._circuits.plot.compare_pauli_infidelities(axes=axes)
            for i in range(nrows):
                if nrows == 1:
                    ax = axes
                elif nrows == 2:
                    ax = axes[i]
                ax.set_title(ax.get_title(), fontsize=18)
                ax.xaxis.get_label().set_fontsize(15)
                ax.yaxis.get_label().set_fontsize(15)
                ax.tick_params(axis="both", which="major", labelsize=12)
                ax.legend(prop={"size": 12})
                ax.grid(True)

            fig.set_tight_layout(True)
            if Settings.save_data:
                fig.savefig(
                    self._data_manager._save_path + "SC_infidelities.png",
                    dpi=600
                )
                fig.savefig(
                    self._data_manager._save_path + "SC_infidelities.pdf"
                )
                fig.savefig(
                    self._data_manager._save_path + "SC_infidelities.svg"
                )
            plt.show()

            if any(res.dim == 3 for res in self._circuits.results):
                analyze_leakage(
                    self._circuits, filename=self._data_manager._save_path
                )

        def final(self) -> None:
            """Final benchmarking method."""
            print(f"\nRuntime: {repr(self._runtime)[8:]}\n")

        def run(self):
            """Run all experimental methods and analyze results."""
            self.generate_circuits()
            qpu.run(self, self._circuits, auto_save=False)
            self.save()
            self.analyze()
            self.plot()
            self.final()

    return SC(
        qpu=qpu,
        config=config,
        cycle=cycle,
        circuit_depths=circuit_depths,
        tq_config=tq_config,
        n_circuits=n_circuits,
        pauli_decays=pauli_decays,
        twirl=twirl,
        propogate_correction=propogate_correction,
        compiled_pauli=compiled_pauli,
        include_rcal=include_rcal,
        **kwargs,
    )


def _mean_sem(evs: list[float], n_shots: int) -> ufloat:
    """Mean ± SEM of a list of signed expectation values.

    The SEM is the spread of evs across randomizations. If they are
    all identical, e.g. when a Pauli acts only on noiseless gates and
    every randomization measures exactly 1, the spread is 0, which
    would leave the decay fit without an uncertainty; the shot-noise
    SEM of their mean (see _shot_noise_sem) is used instead.

    Example:
        >>> m = _mean_sem([0.2, 0.4], n_shots=1000)
        >>> round(m.n, 3), round(m.s, 3)  # spread across randomizations
        (0.3, 0.1)
        >>> m = _mean_sem([1.0, 1.0], n_shots=1000)
        >>> m.n, round(m.s, 6)  # no spread: shot-noise SEM of 2000 shots
        (1.0, 0.000999)

    Args:
        evs (list[float]): signed expectation values from repeated
            randomizations of the same (Pauli, depth) pair.
        n_shots (int): number of shots behind each value.

    Returns:
        ufloat: ufloat(nan, nan) if evs is empty; ufloat(mean, nan) if
            there is exactly one value, since its spread across
            randomizations is unknown; otherwise ufloat(mean, SEM).
    """
    if not evs:
        return ufloat(np.nan, np.nan)
    mean = float(np.mean(evs))
    if len(evs) == 1:
        return ufloat(mean, np.nan)
    sem = float(np.std(evs, ddof=1)) / np.sqrt(len(evs))
    if sem == 0:
        sem = _shot_noise_sem(mean, n_shots * len(evs))
    return ufloat(mean, sem)


def _shot_noise_sem(ev: float, n_shots: int) -> float:
    """Shot-noise SEM of a parity expectation value.

    Each shot gives a parity of +1 or -1, so the mean of n_shots of
    them has variance (1 - ev^2) / n_shots. That is 0 at ev = ±1,
    so the probability of +1 is estimated with one pseudo-count added
    to each outcome (Laplace's rule of succession), which keeps it
    strictly between 0 and 1::

        p = (n_plus + 1) / (n_shots + 2),  n_plus = (1 + ev) / 2 * n_shots
        SEM = sqrt(4 p (1 - p) / n_shots)

    Example:
        >>> round(_shot_noise_sem(0.0, 1000), 4)  # sqrt(1 / 1000)
        0.0316
        >>> round(_shot_noise_sem(1.0, 1000), 6)  # ~2 / n_shots, not 0
        0.001997

    Args:
        ev (float): the expectation value; values outside [-1, 1]
            (e.g. after readout correction) are clipped.
        n_shots (int): number of shots behind ev.

    Returns:
        float: the SEM.
    """
    n_plus = (1 + np.clip(ev, -1, 1)) / 2 * n_shots
    p = (n_plus + 1) / (n_shots + 2)
    return float(np.sqrt(4 * p * (1 - p) / n_shots))


def _decay_array(
    circuit_depths: Sequence[int],
    evs_by_depth:   dict[int, list[float]],
    n_shots:        int,
) -> np.ndarray:
    """Build a per-depth decay array of ufloats (mean ± SEM).

    Args:
        circuit_depths (Sequence[int]): depths, in output order.
        evs_by_depth (dict[int, list[float]]): depth to list of signed
            EVs from repeated randomizations; a missing depth is
            treated as having no data.
        n_shots (int): number of shots behind each EV (see _mean_sem).

    Returns:
        np.ndarray: 1D array of ufloats, one per entry of
            circuit_depths, in the same order.
    """
    return np.array([
        _mean_sem(evs_by_depth.get(depth, []), n_shots)
        for depth in circuit_depths
    ])


def _fit_decay_curve(
    depths:     np.ndarray,
    decay:      np.ndarray,
    label:      str,
    experiment: str,
) -> tuple[FitExponential | None, ufloat | None]:
    """Fit EV(d) = A * f^d (offset fixed to 0) to a decay curve.

    Args:
        depths (np.ndarray): circuit depths (float array).
        decay (np.ndarray): ufloat array of EV(d), same length/order as
            depths; NaN entries are dropped before fitting.
        label (str): human-readable identifier for warning messages,
            e.g. "Pauli XYI" or "subsystem (1, 2) pattern 'IXII'".
        experiment (str): experiment name, for warning messages.

    Returns:
        tuple[FitExponential | None, ufloat | None]: (fit, fidelity) on
            success, where fidelity = exp(-b); (None, None) if there
            wasn't enough valid data, the fit failed, or its
            uncertainty couldn't be estimated (a warning is logged for
            whichever case applies).
    """
    evs_arr = unumpy.nominal_values(decay)
    sems = unumpy.std_devs(decay)
    valid = ~np.isnan(evs_arr)
    if valid.sum() < 2:
        logger.warning(f" Not enough data for {label} ({experiment}).")
        return None, None

    fit = FitExponential()
    params = fit.model.make_params(a=1.0, b=0.01, c=0)
    params['c'].vary = False
    # Weight each depth by 1/SEM and take the parameter uncertainty
    # directly from the SEMs (scale_covar=False), rather than from the
    # residual scatter about the fit, which is meaningless with few
    # depths (exactly zero with two). Without a usable SEM at every
    # depth (e.g. a single randomization), fall back to an unweighted
    # fit with residual-scaled uncertainties.
    valid_sems = sems[valid]
    weighted = bool(
        np.all(np.isfinite(valid_sems)) and np.all(valid_sems > 0)
    )
    if weighted:
        fit.fit(
            depths[valid], evs_arr[valid], params=params,
            weights=1 / valid_sems, scale_covar=False,
        )
    else:
        logger.warning(
            f" Missing SEM for {label} ({experiment}); fitting "
            "unweighted, so the fidelity uncertainty is estimated "
            "from the fit residuals and may be unreliable."
        )
        fit.fit(depths[valid], evs_arr[valid], params=params)
    if not fit.fit_success:
        logger.warning(f" Fit failed for {label} ({experiment}).")
        return None, None

    b = fit.fit_params['b']
    b_stderr = b.stderr
    if b_stderr is None and weighted:
        # lmfit gives up on the error bars when the fit is exact (zero
        # residuals, e.g. a noiseless decay of exactly 1 at every
        # depth), although the weighted covariance is well defined.
        b_stderr = _weighted_exponential_b_stderr(
            depths[valid], fit.fit_params['a'].value, b.value, valid_sems
        )
    if b_stderr is None:
        logger.warning(
            f" Unable to estimate fit uncertainty for {label} "
            f"({experiment})."
        )
        return None, None

    return fit, uexp(-ufloat(b.value, b_stderr))


def _weighted_exponential_b_stderr(
    depths: np.ndarray,
    a:      float,
    b:      float,
    sems:   np.ndarray,
) -> float:
    """Standard error of b in a weighted fit of EV(d) = a * exp(-b d).

    The parameter covariance of a least-squares fit weighted by 1/SEM,
    without rescaling by the residuals (lmfit's scale_covar=False), is
    (J^T J)^-1, where J is the Jacobian of the model with respect to
    (a, b), divided row-wise by the SEMs. This depends only on the
    fitted parameters and the SEMs, not on the residuals, so it is
    defined even for an exact fit::

        J[i] = [exp(-b d_i), -a d_i exp(-b d_i)] / SEM_i

    Example:
        >>> depths = np.array([2.0, 4.0, 8.0])
        >>> sems = np.full(3, 0.01)
        >>> round(_weighted_exponential_b_stderr(depths, 1.0, 0.0, sems), 5)
        0.00231

    Args:
        depths (np.ndarray): circuit depths fit.
        a (float): fitted amplitude.
        b (float): fitted decay constant.
        sems (np.ndarray): SEM of the EV at each depth.

    Returns:
        float: the standard error of b.
    """
    decay = np.exp(-b * depths)
    jacobian = np.column_stack([decay, -a * depths * decay]) / sems[:, None]
    covariance = np.linalg.inv(jacobian.T @ jacobian)
    return float(np.sqrt(covariance[1, 1]))


def _polarization_and_infidelity(
    fidelities: list[ufloat],
    n_qubits:   int,
) -> tuple[ufloat, ufloat]:
    """Average a list of Pauli fidelities into a polarization, and
    convert that to a process infidelity.

    Args:
        fidelities (list[ufloat]): per-Pauli fidelities to average.
        n_qubits (int): number of qubits the average is over.

    Returns:
        tuple[ufloat, ufloat]: (polarization, process infidelity),
            where e_F = (d^2 - 1) / d^2 * (1 - polarization) and
            d = 2**n_qubits.
    """
    polarization = sum(fidelities) / len(fidelities)
    d = 2 ** n_qubits
    e_F = (d**2 - 1) / d**2 * (1 - polarization)
    return polarization, e_F


def _propagate_sign(
    decay_pauli:      PauliString,
    twirl_paulis:     list[PauliString],
    cycle_or_circuit: Cycle | Circuit,
    depth:            int,
) -> int:
    """Determine the ±1 eigenstate sign after ideal evolution.

    In the Heisenberg picture, the measurement observable S is propagated
    backward through the circuit. Each application of the cycle G
    transforms S → G†SG, so twirl layer i (0-indexed; i = 0 is the
    leading twirl, before the first cycle application) sees the effective
    Pauli (G†)^(depth - i) S G^(depth - i).

    Since G is Clifford, it permutes the Pauli strings, so S lies on a
    finite orbit S, G(S), G²(S), ... (with G(S) = GSG†) of some period p,
    and G† steps backward along it. The effective Pauli at twirl i is
    therefore orbit[(i - depth) % p]. Conjugation signs are not tracked:
    since G^depth ∝ I, they multiply to +1 over the whole circuit.

    The sign flips whenever the effective Pauli and the twirl anticommute
    (odd number of qubit positions where both are non-identity and differ).

    Args:
        decay_pauli (PauliString): the Pauli decay string, ordered by
            `cycle_or_circuit.qubits`, e.g. ('X', 'Z', 'I').
        twirl_paulis (list[PauliString]): all d+1 Pauli twirl layers.
        cycle_or_circuit (Cycle | Circuit): the benchmarked cycle or
            circuit.
        depth (int): number of cycle applications d.

    Returns:
        int: +1 or -1.
    """
    orbit = _pauli_orbit(tuple(decay_pauli), cycle_or_circuit)
    period = len(orbit)

    sign = 1
    for i, twirl in enumerate(twirl_paulis):
        effective = orbit[(i - depth) % period]
        n_anticommuting = sum(
            1
            for p, q in zip(effective, twirl, strict=True)
            if p != 'I' and q != 'I' and p != q
        )
        if n_anticommuting % 2 == 1:
            sign *= -1
    return sign


@lru_cache(maxsize=None)
def _pauli_orbit(
    decay_pauli:      PauliString,
    cycle_or_circuit: Cycle | Circuit,
) -> tuple[PauliString, ...]:
    """Orbit of a Pauli string under conjugation by a Clifford.

    Cached, since the orbit depends only on the Pauli and the cycle, but
    is needed for every depth, randomization, and subsystem.

    Args:
        decay_pauli (PauliString): the starting Pauli string, ordered by
            `cycle_or_circuit.qubits`.
        cycle_or_circuit (Cycle | Circuit): the Clifford cycle or circuit.

    Returns:
        tuple[PauliString, ...]: S, G(S), G²(S), ... up to (excluding) the
            return to S, where G(S) = GSG†.
    """
    orbit = [decay_pauli]
    while True:
        next_pauli, _ = conjugate_pauli(orbit[-1], cycle_or_circuit)
        if next_pauli == decay_pauli:
            break
        orbit.append(next_pauli)
    return tuple(orbit)


def _decay_label(
    pauli: str, has_fit: bool, f_p: ufloat | None
) -> str:
    """Legend label for one Pauli decay.

    Args:
        pauli (str): the Pauli string (possibly abbreviated).
        has_fit (bool): whether the decay was fit successfully.
        f_p (ufloat | None): the fitted Pauli fidelity, if any.

    Returns:
        str: 'P: f=0.9876 (0.0012)' when fit with a fidelity, 'P: Fit'
            when fit without one, and 'P' otherwise.
    """
    if not has_fit:
        return pauli
    if f_p is None:
        return f'{pauli}: Fit'
    return f'{pauli}: f={f_p.n:.4f} ({f_p.s:.4f})'


def _abbreviate_pauli(
    pauli: str, max_len: int = 9, n_keep: int = 3
) -> str:
    """Shorten a long Pauli string by eliding its middle.

    A key that includes the MCM outcomes ('<Pauli>:<mask>', see
    CB.pauli_decays) has its Pauli and mask shortened separately, so
    the separator and both ends of each survive.

    Example:
        >>> _abbreviate_pauli('XYIZZIXZXY')
        'XYI...ZXY'
        >>> _abbreviate_pauli('IIIXX')
        'IIIXX'
        >>> _abbreviate_pauli('IIIXX:ZIIII')
        'IIIXX:ZIIII'
        >>> _abbreviate_pauli('XYIZZIXZXY:ZIIIIIIIIZ')
        'XYI...ZXY:ZII...IIZ'

    Args:
        pauli (str): the Pauli string, or a '<Pauli>:<mask>' key.
        max_len (int, optional): Pauli strings (and masks) at most this
            long are returned unchanged. Defaults to 9.
        n_keep (int, optional): number of characters kept at each end.
            Defaults to 3.

    Returns:
        str: the (possibly abbreviated) Pauli string or key.
    """
    if _MASK_SEPARATOR in pauli:
        return _MASK_SEPARATOR.join(
            _abbreviate_pauli(part, max_len, n_keep)
            for part in pauli.split(_MASK_SEPARATOR)
        )
    if len(pauli) <= max_len:
        return pauli
    return f'{pauli[:n_keep]}...{pauli[-n_keep:]}'


def _truncate_legend(
    handles: list, labels: list[str], max_entries: int = 24
) -> tuple[list, list[str]]:
    """Keep only the first and last legend entries, with a vertical
    ellipsis between them, when there are too many to list.

    Args:
        handles (list): legend handles.
        labels (list[str]): legend labels, one per handle.
        max_entries (int, optional): maximum number of real entries to
            show. Defaults to 24.

    Returns:
        tuple[list, list[str]]: the (possibly truncated) handles and
            labels.
    """
    if len(handles) <= max_entries:
        return handles, labels
    n_head = (max_entries + 1) // 2
    n_tail = max_entries - n_head
    spacer = Line2D([], [], linestyle='none', marker='none')
    return (
        handles[:n_head] + [spacer] + handles[-n_tail:],
        labels[:n_head]
        + [f'⋮ ({len(handles) - max_entries} more)']
        + labels[-n_tail:],
    )


def _mcm_layout(
    cycle_or_circuit: Cycle | Circuit,
) -> tuple[tuple[tuple[int, ...], ...] | None, str]:
    """Measurement cycles of one application of a cycle or circuit.

    The MCM outcomes can only be analyzed (see CB.analyze) if the
    mid-circuit measurements form an MCM layer in the sense of
    arXiv:2406.09299: every measurement is a computational-basis
    measurement without feedforward, each measured qubit is measured
    once per application of cycle_or_circuit, and no other gate acts on
    a measured qubit (other than identities).

    Args:
        cycle_or_circuit (Cycle | Circuit): the benchmarked cycle or
            circuit.

    Returns:
        tuple[tuple[tuple[int, ...], ...] | None, str]: (the sorted
            qubits measured in each measurement cycle, in order, and an
            empty string) if the layer is supported, or (None, the
            reason why not) otherwise. A cycle or circuit without
            measurements gives an empty layout.
    """
    cycles = (
        [cycle_or_circuit] if isinstance(cycle_or_circuit, Cycle)
        else [c for c in cycle_or_circuit.cycles if not c.is_barrier]
    )

    layout = []
    measured: set[int] = set()
    for cycle in cycles:
        reads = []
        for gate in cycle.gates:
            if not gate.is_measurement:
                continue
            basis = str(gate.params.get('basis', 'Z')).upper()
            if basis not in ('Z', '+Z'):
                return None, (
                    f"the MCM on qubit(s) {gate.qubits} is in the "
                    f"'{basis}' basis, not the Z basis"
                )
            if gate.params.get('apply'):
                return None, (
                    f"the MCM on qubit(s) {gate.qubits} has conditional "
                    "feedforward"
                )
            reads.extend(gate.qubits)
        if reads:
            if measured & set(reads) or len(set(reads)) != len(reads):
                return None, (
                    "a qubit is measured more than once per application "
                    "of cycle_or_circuit"
                )
            measured.update(reads)
            layout.append(tuple(sorted(reads)))

    for cycle in cycles:
        for gate in cycle.gates:
            if (
                not gate.is_measurement
                and measured & set(gate.qubits)
                and not gate.is_identity
            ):
                return None, (
                    f"the gate {gate.name} acts on measured qubit(s) "
                    f"{tuple(measured & set(gate.qubits))}"
                )
    return tuple(layout), ''


def _mcm_shot_data(
    per_shot_results:  PerShotResults,
    qubits:            tuple[int, ...],
    layout:            tuple[tuple[int, ...], ...],
    twirl_strings:     list[str],
    depth:             int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-shot final outcomes and MCM error parities of a CB circuit.

    The circuit applies cycle_or_circuit `depth` times, the i-th
    application (0-indexed) preceded by the twirls twirl_strings[0..i].
    Each measured qubit starts in |0> and only Paulis and measurements
    act on it, so its ideal MCM outcome in the i-th application is the
    parity of the number of X or Y twirls on it up to then. Each MCM
    outcome is XORed with its ideal value, and these are XORed over all
    applications for each measured qubit.

    Args:
        per_shot_results (PerShotResults): the circuit's per-shot
            results.
        qubits (tuple[int, ...]): the CB qubits, in bitstring order.
        layout (tuple[tuple[int, ...], ...]): qubits measured in each
            measurement cycle of one application (see _mcm_layout).
        twirl_strings (list[str]): the circuit's d+1 joined twirl
            strings, ordered by qubits.
        depth (int): number of applications of cycle_or_circuit.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: (final,
            final_leaked, mcm, mcm_leaked), each of shape (n_shots,
            n_qubits) with columns ordered by qubits. final holds the
            final outcomes, mcm the XOR over applications of each MCM
            outcome with its ideal value (0 for unmeasured qubits), and
            final_leaked/mcm_leaked whether that outcome (or any MCM
            outcome of that qubit) is not 0 or 1.

    Raises:
        ValueError: if the per-shot results don't have the measurement
            cycles expected from layout and depth.
    """
    position = {q: i for i, q in enumerate(qubits)}
    cycle_columns: dict[int, dict[int, int]] = {}
    for col, (cycle, q) in enumerate(per_shot_results.columns):
        cycle_columns.setdefault(cycle, {})[q] = col
    cycles = [cycle_columns[c] for c in sorted(cycle_columns)]

    n_mcm_cycles = depth * len(layout)
    if len(cycles) != n_mcm_cycles + 1:
        raise ValueError(
            f"Expected {n_mcm_cycles + 1} measurement cycles in the "
            f"per-shot results of a depth-{depth} circuit, got "
            f"{len(cycles)}."
        )
    if set(cycles[-1]) != set(qubits):
        raise ValueError(
            f"The final measurement cycle measures qubits "
            f"{sorted(cycles[-1])}, but CB measures {list(qubits)}."
        )

    outcomes = np.asarray(per_shot_results.outcomes)
    n_shots = outcomes.shape[0]
    final = np.column_stack([outcomes[:, cycles[-1][q]] for q in qubits])
    final_leaked = final > 1

    mcm = np.zeros((n_shots, len(qubits)), dtype=np.int64)
    mcm_leaked = np.zeros((n_shots, len(qubits)), dtype=bool)
    for j in range(n_mcm_cycles):
        application, k = divmod(j, len(layout))
        if set(cycles[j]) != set(layout[k]):
            raise ValueError(
                f"Measurement cycle {j} measures qubits "
                f"{sorted(cycles[j])}, but expected {list(layout[k])}."
            )
        for q in layout[k]:
            i = position[q]
            ideal = sum(
                twirl[i] in ('X', 'Y')
                for twirl in twirl_strings[:application + 1]
            ) % 2
            reads = outcomes[:, cycles[j][q]].astype(np.int64)
            mcm_leaked[:, i] |= reads > 1
            mcm[:, i] ^= (reads ^ ideal) & 1
    return final, final_leaked, mcm, mcm_leaked


def _mcm_parity_ev(
    data:            tuple[np.ndarray, ...],
    final_positions: tuple[int, ...],
    mcm_positions:   tuple[int, ...],
) -> float:
    """Expectation value of a final parity times an MCM error parity.

    Shots in which any of the outcomes involved leaked are discarded.

    Args:
        data (tuple[np.ndarray, ...]): output of _mcm_shot_data.
        final_positions (tuple[int, ...]): positions of the final
            outcomes in the parity.
        mcm_positions (tuple[int, ...]): positions of the measured
            qubits whose MCM error parities are included.

    Returns:
        float: unsigned expectation value, or NaN if every shot was
            discarded.
    """
    final, final_leaked, mcm, mcm_leaked = data
    fp, mp = list(final_positions), list(mcm_positions)
    parity = (final[:, fp].sum(axis=1) + mcm[:, mp].sum(axis=1)) % 2
    valid = ~(final_leaked[:, fp].any(axis=1) | mcm_leaked[:, mp].any(axis=1))
    if not valid.any():
        return np.nan
    return float(np.mean(1 - 2 * parity[valid]))


def _nonzero_masks(
    measured_positions: Sequence[int], n_qubits: int
) -> list[tuple[str, tuple[int, ...]]]:
    """Every nonzero mask over a set of measured qubits.

    Args:
        measured_positions (Sequence[int]): positions of the measured
            qubits.
        n_qubits (int): length of each mask string.

    Returns:
        list[tuple[str, tuple[int, ...]]]: (mask string, positions in
            the mask) for every nonempty subset of measured_positions,
            where the mask string has 'Z' at those positions and 'I'
            elsewhere, e.g. ('ZI', (0,)).
    """
    masks = []
    for k in range(1, len(measured_positions) + 1):
        for positions in itertools.combinations(measured_positions, k):
            mask = ''.join(
                'Z' if i in positions else 'I' for i in range(n_qubits)
            )
            masks.append((mask, positions))
    return masks


def _mask_key(pauli: str, mask: str) -> str:
    """Key of a decay that includes the MCM outcomes, e.g. 'IX:ZI'.

    Args:
        pauli (str): Pauli measured at the end of the circuit.
        mask (str): 'Z' on every measured qubit whose MCM outcomes are
            included in the parity, and 'I' elsewhere.

    Returns:
        str: '<pauli>:<mask>'.
    """
    return f'{pauli}{_MASK_SEPARATOR}{mask}'


def _mcm_polarization_and_infidelity(
    fidelities:  dict[str, ufloat],
    n_qubits:    int,
    n_measured:  int,
) -> tuple[ufloat, ufloat]:
    """Polarization and process infidelity of a layer with MCMs.

    By arXiv:2406.09299 (Eqs. 13, 17), the process fidelity of the
    (randomly compiled) MCM layer is the average of the decays r_(P, t)
    over every final Pauli P (I or Z on the n_measured measured qubits,
    any Pauli on the rest) and every MCM mask t, so 4^n_qubits pairs,
    with r_(I, 0) = 1. The decays with t = 0, keyed by P, are the
    ordinary CB decays, which ignore the MCM outcomes; the rest, keyed
    by '<P>:<t>' (see _mask_key), include them.

    The final Paulis are a uniform sample, so the average is estimated
    in two strata: the 2^m - 1 pairs with P = I and t != 0, estimated by
    their mean, and the (N - 1) 2^m pairs with P != I, estimated by the
    mean over sampled P of each P's mean over t, where N = 4^(n - m)
    2^m is the number of final Paulis. This is exact if every P was
    sampled.

    Args:
        fidelities (dict[str, ufloat]): fidelity of each decay, keyed by
            P (for t = 0) or '<P>:<t>' (for t != 0).
        n_qubits (int): number of qubits n.
        n_measured (int): number of measured qubits m.

    Returns:
        tuple[ufloat, ufloat]: (polarization, process infidelity), where
            e_F = (d^2 - 1) / d^2 * (1 - polarization) and d = 2^n.
    """
    by_pauli: dict[str, list[ufloat]] = {}
    identity_fids = []
    for key, f in fidelities.items():
        pauli = key.partition(_MASK_SEPARATOR)[0]
        if set(pauli) == {'I'}:
            identity_fids.append(f)
        else:
            by_pauli.setdefault(pauli, []).append(f)

    n_paulis = 4 ** (n_qubits - n_measured) * 2 ** n_measured
    strata = []  # (number of pairs, mean decay)
    if identity_fids:
        strata.append((
            2 ** n_measured - 1, sum(identity_fids) / len(identity_fids)
        ))
    if by_pauli:
        pauli_means = [sum(fs) / len(fs) for fs in by_pauli.values()]
        strata.append((
            (n_paulis - 1) * 2 ** n_measured,
            sum(pauli_means) / len(pauli_means),
        ))

    polarization = (
        sum(size * mean for size, mean in strata)
        / sum(size for size, _ in strata)
    )
    d = 2 ** n_qubits
    e_F = (d**2 - 1) / d**2 * (1 - polarization)
    return polarization, e_F


def _cb_class(qpu: type[QPU]) -> type[QPU]:
    """Build the qcal-native CB protocol class on top of a QPU class.

    CB() instantiates this class directly. It is a separate factory so
    that protocols built on CB (e.g. CER) can subclass it.

    Args:
        qpu (type[QPU]): QPU class to run the protocol on.

    Returns:
        type[QPU]: the CB protocol class, a subclass of qpu.
    """

    class CB(qpu):
        """qcal-native CB protocol."""

        def __init__(
            self,
            config:             Config,
            cycle_or_circuit:   Cycle | Circuit,
            circuit_depths:     Iterable[int],
            n_decays:           int = 20,
            n_randomizations:   int = 30,
            decompose_to_zxzxz: bool = False,
            include_ref_cycle:  bool = False,
            targeted_decays:    Sequence[str] | None = None,
            analyze_subsystems: bool | Sequence[int | Sequence[int]] = (
                False
            ),
            readout_correction: bool = False,
            **kwargs,
        ) -> None:
            self._cycle_or_circuit = cycle_or_circuit
            self._circuit_depths = sorted(circuit_depths)
            if not self._circuit_depths or self._circuit_depths[0] < 1:
                raise ValueError(
                    'circuit_depths must be a non-empty collection of '
                    f'positive integers; got {self._circuit_depths}.'
                )
            self._n_decays = n_decays
            self._n_randomizations = n_randomizations
            self._decompose_to_zxzxz = decompose_to_zxzxz
            self._qubits = cycle_or_circuit.qubits
            self._include_ref_cycle = include_ref_cycle

            # Qubits undergoing a mid-circuit measurement (Meas/MCM)
            # within cycle_or_circuit. Their decay-Pauli sampling is
            # restricted to {I, Z} below (the only physically
            # meaningful eigenstates to prepare/interrogate on a
            # computational-basis measurement); twirl-layer sampling
            # stays unrestricted over {I, X, Y, Z}.
            cycles = (
                [cycle_or_circuit] if isinstance(cycle_or_circuit, Cycle)
                else [c for c in cycle_or_circuit.cycles if not c.is_barrier]
            )
            self._measured_qubits = frozenset(
                q
                for cycle in cycles
                for gate in cycle.gates
                if gate.is_measurement
                for q in gate.qubits
            )
            # Qubits measured in each measurement cycle of one
            # application of cycle_or_circuit, used to read the MCM
            # outcomes out of each circuit's per-shot results. None
            # (with the reason why) if the MCMs don't form a layer
            # whose outcomes can be analyzed (see analyze()).
            self._mcm_layout, self._mcm_unsupported_reason = _mcm_layout(
                cycle_or_circuit
            )
            # Whether analyze() used the MCM outcomes, which happens
            # only when every interleaved circuit reports per-shot
            # results (see analyze()).
            self._uses_mcm_outcomes = False

            if targeted_decays is not None:
                for pauli in targeted_decays:
                    if len(pauli) != len(self._qubits):
                        raise ValueError(
                            f"Pauli decay string '{pauli}' has length "
                            f"{len(pauli)}, but cycle_or_circuit acts on "
                            f"{len(self._qubits)} qubits."
                        )
                    if not set(pauli.upper()) <= {'I', 'X', 'Y', 'Z'}:
                        raise ValueError(
                            f"Pauli decay string '{pauli}' contains "
                            "invalid characters; each character must be "
                            "one of 'I', 'X', 'Y', 'Z'."
                        )
                targeted_decays = [p.upper() for p in targeted_decays]
            self._targeted_decays = targeted_decays

            # If cycle_or_circuit^base_depth = I, then for any multiple
            # k*base_depth, cycle_or_circuit^(k*base_depth) =
            # (cycle_or_circuit^base_depth)^k = I automatically, so only
            # depths that are not multiples of the smallest depth need an
            # explicit check.
            base_depth = self._circuit_depths[0]
            depths_to_check = [base_depth] + [
                depth for depth in self._circuit_depths[1:]
                if depth % base_depth != 0
            ]
            for depth in depths_to_check:
                if not composes_to_identity(cycle_or_circuit, depth):
                    raise ValueError(
                        f"cycle_or_circuit^{depth} is not the identity "
                        "(up to global phase). CB requires that "
                        "cycle_or_circuit composed `depth` times equals "
                        "the identity for every depth in circuit_depths."
                    )

            self._experiments = (
                ['interleaved', 'reference']
                if self._include_ref_cycle else ['interleaved']
            )
            self._fit = {experiment: {} for experiment in self._experiments}
            self._pauli_fidelities = {
                experiment: {} for experiment in self._experiments
            }
            self._pauli_decays = {
                experiment: {} for experiment in self._experiments
            }
            self._process_infidelities = {}

            # self._subsystems always includes the full register (the
            # whole cycle) as its first entry, so the whole-cycle and
            # per-gate-body analyses/plots can share the same
            # machinery (_compute_subsystem_infidelities,
            # _build_subsystem_summary, plot) via one uniform loop.
            # Gate-body (or custom) subsystems are appended only when
            # analyze_subsystems is True (or a list), or by
            # add_subsystems; the extra marginalize-and-refit work in
            # _accumulate_subsystem_evs/
            # _fit_subsystem_decays is skipped for the full register,
            # since it's already covered directly by the main per-Pauli
            # fit above.
            self._subsystems: list[tuple] = [self._qubits]
            whole_cycle_name = (
                cycle_or_circuit.gates[0].name
                if isinstance(cycle_or_circuit, Cycle)
                and cycle_or_circuit.n_gates == 1
                else 'Cycle'
            )
            self._subsystem_gate_names: dict[tuple, str] = {
                self._qubits: whole_cycle_name
            }
            self._subsystem_positions: dict[tuple, list[int]] = {
                self._qubits: list(range(len(self._qubits)))
            }
            self._subsystem_infidelities = {
                experiment: {} for experiment in self._experiments
            }
            self._subsystem_bare_infidelities = {}
            self._subsystem_summary = None
            # Marginalized/pooled per-subsystem Pauli decays/fidelities,
            # keyed by (experiment, subsystem, local Pauli string, e.g.
            # 'IX'). Kept separate from self._pauli_fidelities/
            # _pauli_decays -- which must stay exactly the originally
            # sampled full-register Pauli set -- because the whole-cycle
            # process infidelity is a *uniform* average over that
            # sample; mixing in subsystem-local reconstructions would
            # over-represent low-weight (single-subsystem-only) Paulis,
            # which are systematically higher-fidelity than full-weight
            # ones, biasing the whole-cycle infidelity low.
            self._subsystem_pauli_decays: dict[
                str, dict[tuple, dict[str, np.ndarray]]
            ] = {experiment: {} for experiment in self._experiments}
            self._subsystem_pauli_fidelities: dict[
                str, dict[tuple, dict[str, ufloat]]
            ] = {experiment: {} for experiment in self._experiments}
            self._subsystem_fit: dict[
                str, dict[tuple, dict[str, FitExponential]]
            ] = {experiment: {} for experiment in self._experiments}

            # Gate bodies of cycle_or_circuit, i.e. the subsystems
            # that are single qubits/pairs on the QPU graph (see
            # _plot_subsystem_heatmap).
            self._cycle_gate_bodies: set[tuple] = (
                {gate.qubits for gate in cycle_or_circuit.gates}
                if isinstance(cycle_or_circuit, Cycle) else set()
            )
            # Whether any subsystem besides the full register is
            # analyzed; gates the marginalize-and-refit work. Kept up
            # to date by _register_subsystems.
            self._analyze_subsystems = False
            if analyze_subsystems is True:
                self._require_cycle('analyze_subsystems')
                if cycle_or_circuit.n_gates < 2:
                    raise ValueError(
                        "analyze_subsystems requires cycle_or_circuit to "
                        "contain at least two gates; there is nothing to "
                        "marginalize with a single gate body."
                    )
                self._register_subsystems({
                    gate.qubits: gate.name
                    for gate in cycle_or_circuit.gates
                })
            elif analyze_subsystems is not False:
                self._register_subsystems(self._name_custom_subsystems(
                    analyze_subsystems, 'analyze_subsystems'
                ))

            self._readout_correction = readout_correction
            # Kept so the RandomizedReadout experiment runs on an
            # identically configured QPU (same transpiler,
            # randomized_readout setting, etc.), minus
            # randomized_compiling, which it does not support. The
            # readout characterization uses at least 1024 shots, since
            # it generally needs more shots than the decay circuits.
            self._qpu_kwargs = {
                k: v for k, v in kwargs.items()
                if k != 'randomized_compiling'
            }
            self._qpu_kwargs['n_shots'] = max(
                1024, kwargs.get('n_shots') or 1024
            )
            self._readout_results: Results | None = None
            # Cache of bitstring positions -> readout scale factor
            self._readout_scales: dict[tuple[int, ...], float] = {}
            if readout_correction and not kwargs.get(
                'randomized_readout', False
            ):
                logger.warning(
                    " readout_correction assumes the CB circuits are "
                    "measured with randomized readout, but "
                    "randomized_readout=True was not passed; the "
                    "correction is only exact for symmetric readout "
                    "error."
                )

            qpu.__init__(self, config=config, **kwargs)

        @property
        def pauli_decays(self) -> dict[str, dict[str, np.ndarray]]:
            """Estimated per-Pauli decays.

            Keyed by the Pauli measured at the end of the circuit, e.g.
            'IX'. If uses_mcm_outcomes is True, the interleaved
            experiment also has decays that include the MCM outcomes,
            keyed by '<Pauli>:<mask>', e.g. 'IX:ZI', where the mask has
            a 'Z' on every measured qubit whose MCM outcomes are
            included in the parity, and an 'I' elsewhere.

            Returns:
                dict[str, dict[str, np.ndarray]]: experiment ('interleaved'
                    or 'reference') to (Pauli string to decay array) map.
                    Each decay array is a 1D np.ndarray of ufloats (mean EV
                    ± SEM over randomizations), one per entry of
                    self._circuit_depths, in the same order; a missing
                    (depth, pauli) pair is stored as ufloat(nan, nan).
            """
            return self._pauli_decays

        @property
        def pauli_fidelities(self) -> dict[str, dict[str, ufloat]]:
            """Estimated per-Pauli fidelities.

            Keyed the same way as pauli_decays.

            Returns:
                dict[str, dict[str, ufloat]]: experiment ('interleaved'
                    or 'reference') to (Pauli string to fidelity) map.
            """
            return self._pauli_fidelities

        @property
        def uses_mcm_outcomes(self) -> bool:
            """Whether analyze() used the mid-circuit measurement outcomes.

            True only if cycle_or_circuit contains mid-circuit
            measurements and every interleaved circuit reported
            per-shot results (see analyze()).

            Returns:
                bool: whether the MCM outcomes were used.
            """
            return self._uses_mcm_outcomes

        @property
        def process_fidelity(self) -> ufloat | float:
            """Estimated process fidelity of the cycle_or_circuit.

            This is the bare (interleaved-cycle-only) fidelity if
            include_ref_cycle was True, or the dressed fidelity
            otherwise.

            Returns:
                ufloat | float: process fidelity e_F, or NaN if no valid
                fidelity estimates were obtained.
            """
            return 1 - self.process_infidelity

        @property
        def process_infidelity(self) -> ufloat | float:
            """Estimated process infidelity of the cycle_or_circuit.

            This is the bare (interleaved-cycle-only) infidelity if
            include_ref_cycle was True, or the dressed infidelity
            otherwise.

            Returns:
                ufloat | float: process infidelity e_F, or NaN if no valid
                fidelity estimates were obtained.
            """
            return self._e_F

        @property
        def dressed_infidelity(self) -> ufloat | float:
            """Estimated dressed process infidelity of cycle_or_circuit.

            This is the interleaved experiment's process infidelity
            (it still includes the decay contributed by the random
            Pauli twirls), regardless of include_ref_cycle -- unlike
            process_infidelity, which is the bare infidelity when
            include_ref_cycle is True.

            Returns:
                ufloat | float: dressed process infidelity, or NaN if
                    no valid fidelity estimates were obtained.
            """
            return self._process_infidelities.get('dressed', np.nan)

        @property
        def reference_infidelity(self) -> ufloat | float:
            """Estimated process infidelity of the reference experiment.

            Only populated when include_ref_cycle was True.

            Returns:
                ufloat | float: reference process infidelity, or NaN if
                    include_ref_cycle was False or no valid fidelity
                    estimates were obtained.
            """
            return self._process_infidelities.get('reference', np.nan)

        @property
        def loss(self) -> dict[int | tuple[int, ...], ufloat]:
            """Loss for each subsystem of the cycle_or_circuit.

            This property can be used for parameter optimization. The
            loss is the process infidelity of each gate-body (or
            custom) subsystem (see subsystem_infidelities). If
            analyze_subsystems was
            False, the whole register is the only subsystem and its
            process infidelity is used.

            Returns:
                dict[int | tuple[int, ...], ufloat]: subsystem label to
                    process infidelity map. A single-qubit subsystem is
                    labeled by its qubit (int), and a multi-qubit
                    subsystem by its qubits (tuple[int, ...]).
            """
            if self._analyze_subsystems:
                infidelities = {
                    s: e_F
                    for s, e_F in self.subsystem_infidelities.items()
                    if s != self._qubits
                }
            else:
                infidelities = {self._qubits: self.process_infidelity}
            return {
                (s[0] if len(s) == 1 else tuple(s)): e_F
                for s, e_F in infidelities.items()
            }

        @property
        def subsystem_infidelities(self) -> dict[tuple, ufloat]:
            """Estimated marginal process infidelity of each subsystem.

            Mirrors process_infidelity: this is the bare (reference-
            corrected) infidelity per subsystem if include_ref_cycle
            was True, or the dressed infidelity otherwise. Only
            populated when analyze_subsystems was True (or a list), or
            after add_subsystems. A subsystem is the qubit tuple acted
            on by one gate in cycle_or_circuit (e.g. one CZ pair), or a
            custom union of gate bodies (see analyze_subsystems). The
            full dressed/reference/bare breakdown per subsystem is
            available via subsystem_summary.

            Returns:
                dict[tuple, ufloat]: subsystem qubits to process
                    infidelity map.
            """
            if self._include_ref_cycle:
                return self._subsystem_bare_infidelities
            return self._subsystem_infidelities.get('interleaved', {})

        @property
        def subsystem_summary(self) -> pd.DataFrame | None:
            """Summary table of the whole-cycle and per-subsystem
            process infidelities.

            Always populated after analyze() runs. If
            analyze_subsystems is False (or no subsystems were
            found), the table only contains the whole-cycle row.

            Returns:
                pd.DataFrame | None: table with columns 'Subset',
                    'Operation', 'Dressed Infidelity', and (if
                    include_ref_cycle) 'Reference Infidelity' and 'Bare
                    Infidelity'; or None if analyze() has not yet been
                    called.
            """
            return self._subsystem_summary

        @property
        def fit(self) -> dict[str, dict[str, FitExponential]]:
            """Exponential fits underlying each per-Pauli decay.

            Returns:
                dict[str, dict[str, FitExponential]]: experiment
                    ('interleaved' or 'reference') to (Pauli string to
                    FitExponential) map.
            """
            return self._fit

        @property
        def subsystems(self) -> list[tuple]:
            """Subsystems analyzed for marginal process infidelity.

            The first entry is always the full register (the whole
            cycle). If analyze_subsystems was True, this is followed
            by one entry per constituent gate body in
            cycle_or_circuit (e.g. each disjoint CZ pair); if it was a
            list, by each custom subsystem, in the order given.
            Subsystems added with add_subsystems come last.

            Returns:
                list[tuple]: qubit tuples, one per subsystem.
            """
            return self._subsystems

        @property
        def subsystem_pauli_decays(
            self
        ) -> dict[str, dict[tuple, dict[str, np.ndarray]]]:
            """Marginalized, pooled per-subsystem Pauli decays.

            Only populated when analyze_subsystems was True. Keyed by
            the local (not zero-padded) Pauli string on the
            subsystem's own qubits (e.g. 'IX' on a CZ pair), pooling
            data from every sampled decay Pauli that shares that local
            substring. Kept separate from self.pauli_decays, which
            covers only the originally sampled full-register Paulis.

            Returns:
                dict[str, dict[tuple, dict[str, np.ndarray]]]:
                    experiment to (subsystem to (local Pauli string to
                    decay array)) map.
            """
            return self._subsystem_pauli_decays

        @property
        def subsystem_pauli_fidelities(
            self
        ) -> dict[str, dict[tuple, dict[str, ufloat]]]:
            """Marginalized, pooled per-subsystem Pauli fidelities.

            Only populated when analyze_subsystems was True. See
            subsystem_pauli_decays for how entries are keyed and
            pooled; these fidelities are merged into
            self.pauli_fidelities under their zero-padded full-length
            key as a side effect of the marginal fit.

            Returns:
                dict[str, dict[tuple, dict[str, ufloat]]]: experiment
                    to (subsystem to (local Pauli string to fidelity))
                    map.
            """
            return self._subsystem_pauli_fidelities

        @property
        def subsystem_fit(
            self
        ) -> dict[str, dict[tuple, dict[str, FitExponential]]]:
            """Exponential fits underlying each per-subsystem Pauli
            decay.

            Only populated when analyze_subsystems was True.

            Returns:
                dict[str, dict[tuple, dict[str, FitExponential]]]:
                    experiment to (subsystem to (local Pauli string to
                    FitExponential)) map.
            """
            return self._subsystem_fit

        @property
        def readout_results(self) -> Results | None:
            """Results of the RandomizedReadout experiment.

            Only populated when readout_correction was True (after
            characterize_readout() runs). Bitstrings are ordered by
            self._qubits, matching the CB circuits.

            Returns:
                Results | None: all-zero-state readout results, or None
                    if readout was not characterized.
            """
            return self._readout_results

        def characterize_readout(self) -> None:
            """Run a RandomizedReadout experiment on all CB qubits.

            The experiment is run on a QPU configured with the same
            kwargs as this CB instance, except with max(1024, n_shots)
            shots, and its results are stored in
            self._readout_results for use by analyze().
            """
            logger.info(" Characterizing readout...")
            ro = RandomizedReadout(
                qpu, self._config, self._qubits, **self._qpu_kwargs
            )
            ro.run()
            self._readout_results = ro.results
            self._readout_scales = {}

        def generate_circuits(self) -> None:
            """Generate all CB circuits and store them in self._circuits.

            Pauli decay strings are grouped into qubit-wise-commuting (QWC)
            sets so that every Pauli in a group can be estimated from a
            single shared circuit: preparing the +1 eigenstate of the
            group's combined measurement basis is simultaneously a +1
            eigenstate of every member Pauli, and marginalizing a single
            measurement in that basis yields the expectation value of each
            member. So circuits are generated per (group, depth,
            randomization), not per (Pauli, depth, randomization):

              prepare(basis) | twirl | barrier | [cycle_or_circuit | twirl
                             | barrier]^d | measure(basis)

            If include_ref_cycle is True, this is repeated for a
            'reference' experiment in which cycle_or_circuit is never
            inserted, so the circuit reduces to d+1 random Pauli twirl
            layers with no interleaved gate:

              prepare(basis) | twirl | barrier | [twirl
                             | barrier]^d | measure(basis)

            CircuitSet metadata columns:
              'measurement_basis' — joined basis string, e.g. 'XZI'
              'depth'             — number of cycle_or_circuit instances
              'randomization'     — integer index 0..n_randomizations-1
              'group_paulis'      — joined Pauli strings of every member
                                    of this group, e.g. ['XZI', 'XZZ']
              'group_signs'       — ±1 expected eigenstate sign for each
                                    entry in 'group_paulis', under ideal
                                    evolution
              'twirl_strings'     — list of d+1 joined twirl strings
                                    applied during the circuit, kept for
                                    reference
              'experiment'        — 'interleaved' or 'reference'
            """
            logger.info(" Generating circuits...")

            # Generate the (non-identity) Pauli decays, grouped by
            # simultaneous measurements. Measured qubits only allow I/Z.
            if self._targeted_decays is not None:
                sampled_paulis = {
                    tuple(pauli) for pauli in self._targeted_decays
                }
                sampled_paulis.discard(('I',) * len(self._qubits))
            else:
                # All available decays if n_decays exceeds their number
                sampled_paulis = set(sample_distinct_n_qubit_paulis(
                    self._qubits,
                    measured_qubits=self._measured_qubits,
                    n_paulis=self._n_decays,
                ))
            self._pauli_groups = generate_n_qubit_pauli_measurement_groups(
                sampled_paulis
            )

            circuits: list[Circuit] = []
            basis_labels: list[str] = []
            depths: list[int] = []
            randomizations: list[int] = []
            group_paulis_list: list[list[str]] = []
            group_signs_list: list[list[int]] = []
            twirl_strs_list: list[list[str]] = []
            experiment_labels: list[str] = []

            for experiment in self._experiments:
                insert_cycle = experiment == 'interleaved'
                # For sign propagation, the reference experiment's
                # interleaved gate is the identity: an empty Cycle
                # conjugates every decay Pauli to itself.
                interleaved_op = (
                    self._cycle_or_circuit if insert_cycle else Cycle()
                )

                for group in self._pauli_groups:
                    # Positions where every Pauli in the group is 'I' are
                    # unconstrained (marginalized away later), and are
                    # prepared/measured as identities.
                    basis = group.measurement_basis
                    measurement_basis = ''.join(basis)

                    for depth in self._circuit_depths:
                        for r in range(self._n_randomizations):
                            # Sample d+1 random Pauli twirl strings,
                            # shared by every Pauli in the group for
                            # this circuit.
                            twirl_strings = generate_random_n_qubit_paulis(
                                self._qubits, n_random_paulis=depth + 1
                            )
                            signs = [
                                _propagate_sign(
                                    pauli,
                                    twirl_strings,
                                    interleaved_op,
                                    depth
                                )
                                for pauli in group.paulis
                            ]

                            circuit = Circuit()
                            if self._decompose_to_zxzxz:
                                # State prep: +1 eigenstate of the group's
                                # shared basis, which is simultaneously a +1
                                # eigenstate of every Pauli in the group.
                                prep_cycle = Cycle(
                                    prep_rotation(q, b) for q, b in zip(
                                        self._qubits, basis, strict=True
                                    )
                                )

                                # Initial twirl
                                initial_twirl = pauli_to_cycle(
                                    twirl_strings[0],
                                    self._qubits,
                                    False
                                )

                                # Combine prep + initial twirl layer into zxzxz
                                circuit.extend(
                                    decompose_cycle(
                                        merge_cycles(
                                            prep_cycle,
                                            initial_twirl.cycles[0]
                                        )
                                    )
                                )

                            else:
                                circuit.prepare(
                                    measurement_basis,
                                    qubits=list(self._qubits),
                                )
                                circuit.append(Barrier(self._qubits))

                                circuit.extend(
                                    pauli_to_cycle(
                                        twirl_strings[0],
                                        self._qubits,
                                        self._decompose_to_zxzxz
                                    )
                                )
                                circuit.append(Barrier(self._qubits))

                            for i in range(depth):
                                # Interleaved gate cycle
                                if insert_cycle:
                                    if isinstance(
                                        self._cycle_or_circuit, Cycle
                                    ):
                                        circuit.append(
                                            self._cycle_or_circuit
                                        )
                                    else:
                                        circuit.extend(
                                            self._cycle_or_circuit
                                        )

                                # Twirling layer
                                if (
                                    self._decompose_to_zxzxz
                                    and i == depth - 1
                                ):
                                    # Combine the final twirl with the
                                    # final basis-change rotation into
                                    # zxzxz before appending it.
                                    final_twirl = pauli_to_cycle(
                                        twirl_strings[i + 1],
                                        self._qubits,
                                        False
                                    ).cycles[0]
                                else:
                                    circuit.extend(
                                        pauli_to_cycle(
                                            twirl_strings[i + 1],
                                            self._qubits,
                                            self._decompose_to_zxzxz
                                        )
                                    )
                                    circuit.append(Barrier(self._qubits))

                            # Combine final twirl with final basis-change
                            # rotation into zxzxz before appending
                            if self._decompose_to_zxzxz:
                                basis_cycle = Cycle({
                                    basis_rotation(Meas(q, b))
                                    for q, b in zip(
                                        self._qubits, basis, strict=True
                                    )
                                })
                                circuit.extend(
                                    decompose_cycle(
                                        merge_cycles(
                                            final_twirl, basis_cycle
                                        )
                                    )
                                )
                                circuit.measure()
                            else:
                                circuit.measure(
                                    qubits=list(self._qubits),
                                    basis=list(basis),
                                )

                            circuits.append(circuit)
                            basis_labels.append(measurement_basis)
                            depths.append(depth)
                            randomizations.append(r)
                            group_paulis_list.append(
                                [''.join(p) for p in group.paulis]
                            )
                            group_signs_list.append(signs)
                            twirl_strs_list.append(
                                [''.join(ts) for ts in twirl_strings]
                            )
                            experiment_labels.append(experiment)

            self._circuits = CircuitSet(circuits)
            self._circuits['measurement_basis'] = basis_labels
            self._circuits['depth'] = depths
            self._circuits['randomization'] = randomizations
            self._circuits['group_paulis'] = group_paulis_list
            self._circuits['group_signs'] = group_signs_list
            self._circuits['twirl_strings'] = twirl_strs_list
            self._circuits['experiment'] = experiment_labels

        def add_subsystems(
            self,
            subsystems: Sequence[int | Sequence[int]],
            plot:       bool = True,
        ) -> None:
            """Add subsystems after the experiment has run, and
            re-analyze.

            The subsystems are analyzed exactly as those passed via
            analyze_subsystems: the measured data is marginalized onto
            each and refit, so no new circuits are run. analyze() is
            re-run once on the existing results, which updates every
            result property (e.g. subsystem_infidelities, loss) and the
            subsystem_summary table, which is displayed again.

            Example:
                Analyze two CZ pairs jointly, and qubit 4 alone, after a
                run::

                    cb = CB(qpu, config,
                            Cycle({CZ(0, 1), CZ(2, 3), X90(4), ...}),
                            circuit_depths, analyze_subsystems=True)
                    cb.run()
                    cb.add_subsystems([(0, 1, 2, 3), (4,)])
                    cb.subsystem_infidelities[(0, 1, 2, 3)]

            Args:
                subsystems (Sequence[int | Sequence[int]]): qubits of
                    each subsystem, e.g. [(0, 1, 2, 3), (4,)]; a single
                    qubit can be given as an int. Like the custom
                    subsystems of analyze_subsystems, each must be a
                    union of whole gate bodies of cycle_or_circuit.
                plot (bool): whether to plot the new subsystems' decays
                    and Pauli infidelities (see plot). Defaults to True.

            Raises:
                RuntimeError: if the experiment has not been run yet.
                ValueError: if cycle_or_circuit is not a Cycle, or a
                    subsystem is not a union of whole gate bodies.
            """
            names = self._name_custom_subsystems(
                subsystems, 'add_subsystems'
            )
            if self._circuits is None:
                raise RuntimeError(
                    "add_subsystems requires the experiment to have "
                    "been run; call run() first."
                )
            added = self._register_subsystems(names)
            if not added:
                logger.info(
                    f" Subsystems {list(subsystems)} are already "
                    "analyzed; see subsystem_summary."
                )
                return

            self.analyze()
            self._build_subsystem_summary()
            if plot:
                for experiment in self._experiments:
                    for s in added:
                        self._plot_subsystem(experiment, s)

        def analyze(self) -> None:
            """Fit per-Pauli decay curves and estimate the cycle infidelity.

            For each experiment ('interleaved', and 'reference' if
            include_ref_cycle), each Pauli Q in a QWC group, and each
            depth d, collects the parity expectation value from every
            circuit sharing Q's group (a single measurement in the
            group's basis yields Q's expectation value via
            marginalization), and averages over randomizations:

              EV(Q, d) = mean_r [ sign(r) * marginalized_ev(result, Q) ]

            If readout_correction is True, each signed EV is divided by
            the all-zero-state parity on Q's support, measured by
            characterize_readout() (see _readout_scale).

            Fits EV(Q, d) = A * f_Q^d per Pauli using FitExponential with
            offset fixed to zero (f_Q = exp(-b)), via the module-level
            _fit_decay_curve helper. Reports the process infidelity of
            each experiment (via _polarization_and_infidelity), where
            the polarization is the mean f_Q over sampled Paulis:

              e_F = (d^2 - 1) / d^2 * (1 - polarization)

            If include_ref_cycle is True, the estimated bare infidelity
            of cycle_or_circuit is additionally computed from the
            interleaved and reference polarizations (see
            compute_cycle_infidelity), and reported as self._e_F;
            otherwise self._e_F is the interleaved (dressed) process
            infidelity.

            Results are stored in self._pauli_fidelities and
            self._pauli_decays (each keyed by experiment, then Pauli
            string), and self._e_F. self._pauli_decays[experiment][pauli]
            is an array of ufloats (mean EV ± SEM over randomizations),
            one per entry of self._circuit_depths, in the same order;
            a missing (depth, pauli) pair is stored as ufloat(nan, nan).

            self._subsystems always includes the full register (the
            whole cycle) as its first entry, so self.subsystem_summary
            and plot() can treat the whole-cycle and per-gate-body
            results uniformly; that entry is skipped by
            _accumulate_subsystem_evs/_fit_subsystem_decays (it would
            just redundantly refit what's already computed directly
            above) but is still used by _compute_subsystem_infidelities/
            _compute_subsystem_bare_infidelities, which for that entry
            simply reproduce self._process_infidelities/self._e_F.

            If analyze_subsystems is True, every sampled decay Pauli is
            additionally marginalized down to each gate-body subsystem
            in cycle_or_circuit: for a decay like 'IXYZ' on two disjoint
            CZ pairs, the 'IX' substring is pooled with every other
            sampled decay sharing that same substring on that pair
            (regardless of what the other pair's substring is), the
            marginalized/signed EV is refit the same way (see
            _accumulate_subsystem_evs / _fit_subsystem_decays), and the
            resulting fidelity is stored in
            self._subsystem_pauli_fidelities/_subsystem_pauli_decays,
            keyed by the local (not zero-padded) Pauli string (e.g.
            'IX'). This is deliberately kept separate from
            self._pauli_fidelities/_pauli_decays, which must remain
            exactly the originally sampled full-register set: the
            whole-cycle infidelity is a uniform average over that set,
            and mixing in subsystem-local reconstructions -- which
            skew low-weight (single-subsystem-only, and so
            systematically higher-fidelity) -- would bias it low. The
            local sign is obtained by calling the existing
            _propagate_sign on the zero-padded local pattern: 'I' never
            anticommutes, so positions outside the subsystem trivially
            drop out of the parity computation, leaving exactly the
            local sign. The per-subsystem dressed (and, if
            include_ref_cycle, bare) infidelity is then computed the
            same way as the whole-cycle one (see
            _compute_subsystem_infidelities /
            _compute_subsystem_bare_infidelities), and reported via
            self.subsystem_infidelities (bare if include_ref_cycle,
            else dressed) / self.subsystem_summary (the full
            dressed/reference/bare breakdown). Because this only
            marginalizes already-collected data, it generates no
            additional circuits;
            it also cannot detect errors correlated across subsystems
            (e.g. crosstalk between two CZ pairs), the same limitation
            shared by marginal RB/GST.
            """
            logger.info(" Analyzing the results...")

            depths = np.array(self._circuit_depths, dtype=float)
            mcm_shot_data = self._load_mcm_shot_data()
            polarizations: dict[str, ufloat] = {}
            subsystem_polarizations: dict[str, dict[tuple, ufloat]] = {
                experiment: {} for experiment in self._experiments
            }

            # Analyze the fits for each experiment
            for experiment in self._experiments:
                # subsystem -> local Pauli pattern -> depth -> list of
                # signed, marginalized EVs pooled across every sampled
                # decay Pauli sharing that local pattern on the
                # subsystem (see analyze_subsystems).
                subsystem_local_evs: dict[
                    tuple, dict[tuple, dict[int, list[float]]]
                ] = {s: {} for s in self._subsystems}
                # (circuit, subsystem, local pattern) entries already
                # pooled: group members share each circuit, so two
                # members with the same local pattern must not add that
                # circuit's EV twice.
                pooled_subsystem_evs: set[tuple] = set()
                # Sign propagation depends on which gate was actually
                # interleaved for this experiment (the empty Cycle for
                # 'reference'), matching generate_circuits().
                interleaved_op = (
                    self._cycle_or_circuit if experiment == 'interleaved'
                    else Cycle()
                )

                for group in self._pauli_groups:
                    measurement_basis = ''.join(group.measurement_basis)

                    for pauli_tuple in group.paulis:
                        pauli = ''.join(pauli_tuple)
                        active = [
                            i for i, p in enumerate(pauli_tuple)
                            if p != 'I'
                        ]
                        readout_scale = self._readout_scale(tuple(active))

                        # EV (per Pauli) at each depth, as a ufloat
                        # of the mean ± SEM over randomizations, in
                        # self._circuit_depths order.
                        pauli_evs: list[ufloat] = []
                        for depth in self._circuit_depths:
                            evs: list[float] = []

                            for r in range(self._n_randomizations):
                                subset = self._circuits.subset(
                                    experiment=experiment,
                                    measurement_basis=measurement_basis,
                                    depth=depth,
                                    randomization=r,
                                )
                                if len(subset) == 0:
                                    continue
                                results = subset.circuit.iloc[0].results
                                member_idx = (
                                    subset['group_paulis'].iloc[0].index(
                                        pauli
                                    )
                                )
                                sign = (
                                    subset['group_signs'].iloc[0][
                                        member_idx
                                    ]
                                )
                                evs.append(
                                    sign
                                    * results.marginalize(
                                        tuple(active)
                                    ).post_select().ev
                                    / readout_scale
                                )

                                if self._analyze_subsystems:
                                    twirl_tuples = [
                                        tuple(ts) for ts in
                                        subset['twirl_strings'].iloc[0]
                                    ]
                                    self._accumulate_subsystem_evs(
                                        pauli_tuple, depth, results,
                                        twirl_tuples, interleaved_op,
                                        subsystem_local_evs,
                                        (measurement_basis, depth, r),
                                        pooled_subsystem_evs,
                                    )

                            pauli_evs.append(_mean_sem(evs, self._n_shots))

                        decay = np.array(pauli_evs)
                        self._pauli_decays[experiment][pauli] = decay
                        fit, f = _fit_decay_curve(
                            depths, decay, f"Pauli {pauli}", experiment
                        )
                        if fit is not None:
                            self._fit[experiment][pauli] = fit
                            self._pauli_fidelities[experiment][pauli] = f

                if self._analyze_subsystems:
                    self._fit_subsystem_decays(
                        experiment, depths, subsystem_local_evs
                    )

                # The reference experiment has no MCMs
                if experiment == 'interleaved' and mcm_shot_data:
                    self._analyze_mcm_outcomes(depths, mcm_shot_data)

                # Analyze the fidelity for each experiment
                # The interleaved experiment's process infidelity is the
                # dressed infidelity of cycle_or_circuit (it still
                # includes the decay contributed by the random Pauli
                # twirls), as opposed to the bare infidelity self._e_F
                # computed below when include_ref_cycle is True.
                infidelity_key = (
                    'dressed' if experiment == 'interleaved' else experiment
                )
                if self._pauli_fidelities[experiment]:
                    polarization, e_F = self._estimate_polarization(
                        experiment, self._qubits
                    )
                    polarizations[experiment] = polarization
                    self._process_infidelities[infidelity_key] = e_F
                else:
                    logger.warning(
                        f" No valid fidelity estimates ({experiment})."
                    )
                    self._process_infidelities[infidelity_key] = np.nan

                # Always run, even when analyze_subsystems is False:
                # self._subsystems still holds the whole-cycle entry,
                # and this is what populates its dressed infidelity
                # (and, via subsystem_polarizations, its bare
                # infidelity below) for the summary table.
                self._compute_subsystem_infidelities(
                    experiment, subsystem_polarizations
                )

            # Compute the bare cycle infidelity from the interleaved
            # and reference polarizations
            if self._include_ref_cycle:
                f_D = polarizations.get('interleaved')
                f_ref = polarizations.get('reference')
                if f_D is not None and f_ref is not None:
                    self._e_F = compute_cycle_infidelity(
                        f_D, f_ref, len(self._qubits)
                    )
                else:
                    logger.warning(
                        " Unable to estimate the bare cycle infidelity."
                    )
                    self._e_F = np.nan
                self._compute_subsystem_bare_infidelities(
                    subsystem_polarizations
                )
            else:
                self._e_F = self._process_infidelities.get(
                    'dressed', np.nan
                )

        def _require_cycle(self, caller: str) -> None:
            """Raise unless cycle_or_circuit is a Cycle.

            Args:
                caller (str): name of the argument or method that needs
                    a Cycle, for the error message.

            Raises:
                ValueError: if cycle_or_circuit is not a Cycle.
            """
            if not isinstance(self._cycle_or_circuit, Cycle):
                raise ValueError(
                    f"{caller} requires cycle_or_circuit to be a Cycle, "
                    "since subsystems are derived from its constituent "
                    "gates."
                )

        def _name_custom_subsystems(
            self,
            subsystems: Iterable[int | Sequence[int]],
            caller:     str,
        ) -> dict[tuple, str]:
            """Validate custom subsystems and name them after their gates.

            Args:
                subsystems (Iterable[int | Sequence[int]]): qubits of
                    each subsystem; a single qubit can be given as an
                    int.
                caller (str): name of the argument or method the
                    subsystems came from, for the error messages.

            Returns:
                dict[tuple, str]: subsystem qubits to subsystem name
                    (see _name_subsystems_by_gates).

            Raises:
                ValueError: if cycle_or_circuit is not a Cycle, or a
                    subsystem is not a union of whole gate bodies (see
                    _check_gate_body_unions).
            """
            self._require_cycle(caller)
            subsystems = [
                (s,) if isinstance(s, int | np.integer) else tuple(s)
                for s in subsystems
            ]
            _check_gate_body_unions(
                subsystems, self._qubits,
                _gate_bodies(self._cycle_or_circuit), caller,
            )
            return _name_subsystems_by_gates(
                self._cycle_or_circuit, subsystems
            )

        def _register_subsystems(
            self, names: dict[tuple, str]
        ) -> list[tuple]:
            """Append subsystems to those analyzed.

            Skips the full register (always the first entry of
            self._subsystems) and any subsystem already registered.

            Args:
                names (dict[tuple, str]): subsystem qubits to subsystem
                    name, as used in the summary table and plots.

            Returns:
                list[tuple]: the subsystems that were added.
            """
            added = [
                s for s in names
                if set(s) != set(self._qubits)
                and s not in self._subsystem_positions
            ]
            self._subsystems += added
            for s in added:
                self._subsystem_gate_names[s] = names[s]
                self._subsystem_positions[s] = [
                    self._qubits.index(q) for q in s
                ]
            self._analyze_subsystems = len(self._subsystems) > 1
            return added

        def _accumulate_subsystem_evs(
            self,
            pauli_tuple:          PauliString,
            depth:                int,
            results:              Results,
            twirl_tuples:         list[PauliString],
            interleaved_op:       Cycle,
            subsystem_local_evs:  dict[
                tuple, dict[tuple, dict[int, list[float]]]
            ],
            circuit_key:          tuple,
            pooled:               set[tuple],
        ) -> None:
            """Marginalize one circuit's result onto every subsystem
            pauli_tuple has non-identity overlap with.

            For each subsystem S, the local pattern is pauli_tuple's
            substring at S's positions. Its sign is obtained by calling
            _propagate_sign on that pattern zero-padded to full length:
            'I' never anticommutes, so positions outside S trivially
            drop out of the parity computation, leaving exactly S's
            local sign (see the analyze_subsystems note on `analyze`).

            Args:
                pauli_tuple (PauliString): the full decay Pauli this
                    circuit was sampled for.
                depth (int): circuit depth.
                results (Results): this circuit's measurement results.
                twirl_tuples (list[PauliString]): this circuit's d+1
                    Pauli twirl layers.
                interleaved_op (Cycle): the gate actually interleaved
                    for this experiment (cycle_or_circuit, or an empty
                    Cycle for the reference experiment).
                subsystem_local_evs (dict): accumulator, mutated in
                    place: subsystem -> local pattern -> depth -> list
                    of signed EVs.
                circuit_key (tuple): identifies the circuit `results`
                    came from, (measurement basis, depth, randomization).
                pooled (set[tuple]): (circuit_key, subsystem, local
                    pattern) entries already accumulated, mutated in
                    place. Group members share each circuit, so a local
                    pattern shared by two members is only pooled once
                    per circuit.
            """
            for s in self._subsystems:
                positions_s = self._subsystem_positions[s]
                if len(positions_s) == len(self._qubits):
                    # The full register: already fit directly above,
                    # marginalizing to "all positions" would just
                    # redundantly refit the same full-length Pauli.
                    continue

                local_pattern = tuple(pauli_tuple[i] for i in positions_s)
                if all(p == 'I' for p in local_pattern):
                    continue
                if (circuit_key, s, local_pattern) in pooled:
                    continue
                pooled.add((circuit_key, s, local_pattern))

                local_active = [
                    i for i in positions_s if pauli_tuple[i] != 'I'
                ]
                local_sign = _propagate_sign(
                    _pad_pauli(
                        local_pattern, positions_s, len(self._qubits)
                    ),
                    twirl_tuples, interleaved_op, depth,
                )
                local_ev = (
                    local_sign * results.marginalize(
                        tuple(local_active)
                    ).post_select().ev
                    / self._readout_scale(tuple(local_active))
                )
                subsystem_local_evs[s].setdefault(
                    local_pattern, {}
                ).setdefault(depth, []).append(local_ev)

        def _readout_scale(self, positions: tuple[int, ...]) -> float:
            """Readout attenuation of a Z-type parity on positions.

            Under randomized readout, readout error acts as a
            stochastic bit-flip channel, which rescales the parity
            <Z_S> on any set of bits S by the same factor that it
            rescales the all-zero state's parity, <Z_S>_0. This
            returns <Z_S>_0, measured by characterize_readout().

            Args:
                positions (tuple[int, ...]): bitstring positions (into
                    self._qubits) of the Pauli's support.

            Returns:
                float: the factor to divide the measured EV by; 1.0 if
                    readout was not characterized, or if the measured
                    factor is not positive (a warning is logged).
            """
            if self._readout_results is None or not positions:
                return 1.0
            if positions not in self._readout_scales:
                scale = self._readout_results.marginalize(
                    positions
                ).post_select().ev
                if scale <= 0:
                    qubits = tuple(self._qubits[i] for i in positions)
                    logger.warning(
                        " Readout parity on qubits "
                        f"{qubits} is {scale:.3f} <= 0; skipping readout "
                        "correction for these qubits."
                    )
                    scale = 1.0
                self._readout_scales[positions] = scale
            return self._readout_scales[positions]

        def _fit_subsystem_decays(
            self,
            experiment:           str,
            depths:               np.ndarray,
            subsystem_local_evs:  dict[
                tuple, dict[tuple, dict[int, list[float]]]
            ],
        ) -> None:
            """Fit each subsystem's pooled local-pattern decays and
            store them in self._subsystem_pauli_decays/
            _subsystem_pauli_fidelities, keyed by the local (not
            zero-padded) Pauli string (e.g. 'IX' on a subsystem's
            positions).

            This pools data from every sampled decay Pauli that shares
            that local substring, however they differ outside the
            subsystem. Deliberately kept separate from
            self._pauli_decays/_pauli_fidelities: those must remain
            exactly the originally sampled full-register Pauli set,
            since the whole-cycle infidelity is a uniform average over
            it -- merging in subsystem-local reconstructions would
            over-represent low-weight (higher-fidelity) Paulis and bias
            that average low (see self._subsystem_pauli_fidelities).
            """
            for s in self._subsystems:
                positions_s = self._subsystem_positions[s]
                if len(positions_s) == len(self._qubits):
                    continue  # already fit directly; see analyze()
                for local_pattern, depth_evs in (
                    subsystem_local_evs[s].items()
                ):
                    local_key = ''.join(local_pattern)
                    decay = _decay_array(
                        self._circuit_depths, depth_evs, self._n_shots
                    )
                    fit, f = _fit_decay_curve(
                        depths, decay,
                        f"subsystem {s} pattern '{local_key}'", experiment,
                    )
                    if fit is None:
                        continue
                    self._subsystem_pauli_decays[experiment].setdefault(
                        s, {}
                    )[local_key] = decay
                    self._subsystem_fit[experiment].setdefault(
                        s, {}
                    )[local_key] = fit
                    self._subsystem_pauli_fidelities[experiment].setdefault(
                        s, {}
                    )[local_key] = f

        def _compute_subsystem_infidelities(
            self,
            experiment:               str,
            subsystem_polarizations:  dict[str, dict[tuple, ufloat]],
        ) -> None:
            """Average each subsystem's Pauli fidelities into a
            polarization and compute its dressed process infidelity,
            mirroring the whole-cycle calculation in `analyze`.

            The full register uses self._pauli_fidelities directly
            (the originally sampled set, unmodified); every other
            subsystem uses its own marginalize-and-refit-pooled
            self._subsystem_pauli_fidelities (see
            _fit_subsystem_decays) -- these are intentionally not
            mixed (see self._subsystem_pauli_fidelities).
            """
            for s in self._subsystems:
                if len(self._subsystem_positions[s]) == len(self._qubits):
                    local_fidelities = self._pauli_fidelities[experiment]
                else:
                    local_fidelities = (
                        self._subsystem_pauli_fidelities[experiment]
                        .get(s, {})
                    )
                if not local_fidelities:
                    logger.warning(
                        f" No local Pauli decays found for subsystem "
                        f"{s} ({experiment})."
                    )
                    continue

                polarization, e_F_sub = self._estimate_polarization(
                    experiment, s
                )
                subsystem_polarizations[experiment][s] = polarization
                self._subsystem_infidelities[experiment][s] = e_F_sub

        def _estimate_polarization(
            self, experiment: str, s: tuple
        ) -> tuple[ufloat, ufloat]:
            """Polarization and process infidelity of a subsystem.

            For the full register this uses self._pauli_fidelities,
            and for a gate-body subsystem its own
            self._subsystem_pauli_fidelities. If the MCM outcomes were
            analyzed and s contains a measured qubit, these include the
            decays with an MCM mask, which are weighted as in
            _mcm_polarization_and_infidelity; otherwise this is the
            plain average of _polarization_and_infidelity.

            Args:
                experiment (str): 'interleaved' or 'reference'.
                s (tuple): subsystem qubits.

            Returns:
                tuple[ufloat, ufloat]: (polarization, process
                    infidelity).
            """
            if len(self._subsystem_positions[s]) == len(self._qubits):
                fidelities = self._pauli_fidelities[experiment]
            else:
                fidelities = self._subsystem_pauli_fidelities[
                    experiment
                ].get(s, {})
            n_measured = sum(q in self._measured_qubits for q in s)
            if (
                experiment == 'interleaved'
                and self._uses_mcm_outcomes
                and n_measured > 0
            ):
                return _mcm_polarization_and_infidelity(
                    fidelities, len(s), n_measured
                )
            return _polarization_and_infidelity(
                list(fidelities.values()), len(s)
            )

        def _load_mcm_shot_data(
            self,
        ) -> dict[int, tuple[np.ndarray, ...]] | None:
            """Read the MCM outcomes of every interleaved circuit.

            The MCM outcomes are only used if cycle_or_circuit contains
            mid-circuit measurements that form a supported layer (see
            _mcm_layout), every circuit depth is even, and every
            interleaved circuit reports per-shot results
            (circuit.per_shot_results) laid out as expected. Otherwise
            None is returned and the MCM outcomes are ignored, so the
            analysis is unchanged.

            Returns:
                dict[int, tuple[np.ndarray, ...]] | None: CircuitSet
                    index to the arrays returned by _mcm_shot_data, or
                    None if the MCM outcomes are not used.
            """
            self._uses_mcm_outcomes = False
            # Drop the masked decays of any previous analysis
            masked_stores = [
                self._pauli_decays['interleaved'],
                self._pauli_fidelities['interleaved'],
                self._fit['interleaved'],
            ]
            for store in (
                self._subsystem_pauli_decays['interleaved'],
                self._subsystem_pauli_fidelities['interleaved'],
                self._subsystem_fit['interleaved'],
            ):
                masked_stores.extend(store.values())
            for store in masked_stores:
                for key in [k for k in store if _MASK_SEPARATOR in k]:
                    del store[key]

            if not self._measured_qubits:
                return None
            df = self._circuits.subset(experiment='interleaved')()
            if any(
                getattr(circuit, 'per_shot_results', None) is None
                for circuit in df['circuit']
            ):
                logger.info(
                    " Per-shot results were not reported for every "
                    "circuit; the MCM outcomes are not used."
                )
                return None
            if self._mcm_layout is None:
                logger.warning(
                    " The MCM outcomes are not used, since "
                    f"{self._mcm_unsupported_reason}."
                )
                return None
            if any(depth % 2 for depth in self._circuit_depths):
                logger.warning(
                    " The MCM outcomes are only used when every circuit "
                    "depth is even; got depths "
                    f"{self._circuit_depths}. The MCM outcomes are not "
                    "used."
                )
                return None

            shot_data = {}
            for idx, row in df.iterrows():
                try:
                    shot_data[idx] = _mcm_shot_data(
                        row['circuit'].per_shot_results,
                        self._qubits,
                        self._mcm_layout,
                        row['twirl_strings'],
                        row['depth'],
                    )
                except ValueError as e:
                    logger.warning(
                        f" {e} The MCM outcomes are not used."
                    )
                    return None

            self._uses_mcm_outcomes = True
            return shot_data

        def _analyze_mcm_outcomes(
            self,
            depths:         np.ndarray,
            mcm_shot_data:  dict[int, tuple[np.ndarray, ...]],
        ) -> None:
            """Fit the interleaved decays that include the MCM outcomes.

            Following Hines & Proctor (arXiv:2406.09299), each circuit
            also estimates the expectation value of its final Pauli
            parity times the parity of the MCM outcomes of the measured
            qubits in a nonzero mask, (-1)^(t . s), where s is the XOR
            over all applications of cycle_or_circuit of each MCM
            outcome with its ideal value. This is done for every final
            Pauli in the circuit's group, and for the all-identity final
            Pauli (whose signal comes from the MCM outcomes alone). The
            fits are stored alongside the ordinary ones in
            self._pauli_decays/_pauli_fidelities/_fit, keyed by
            '<Pauli>:<mask>' (see _mask_key).

            If analyze_subsystems is True, the same is done for every
            gate-body subsystem containing a measured qubit, with the
            local Pauli and local mask, and the fits are stored in
            self._subsystem_pauli_decays/_subsystem_pauli_fidelities/
            _subsystem_fit.

            Args:
                depths (np.ndarray): circuit depths (float array).
                mcm_shot_data (dict[int, tuple[np.ndarray, ...]]):
                    output of _load_mcm_shot_data.
            """
            n = len(self._qubits)
            identity = 'I' * n
            measured = [
                i for i, q in enumerate(self._qubits)
                if q in self._measured_qubits
            ]
            masks = _nonzero_masks(measured, n)

            evs: dict[str, dict[int, list[float]]] = {}
            subsystem_evs: dict[tuple, dict[str, dict[int, list[float]]]] = {}
            df = self._circuits.subset(experiment='interleaved')()
            for idx, row in df.iterrows():
                data = mcm_shot_data[idx]
                depth = row['depth']
                paulis = dict(zip(
                    row['group_paulis'], row['group_signs'], strict=True
                ))
                paulis.setdefault(identity, 1)

                for pauli, sign in paulis.items():
                    active = tuple(i for i, p in enumerate(pauli) if p != 'I')
                    scale = self._readout_scale(active)
                    for mask, mask_positions in masks:
                        ev = _mcm_parity_ev(data, active, mask_positions)
                        evs.setdefault(_mask_key(pauli, mask), {}).setdefault(
                            depth, []
                        ).append(sign * ev / scale)

                if self._analyze_subsystems:
                    self._accumulate_subsystem_mcm_evs(
                        row, data, list(paulis), subsystem_evs
                    )

            for key, depth_evs in evs.items():
                decay = _decay_array(
                    self._circuit_depths, depth_evs, self._n_shots
                )
                fit, f = _fit_decay_curve(
                    depths, decay, f"Pauli {key}", 'interleaved'
                )
                self._pauli_decays['interleaved'][key] = decay
                if fit is not None:
                    self._fit['interleaved'][key] = fit
                    self._pauli_fidelities['interleaved'][key] = f

            for s, local_evs in subsystem_evs.items():
                for key, depth_evs in local_evs.items():
                    decay = _decay_array(
                        self._circuit_depths, depth_evs, self._n_shots
                    )
                    fit, f = _fit_decay_curve(
                        depths, decay, f"subsystem {s} pattern '{key}'",
                        'interleaved',
                    )
                    if fit is None:
                        continue
                    self._subsystem_pauli_decays['interleaved'].setdefault(
                        s, {}
                    )[key] = decay
                    self._subsystem_fit['interleaved'].setdefault(
                        s, {}
                    )[key] = fit
                    self._subsystem_pauli_fidelities[
                        'interleaved'
                    ].setdefault(s, {})[key] = f

        def _accumulate_subsystem_mcm_evs(
            self,
            row:            pd.Series,
            data:           tuple[np.ndarray, ...],
            paulis:         list[str],
            subsystem_evs:  dict[tuple, dict[str, dict[int, list[float]]]],
        ) -> None:
            """Accumulate one circuit's MCM-resolved EVs per subsystem.

            The analog of _accumulate_subsystem_evs for the decays that
            include the MCM outcomes: each final Pauli is restricted to
            every gate-body subsystem containing a measured qubit, and
            combined with every nonzero local mask. Each (local Pauli,
            local mask) pair is only accumulated once per circuit.

            Args:
                row (pd.Series): this circuit's CircuitSet row.
                data (tuple[np.ndarray, ...]): this circuit's output of
                    _mcm_shot_data.
                paulis (list[str]): final Paulis estimated from this
                    circuit, including the all-identity Pauli.
                subsystem_evs (dict): accumulator, mutated in place:
                    subsystem -> '<local Pauli>:<local mask>' -> depth
                    -> list of signed EVs.
            """
            n = len(self._qubits)
            depth = row['depth']
            twirl_tuples = [tuple(ts) for ts in row['twirl_strings']]
            for s in self._subsystems:
                positions_s = self._subsystem_positions[s]
                if len(positions_s) == n:
                    continue  # the full register is fit directly
                measured_s = [
                    i for i, p in enumerate(positions_s)
                    if self._qubits[p] in self._measured_qubits
                ]
                if not measured_s:
                    continue

                local_masks = _nonzero_masks(measured_s, len(positions_s))
                for pattern in {
                    tuple(pauli[i] for i in positions_s) for pauli in paulis
                }:
                    sign = _propagate_sign(
                        _pad_pauli(pattern, positions_s, n),
                        twirl_tuples, self._cycle_or_circuit, depth,
                    )
                    active = tuple(
                        p for p, c in zip(positions_s, pattern, strict=True)
                        if c != 'I'
                    )
                    scale = self._readout_scale(active)
                    for mask, local_positions in local_masks:
                        mask_positions = tuple(
                            positions_s[i] for i in local_positions
                        )
                        ev = _mcm_parity_ev(data, active, mask_positions)
                        subsystem_evs.setdefault(s, {}).setdefault(
                            _mask_key(''.join(pattern), mask), {}
                        ).setdefault(depth, []).append(sign * ev / scale)

        def _compute_subsystem_bare_infidelities(
            self,
            subsystem_polarizations: dict[str, dict[tuple, ufloat]],
        ) -> None:
            """Compute each subsystem's bare (reference-corrected)
            infidelity from its interleaved and reference
            polarizations, mirroring the whole-cycle self._e_F
            calculation in `analyze`.
            """
            for s in self._subsystems:
                f_D_sub = subsystem_polarizations['interleaved'].get(s)
                f_ref_sub = subsystem_polarizations['reference'].get(s)
                if f_D_sub is None or f_ref_sub is None:
                    logger.warning(
                        " Unable to estimate the bare infidelity for "
                        f"subsystem {s}."
                    )
                    continue
                self._subsystem_bare_infidelities[s] = (
                    compute_cycle_infidelity(f_D_sub, f_ref_sub, len(s))
                )

        def _build_subsystem_summary(self) -> None:
            """Build and display the per-subsystem infidelity summary.

            One row per entry of self._subsystems -- the whole cycle
            (always first) plus one row per gate body when
            analyze_subsystems is True -- with columns 'Subset',
            'Operation', 'Dressed Infidelity', and (if
            include_ref_cycle) 'Reference Infidelity' and 'Bare
            Infidelity'. Stored in self._subsystem_summary and
            displayed via IPython.display.display.

            If Settings.save_data is True, the table is also saved as
            'CB_summary.csv', with each infidelity split into a value
            column and an '<column> Uncertainty' column (as fractions,
            not percentages), since the displayed table holds formatted
            strings.
            """
            def format_infidelity(e_F) -> str:
                if e_F is None or (
                    isinstance(e_F, float) and np.isnan(e_F)
                ):
                    return 'N/A'
                val, err = round_to_order_error(e_F.n * 100, e_F.s * 100)
                return f"{val}% ± {err}%"

            columns = {
                'Dressed Infidelity': (
                    self._subsystem_infidelities['interleaved']
                ),
            }
            if self._include_ref_cycle:
                columns['Reference Infidelity'] = (
                    self._subsystem_infidelities['reference']
                )
                columns['Bare Infidelity'] = (
                    self._subsystem_bare_infidelities
                )

            # Infidelities as ufloats (or None if unavailable).
            summary = pd.DataFrame([
                {
                    'Subset': s,
                    'Operation': self._subsystem_gate_names[s],
                    **{
                        name: infidelities.get(s)
                        for name, infidelities in columns.items()
                    },
                }
                for s in self._subsystems
            ])

            self._subsystem_summary = summary.copy()
            for name in columns:
                self._subsystem_summary[name] = (
                    summary[name].map(format_infidelity)
                )
            display(self._subsystem_summary)
            print("\n")

            if Settings.save_data:
                self._data_manager.save_to_csv(
                    split_ufloat_columns(summary), 'CB_summary'
                )

        def plot(self) -> None:
            """Plot per-Pauli decay curves and Pauli infidelities.

            Generates two figures per (experiment, subsystem) pair --
            self._subsystems always includes the whole cycle (the full
            register) as its first entry, plus one entry per gate body
            when analyze_subsystems is True:
              1. Raw decays: one subplot per Pauli string supported on
                 that subsystem, showing the mean EV per depth
                 (markers) and the fitted A * f_P^depth curve (line),
                 with f_P ± uncertainty in the legend.
              2. Pauli infidelities: a bar plot of 1 - f_P per Pauli
                 string supported on that subsystem, with that
                 subsystem's process infidelity drawn as a horizontal
                 line.

            If include_ref_cycle is True, the estimated bare infidelity
            (self.subsystem_infidelities, already displayed by
            analyze() in the summary table) is not drawn on either
            experiment's own plot, since it is not a per-Pauli quantity
            of either curve alone.

            If analyze_subsystems is True (or a list), a QPU heatmap of
            the marginalized per-gate-body infidelities (self.
            subsystem_infidelities) is drawn first, before the raw
            per-subsystem plots described above.

            Plotly figures are shown for interactive use; matplotlib
            equivalents are saved to disk when Settings.save_data is
            True.
            """
            self._build_subsystem_summary()

            if self._analyze_subsystems:
                self._plot_subsystem_heatmap()

            for experiment in self._experiments:
                for s in self._subsystems:
                    self._plot_subsystem(experiment, s)

        def _plot_subsystem_heatmap(self) -> None:
            """Plot a QPU heatmap of the marginalized subsystem
            infidelities.

            Draws self.subsystem_infidelities (dressed infidelity by
            default, or bare/reference-corrected infidelity if
            include_ref_cycle was True) over the gate-body subsystems
            only, excluding the whole-cycle entry and any custom
            subsystem spanning several gate bodies, since those aren't
            a single qubit/pair node or edge on the QPU graph.
            """
            values = {}
            for s in self._subsystems[1:]:
                if s not in self._cycle_gate_bodies:
                    continue
                e_F = self.subsystem_infidelities.get(s)
                if e_F is None:
                    continue
                values[s[0] if len(s) == 1 else s] = e_F.n

            if not values or self.config is None:
                return

            draw_qpu_heatmap(
                self.config,
                values,
                label='Cycle Benchmarking',
                cbar_label=(
                    'Bare Gate Infidelity' if self._include_ref_cycle else
                    'Dressed Gate Infidelity'
                ),
            )

        def _plot_subsystem(self, experiment: str, s: tuple) -> None:
            """Plot one subsystem's raw decays and Pauli infidelities
            for one experiment (see `plot`).
            """
            positions_s = self._subsystem_positions[s]
            if len(positions_s) == len(self._qubits):
                # The full register: plot the originally sampled set
                # directly, exactly as the pre-subsystem-feature plot
                # did.
                pauli_fidelities = self._pauli_fidelities[experiment]
                pauli_decays = self._pauli_decays[experiment]
                fits = self._fit[experiment]
            else:
                pauli_fidelities = self._subsystem_pauli_fidelities[
                    experiment
                ].get(s, {})
                pauli_decays = self._subsystem_pauli_decays[
                    experiment
                ].get(s, {})
                fits = self._subsystem_fit[experiment].get(s, {})
            e_F = self._subsystem_infidelities[experiment].get(s, np.nan)

            gate_n = self._subsystem_gate_names[s]
            qubit_str = ', '.join(str(q) for q in s)
            title_prefix = f"{experiment.capitalize()} {gate_n}({qubit_str})"
            qubit_suffix = '_'.join(str(q) for q in s)
            file_suffix = (
                f'_{gate_n}_{qubit_suffix}'
                if experiment == 'interleaved'
                else f'_{experiment}_{gate_n}_{qubit_suffix}'
            )

            # ---- Plot 1: raw decays --------------------------
            self._plot_decays(
                {p: p for p in sorted(pauli_decays)}, pauli_decays, fits,
                pauli_fidelities, f'{title_prefix} Pauli Decays',
                f'CB_decays{file_suffix}',
            )

            # ---- Plot 2: Pauli infidelities ------------------
            if pauli_fidelities and not (
                isinstance(e_F, float) and np.isnan(e_F)
            ):
                pauli_labels = sorted(pauli_fidelities.keys())
                infidelities = [
                    1 - pauli_fidelities[p] for p in pauli_labels
                ]
                y = [inf.n for inf in infidelities]
                yerr = [inf.s for inf in infidelities]
                e_F_label = f'e_F = {e_F.n:.2e} ({e_F.s:.2e})'

                pfig2 = go.Figure()
                pfig2.add_trace(
                    go.Bar(
                        x=pauli_labels, y=y,
                        error_y={
                            'type': 'data', 'array': yerr,
                            'visible': True
                        },
                        marker_color='#636EFA',
                        name='Pauli infidelity',
                        showlegend=False,
                    )
                )
                pfig2.add_hrect(
                    y0=e_F.n - e_F.s, y1=e_F.n + e_F.s,
                    fillcolor='#00CC96', opacity=0.3, line_width=0,
                )
                pfig2.add_hline(
                    y=e_F.n, line={'color': '#00CC96', 'dash': 'dash'},
                )
                pfig2.add_annotation(
                    text=e_F_label,
                    xref='paper', yref='paper',
                    x=0.02, y=0.98,
                    xanchor='left', yanchor='top',
                    showarrow=False,
                    font={'color': '#00CC96', 'size': 15},
                    bgcolor='white',
                    bordercolor='#00CC96',
                    borderwidth=1,
                    borderpad=4,
                )
                pfig2.update_layout(
                    height=500,
                    width=min(150 * len(pauli_labels) + 150, 1000),
                    template='plotly_white',
                    paper_bgcolor='white',
                    plot_bgcolor='#fbfbfd',
                    title_text=f'{title_prefix} Pauli Infidelities',
                    margin={'t': 50},
                )
                pfig2.update_xaxes(
                    title_text='Pauli Decay Term', type='category',
                    showgrid=True, showline=True, mirror=True,
                    linecolor='#c7c7c7', linewidth=1,
                    gridcolor='#e5e7eb', zeroline=False,
                    ticks='outside', tickangle=-45,
                    title_font={'size': 20}, tickfont={'size': 15},
                )
                pfig2.update_yaxes(
                    title_text='Infidelity', showgrid=True,
                    showline=True, mirror=True, linecolor='#c7c7c7',
                    linewidth=1, gridcolor='#e5e7eb', zeroline=False,
                    ticks='outside', title_font={'size': 20},
                    tickfont={'size': 15},
                )
                save_properties = {
                    'toImageButtonOptions': {
                        'format': 'png', # one of png, svg, jpeg, webp
                        'filename': 'pauli_infidelities',
                        'height': 500,
                        'width': min(150 * len(pauli_labels) + 150, 1000),
                        'scale': 10
                    }
                }
                pfig2.show(config=save_properties)

                if Settings.save_data:
                    mfig2 = plt.figure(
                        figsize=(min(0.6 * len(pauli_labels) + 3, 12), 5)
                    )
                    x = np.arange(len(pauli_labels))
                    plt.bar(x, y, yerr=yerr, color='#636EFA', capsize=3)
                    plt.axhspan(
                        e_F.n - e_F.s, e_F.n + e_F.s,
                        color='#00CC96', alpha=0.3,
                    )
                    plt.axhline(
                        e_F.n, color='#00CC96', linestyle='--'
                    )
                    plt.text(
                        0.02, 0.98, e_F_label,
                        transform=plt.gca().transAxes,
                        ha='left', va='top',
                        color='#00CC96', fontsize=12,
                        bbox={
                            'facecolor': 'white',
                            'edgecolor': '#00CC96',
                            'boxstyle': 'round,pad=0.3',
                        },
                    )
                    set_category_xticks(
                        plt.gca(),
                        [_abbreviate_pauli(p) for p in pauli_labels],
                    )
                    plt.xlabel('Pauli Decay Term', fontsize=15)
                    plt.ylabel('Infidelity', fontsize=15)
                    plt.tick_params(axis='both', labelsize=12)
                    plt.grid(True)
                    mfig2.set_tight_layout(True)
                    mfig2.savefig(
                        self._data_manager._save_path
                        + f'CB_infidelities{file_suffix}.png',
                        dpi=600,
                    )
                    mfig2.savefig(
                        self._data_manager._save_path
                        + f'CB_infidelities{file_suffix}.pdf'
                    )
                    mfig2.savefig(
                        self._data_manager._save_path
                        + f'CB_infidelities{file_suffix}.svg'
                    )
                    plt.close(mfig2)

        def _plot_decays(
            self,
            labels:           dict[str, str],
            pauli_decays:     dict[str, np.ndarray],
            fits:             dict[str, object],
            pauli_fidelities: dict[str, ufloat],
            title:            str,
            file_name:        str,
            download_name:    str = 'cb_decays',
        ) -> None:
            """Plot Pauli decays and their fits.

            Draws one decay per entry of labels: the mean EV per depth
            (markers) and the fitted A * f_P^depth curve (line), with
            f_P ± uncertainty in the legend.

            Args:
                labels (dict[str, str]): Pauli string of each decay to
                    plot, in plotting order, to its legend label.
                pauli_decays (dict[str, np.ndarray]): Pauli string to its
                    mean EVs (UFloats) per circuit depth.
                fits (dict[str, object]): Pauli string to its fit.
                pauli_fidelities (dict[str, ufloat]): Pauli string to its
                    fitted fidelity.
                title (str): figure title.
                file_name (str): file name (without extension) of the
                    matplotlib figures saved when Settings.save_data is
                    True.
                download_name (str): file name of the plotly figure's
                    download button. Defaults to 'cb_decays'.
            """
            if not labels:
                return
            colors = qualitative.Plotly
            all_depths = np.array(self._circuit_depths, dtype=float)
            # Gather each Pauli's data once; both backends use it.
            decays = []
            for k, pauli in enumerate(labels):
                nominal = unumpy.nominal_values(pauli_decays[pauli])
                all_errs = unumpy.std_devs(pauli_decays[pauli])
                valid = ~np.isnan(nominal)
                depths = all_depths[valid]

                fit = fits.get(pauli)
                f_p = pauli_fidelities.get(pauli)
                has_fit = bool(
                    fit is not None and fit.fit_success and depths.size
                )
                xfit = yfit = None
                if has_fit:
                    xfit = np.linspace(0, 1.1 * depths.max(), 200)
                    yfit = fit.predict(xfit)
                decays.append({
                    'pauli': pauli,
                    'color': colors[k % len(colors)],
                    'depths': depths,
                    'evs': nominal[valid],
                    'errs': all_errs[valid],
                    'has_fit': has_fit,
                    'xfit': xfit,
                    'yfit': yfit,
                    'label': _decay_label(labels[pauli], has_fit, f_p),
                    # Matplotlib legends sit beside a fixed-size
                    # figure, so long Pauli strings are abbreviated.
                    'mpl_label': _decay_label(
                        _abbreviate_pauli(labels[pauli]), has_fit, f_p
                    ),
                })

            pfig = go.Figure()
            for d in decays:
                pfig.add_trace(
                    go.Scatter(
                        x=d['depths'], y=d['evs'], mode='markers',
                        marker={'size': 8, 'color': d['color']},
                        error_y={
                            'type': 'data', 'array': d['errs'],
                            'visible': True,
                        },
                        name=d['label'], legendgroup=d['pauli'],
                        showlegend=not d['has_fit'],
                    ),
                )
                if d['has_fit']:
                    pfig.add_trace(
                        go.Scatter(
                            x=d['xfit'], y=d['yfit'], mode='lines',
                            line={'color': d['color'], 'width': 2},
                            name=d['label'], legendgroup=d['pauli'],
                            showlegend=True,
                        ),
                    )

            pfig.update_xaxes(
                title_text='Cycle Depth',
                showgrid=True,
                title_font={'size': 20},
            )
            pfig.update_yaxes(
                title_text='Expectation Value',
                showgrid=True,
                title_font={'size': 20},
            )
            pfig.update_layout(
                height=500,
                width=750,
                template='plotly_white',
                paper_bgcolor='white',
                plot_bgcolor='#fbfbfd',
                title_text=title,
                margin={'t': 50},
                legend={
                    'font': {'size': 12},
                    'tracegroupgap': 5
                },
            )
            pfig.update_xaxes(
                showline=True, mirror=True, linecolor='#c7c7c7',
                linewidth=1, gridcolor='#e5e7eb', zeroline=False,
                ticks='outside', tickfont={'size': 15},
            )
            pfig.update_yaxes(
                showline=True, mirror=True, linecolor='#c7c7c7',
                linewidth=1, gridcolor='#e5e7eb', zeroline=False,
                ticks='outside', tickfont={'size': 15},
            )
            save_properties = {
                'toImageButtonOptions': {
                    'format': 'png', # one of png, svg, jpeg, webp
                    'filename': download_name,
                    'height': 500,
                    'width': 750,
                    'scale': 10
                }
            }
            pfig.show(config=save_properties)

            if Settings.save_data:
                mfig, ax = plt.subplots(
                    figsize=(8, 5), layout='constrained'
                )
                for d in decays:
                    ax.errorbar(
                        d['depths'], d['evs'], yerr=d['errs'],
                        fmt='o', color=d['color'], markersize=6,
                        capsize=3,
                        label=(
                            None if d['has_fit'] else d['mpl_label']
                        ),
                    )
                    if d['has_fit']:
                        ax.plot(
                            d['xfit'], d['yfit'], '-',
                            color=d['color'], label=d['mpl_label'],
                        )
                ax.set_xlabel('Cycle Depth', fontsize=15)
                ax.set_ylabel('Expectation Value', fontsize=15)
                ax.tick_params(axis='both', labelsize=12)
                ax.grid(True)
                # Each legend row takes ~1.5x the font size (text +
                # labelspacing); keep the legend within ~80% of the
                # figure height, leaving one row for the ellipsis.
                legend_fontsize = 10
                fig_height_pt = mfig.get_figheight() * 72
                max_rows = int(
                    0.8 * fig_height_pt / (1.5 * legend_fontsize)
                )
                handles, legend_labels = _truncate_legend(
                    *ax.get_legend_handles_labels(),
                    max_entries=max_rows - 1,
                )
                ax.legend(
                    handles, legend_labels, fontsize=legend_fontsize,
                    loc='upper left', bbox_to_anchor=(1.02, 1),
                    borderaxespad=0,
                )
                mfig.suptitle(title)
                for ext in ('png', 'pdf', 'svg'):
                    mfig.savefig(
                        self._data_manager._save_path + f'{file_name}.{ext}',
                        **({'dpi': 300} if ext == 'png' else {}),
                    )
                plt.close(mfig)

        def save(self) -> None:
            """Save all circuits and data."""
            clear_output(wait=True)
            self._data_manager._exp_id += (
                f"_CB{''.join('Q' + str(q) for q in self._qubits)}"
            )
            if Settings.save_data:
                qpu.save(self)

        def final(self) -> None:
            """Final benchmarking method."""
            print(f"\nRuntime: {repr(self._runtime)[8:]}\n")

        def run(self) -> None:
            """Run all experimental methods and analyze results."""
            if self._readout_correction:
                self.characterize_readout()
            self.generate_circuits()
            qpu.run(self, self._circuits, auto_save=False)
            self.analyze()
            self.save()
            self.plot()
            self.final()

    return CB
