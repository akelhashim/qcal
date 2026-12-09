"""Unit tests for qcal.benchmarking.cb (Cycle Benchmarking).

Covers three layers:

1. Pure helpers (`compute_cycle_infidelity`, `compute_cycle_infidelity1`,
   and the module-private fit/sign helpers) on hand-constructed inputs
   with known answers.
2. Circuit generation (`CB.generate_circuits`): number of circuits,
   metadata columns, Pauli preparation/measurement and per-depth
   structure -- no simulation needed.
3. Small end-to-end runs against the Emulator with a
   DensityMatrixSimulator. Injected noise is restricted to channels
   whose CB answer is known in closed form:

   * quax's depolarizing channel with rate g on a D-dimensional gate
     body has every non-identity Pauli fidelity equal to
     f = exp(-g * D^2 / (D^2 - 1)) (verified numerically against the
     channel's superoperator), so its process infidelity is
     (D^2 - 1) / D^2 * (1 - f).
   * For a stochastic Pauli channel, the process infidelity is the
     total probability of a non-identity Pauli error.
   * Readout (SPAM) error only rescales the decay amplitude, so it
     must not show up as process infidelity.

   Tolerances are a multiple of the reported uncertainty (ufloat .s),
   with the RNGs seeded so the runs are reproducible.

`CB1` is the True-Q-backed protocol and needs `trueq` to run, so it is
not tested here; only the trueq-free `compute_cycle_infidelity1` helper
is, against a stand-in collection.
"""
import contextlib
import io
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from uncertainties import ufloat, unumpy

import qcal.settings as settings
from qcal.backend.emulator import Emulator
from qcal.benchmarking.cb import (
    CB,
    _abbreviate_pauli,
    _decay_array,
    _fit_decay_curve,
    _mcm_layout,
    _mcm_polarization_and_infidelity,
    _mean_sem,
    _polarization_and_infidelity,
    _propagate_sign,
    _shot_noise_sem,
    compute_cycle_infidelity,
    compute_cycle_infidelity1,
)
from qcal.circuit import Circuit, Cycle
from qcal.config import Config
from qcal.fitting.fit import FitExponential
from qcal.gates.single_qubit import SX, H, Id, Meas, S, X
from qcal.gates.two_qubit import CNOT, CZ
from qcal.qpu.qpu import QPU
from qcal.results import PerShotResults
from qcal.simulation.error_models import (
    CustomErrorModel,
    DepolarizingNoise,
)
from qcal.simulation.simulators import DensityMatrixSimulator

EXAMPLE_CONFIG_PATH = str(
    Path(__file__).resolve().parents[1] / 'examples' / 'config' /
    'config.yaml'
)

# Number of reported standard deviations allowed between a recovered
# infidelity and its known value. The reported uncertainty was checked
# to be roughly calibrated (|z| <= ~1.2 over several seeds at the run
# sizes used here), so 4 sigma is a comfortable margin.
N_SIGMA = 4


def _depolarizing_infidelity(rate, dim):
    """Process infidelity of quax's depolarizing channel.

    Args:
        rate (float): depolarizing rate passed to DepolarizingNoise.
        dim (int): Hilbert-space dimension of the gate body (2 or 4).

    Returns:
        float: (dim^2 - 1) / dim^2 * (1 - exp(-rate dim^2 / (dim^2 - 1))).
    """
    d2 = dim**2
    return (d2 - 1) / d2 * (1 - np.exp(-rate * d2 / (d2 - 1)))


@pytest.fixture(autouse=True)
def _seed_rngs():
    """Seed the RNGs used for Pauli sampling and shot sampling."""
    random.seed(1234)
    np.random.seed(1234)


# ---------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------


class TestComputeCycleInfidelity:
    """compute_cycle_infidelity: (d^2-1)/d^2 * (1 - f_D / f_ref)."""

    def test_equal_polarizations_give_zero(self):
        e = compute_cycle_infidelity(
            ufloat(0.97, 0.01), ufloat(0.97, 0.01), n_qubits=2
        )
        assert e.n == pytest.approx(0.0)

    def test_known_single_qubit_value(self):
        e = compute_cycle_infidelity(
            ufloat(0.96, 0.0), ufloat(0.98, 0.0), n_qubits=1
        )
        assert e.n == pytest.approx(0.75 * (1 - 0.96 / 0.98))

    def test_perfect_reference_reduces_to_dressed_infidelity(self):
        f_D = ufloat(0.9, 0.01)
        e = compute_cycle_infidelity(f_D, ufloat(1.0, 0.0), n_qubits=2)
        assert e.n == pytest.approx(15 / 16 * 0.1)
        assert e.s == pytest.approx(15 / 16 * 0.01)


class TestComputeCycleInfidelity1:
    """compute_cycle_infidelity1 only touches `.labels` and
    `.fit(analyze_dim=2)[0].e_F.{val,std}` of a True-Q
    CircuitCollection, so a minimal stand-in suffices.
    """

    def test_single_qubit_known_value(self):
        # F_D = 0.97, F_ref = 0.99, d = 2:
        # f_D = (4 * 0.97 - 1) / 3 = 0.96
        # f_ref = (4 * 0.99 - 1) / 3 = 0.98666...
        # e_C = 3/4 * (1 - f_D / f_ref) = 0.0202702...
        val, err = compute_cycle_infidelity1(
            _FakeCollection((0,), 0.03, 0.0),
            _FakeCollection((0,), 0.01, 0.0),
        )
        assert val == pytest.approx(0.75 * (1 - 0.96 / (2.96 / 3)))
        assert err == 0.0

    def test_two_qubit_matches_compute_cycle_infidelity(self):
        # Rounded to the order of the error, the result must agree
        # with the ufloat-based helper fed the converted polarizations.
        val, err = compute_cycle_infidelity1(
            _FakeCollection((0, 1), 0.05, 0.002),
            _FakeCollection((0, 1), 0.02, 0.001),
        )
        f_D = (16 * ufloat(0.95, 0.002) - 1) / 15
        f_ref = (16 * ufloat(0.98, 0.001) - 1) / 15
        expected = compute_cycle_infidelity(f_D, f_ref, n_qubits=2)
        assert val == pytest.approx(expected.n, abs=err)
        assert err == pytest.approx(expected.s, rel=0.1)
        assert (val, err) == (0.031, 0.0023)

    def test_identical_collections_give_zero(self):
        val, err = compute_cycle_infidelity1(
            _FakeCollection((0, 1), 0.02, 0.001),
            _FakeCollection((0, 1), 0.02, 0.001),
        )
        assert val == 0.0
        assert err > 0.0


class TestMeanSem:

    def test_empty_is_nan(self):
        m = _mean_sem([], n_shots=1000)
        assert np.isnan(m.n)
        assert np.isnan(m.s)

    def test_single_value_has_unknown_error(self):
        # One randomization: no spread to estimate the error from
        m = _mean_sem([0.7], n_shots=1000)
        assert m.n == 0.7
        assert np.isnan(m.s)

    def test_mean_and_standard_error(self):
        # std(ddof=1) of [1, 3] is sqrt(2); SEM = sqrt(2) / sqrt(2).
        m = _mean_sem([1.0, 3.0], n_shots=1000)
        assert m.n == pytest.approx(2.0)
        assert m.s == pytest.approx(1.0)

    def test_identical_values_get_the_shot_noise_error(self):
        # Two randomizations that both measured exactly 1.0: the
        # spread is 0, so the error is the shot-noise SEM of all
        # 2 x 1000 shots.
        m = _mean_sem([1.0, 1.0], n_shots=1000)
        assert m.n == 1.0
        assert m.s == pytest.approx(_shot_noise_sem(1.0, 2000))
        assert m.s > 0

    def test_spread_larger_than_shot_noise_is_kept(self):
        # A spread of 0.1 is far above the ~0.02 shot noise of
        # 2 x 1000 shots
        m = _mean_sem([0.2, 0.4], n_shots=1000)
        assert m.s == pytest.approx(0.1)


class TestShotNoiseSem:

    def test_zero_ev_is_the_binomial_sem(self):
        # Parities of 0 mean are +-1 with equal probability: SEM =
        # 1 / sqrt(n_shots), up to the pseudo-counts
        assert _shot_noise_sem(0.0, 10_000) == pytest.approx(
            0.01, rel=1e-3
        )

    def test_ev_of_one_is_small_but_not_zero(self):
        # With one pseudo-count per outcome, about 2 / n_shots
        assert _shot_noise_sem(1.0, 1000) == pytest.approx(
            2 / 1000, rel=0.01
        )

    def test_ev_beyond_one_is_clipped(self):
        # e.g. after readout correction
        assert _shot_noise_sem(1.05, 1000) == _shot_noise_sem(1.0, 1000)


class TestDecayArray:

    def test_order_follows_depths_and_missing_depth_is_nan(self):
        arr = _decay_array(
            [1, 2, 4], {4: [0.5, 0.7], 1: [0.9]}, n_shots=1000
        )
        nominal = unumpy.nominal_values(arr)
        assert nominal[0] == pytest.approx(0.9)
        assert np.isnan(nominal[1])
        assert nominal[2] == pytest.approx(0.6)


class TestFitDecayCurve:

    def test_recovers_known_decay_rate(self):
        depths = np.array([1., 2., 4., 8., 16.])
        rng = np.random.default_rng(0)
        evs = 0.9 * 0.97**depths + rng.normal(0, 1e-4, depths.size)
        decay = np.array([ufloat(v, 1e-4) for v in evs])

        fit, f = _fit_decay_curve(depths, decay, 'Pauli X', 'interleaved')

        assert isinstance(fit, FitExponential)
        assert f.n == pytest.approx(0.97, abs=5 * f.s + 1e-4)
        assert 0 < f.s < 1e-3

    def test_perfect_decay_is_fit_with_an_uncertainty(self):
        # A noiseless Pauli: exactly 1 at every depth, with the
        # shot-noise SEM of 1000 shots. lmfit reports no error bars
        # for an exact fit, so the uncertainty is computed directly.
        depths = np.array([2., 4., 8.])
        sem = _shot_noise_sem(1.0, 1000)
        decay = np.array([ufloat(1.0, sem)] * 3)

        fit, f = _fit_decay_curve(depths, decay, 'Pauli X', 'interleaved')

        assert fit is not None
        assert f.n == pytest.approx(1.0, abs=1e-9)
        assert 0 < f.s < 1e-3

    def test_nan_entries_are_dropped_before_fitting(self):
        depths = np.array([1., 2., 4., 8.])
        evs = 0.95**depths
        evs[1] += 1e-4
        decay = np.array([
            ufloat(evs[0], 0.01), ufloat(np.nan, np.nan),
            ufloat(evs[2], 0.01), ufloat(evs[3], 0.01),
        ])
        fit, f = _fit_decay_curve(depths, decay, 'Pauli X', 'interleaved')
        assert fit is not None
        assert f.n == pytest.approx(0.95, abs=1e-3)

    def test_fewer_than_two_valid_points_returns_none(self):
        depths = np.array([1., 2., 4.])
        decay = np.array([
            ufloat(0.9, 0.01), ufloat(np.nan, np.nan),
            ufloat(np.nan, np.nan),
        ])
        assert _fit_decay_curve(
            depths, decay, 'Pauli X', 'interleaved'
        ) == (None, None)


class TestPolarizationAndInfidelity:

    def test_single_qubit(self):
        pol, e_F = _polarization_and_infidelity(
            [ufloat(0.97, 0.01), ufloat(0.98, 0.01), ufloat(0.99, 0.01)],
            n_qubits=1,
        )
        assert pol.n == pytest.approx(0.98)
        assert e_F.n == pytest.approx(0.75 * 0.02)

    def test_two_qubit(self):
        _, e_F = _polarization_and_infidelity(
            [ufloat(0.96, 0.0)] * 15, n_qubits=2
        )
        assert e_F.n == pytest.approx(15 / 16 * 0.04)


class TestPropagateSign:
    """Hand-computed signs. For CZ, G(XI) = XZ; with depth 2 the
    effective Pauli at twirl position i is G(S) iff i is odd.
    """

    def test_identity_twirls_give_plus_one(self):
        twirls = [('I', 'I')] * 3
        assert _propagate_sign(
            ('X', 'I'), twirls, Cycle({CZ(0, 1)}), 2
        ) == 1

    def test_leading_twirl_anticommuting_with_decay_flips_sign(self):
        twirls = [('Z', 'I'), ('I', 'I'), ('I', 'I')]
        assert _propagate_sign(
            ('X', 'I'), twirls, Cycle({CZ(0, 1)}), 2
        ) == -1

    def test_middle_twirl_sees_conjugated_pauli(self):
        # Middle twirl sees G(XI) = XZ: IX anticommutes with it ...
        twirls = [('I', 'I'), ('I', 'X'), ('I', 'I')]
        assert _propagate_sign(
            ('X', 'I'), twirls, Cycle({CZ(0, 1)}), 2
        ) == -1
        # ... while IZ commutes with it.
        twirls = [('I', 'I'), ('I', 'Z'), ('I', 'I')]
        assert _propagate_sign(
            ('X', 'I'), twirls, Cycle({CZ(0, 1)}), 2
        ) == 1

    def test_two_anticommuting_twirls_cancel(self):
        twirls = [('Z', 'I'), ('I', 'I'), ('Y', 'I')]
        assert _propagate_sign(
            ('X', 'I'), twirls, Cycle({CZ(0, 1)}), 2
        ) == 1


# ---------------------------------------------------------------------
# Construction / validation
# ---------------------------------------------------------------------


class TestCBConstruction:

    def test_depths_are_sorted(self, config):
        cb = CB(Emulator, config, Cycle({CZ(0, 1)}), [8, 2, 4])
        assert cb._circuit_depths == [2, 4, 8]

    @pytest.mark.parametrize('depths', [[0, 2, 4], [-2, 2], []])
    def test_non_positive_or_empty_depths_are_rejected(
        self, config, depths
    ):
        with pytest.raises(ValueError, match='positive integers'):
            CB(Emulator, config, Cycle({CZ(0, 1)}), depths)

    def test_non_identity_depth_is_rejected(self, config):
        with pytest.raises(ValueError, match='not the identity'):
            CB(Emulator, config, Cycle({X(0)}), [1])

    def test_non_multiple_depth_is_checked_too(self, config):
        # X^2 = I, but X^3 = X: depth 3 is not a multiple of 2, so it
        # must be explicitly checked and rejected.
        with pytest.raises(ValueError, match='not the identity'):
            CB(Emulator, config, Cycle({X(0)}), [2, 3])

    def test_targeted_decay_of_wrong_length_is_rejected(self, config):
        with pytest.raises(ValueError, match='length'):
            CB(
                Emulator, config, Cycle({CZ(0, 1)}), [2],
                targeted_decays=['XYZ'],
            )

    def test_targeted_decay_with_invalid_character_is_rejected(
        self, config
    ):
        with pytest.raises(ValueError, match='invalid characters'):
            CB(
                Emulator, config, Cycle({CZ(0, 1)}), [2],
                targeted_decays=['XA'],
            )

    def test_targeted_decays_are_upper_cased(self, config):
        cb = CB(
            Emulator, config, Cycle({CZ(0, 1)}), [2],
            targeted_decays=['xz', 'iy'],
        )
        assert cb._targeted_decays == ['XZ', 'IY']

    def test_analyze_subsystems_requires_a_cycle(self, config):
        circuit = Circuit([Cycle({CZ(0, 1)}), Cycle({CZ(0, 1)})])
        with pytest.raises(ValueError, match='requires cycle_or_circuit'):
            CB(Emulator, config, circuit, [1], analyze_subsystems=True)

    def test_analyze_subsystems_requires_two_gates(self, config):
        with pytest.raises(ValueError, match='at least two gates'):
            CB(
                Emulator, config, Cycle({CZ(0, 1)}), [2],
                analyze_subsystems=True,
            )

    def test_subsystems_default_to_full_register(self, config):
        cb = CB(Emulator, config, Cycle({CZ(0, 1)}), [2])
        assert cb.subsystems == [(0, 1)]

    def test_subsystems_include_each_gate_body(self, config):
        cb = CB(
            Emulator, config, Cycle({CZ(0, 1), CZ(2, 3)}), [2],
            analyze_subsystems=True,
        )
        assert cb.subsystems[0] == (0, 1, 2, 3)
        assert sorted(cb.subsystems[1:]) == [(0, 1), (2, 3)]

    def test_custom_subsystems_follow_the_full_register(self, config):
        cb = CB(
            Emulator, config, Cycle({CZ(0, 1), CZ(2, 3), X(4)}), [2],
            analyze_subsystems=[(0, 1, 2, 3), (4,)],
        )
        # The full register is always first, then the listed
        # subsystems in order. The individual CZs are not analyzed,
        # since they were not listed.
        assert cb.subsystems == [(0, 1, 2, 3, 4), (0, 1, 2, 3), (4,)]

    def test_custom_subsystem_of_several_gates_is_a_subcycle(self, config):
        cb = CB(
            Emulator, config, Cycle({CZ(0, 1), CZ(2, 3), X(4)}), [2],
            analyze_subsystems=[(0, 1, 2, 3)],
        )
        # CZ(0, 1) and CZ(2, 3) together
        assert cb._subsystem_gate_names[(0, 1, 2, 3)] == 'Subcycle'

    def test_custom_subsystem_of_one_gate_is_named_after_it(self, config):
        cb = CB(
            Emulator, config, Cycle({CZ(0, 1), CZ(2, 3), X(4)}), [2],
            analyze_subsystems=[(0, 1), (4,)],
        )
        assert cb._subsystem_gate_names[(0, 1)] == 'CZ'
        assert cb._subsystem_gate_names[(4,)] == 'X'

    def test_custom_subsystem_qubit_order_does_not_matter(self, config):
        cb = CB(
            Emulator, config, Cycle({CZ(0, 1), CZ(2, 3), X(4)}), [2],
            analyze_subsystems=[(2, 3, 0, 1)],
        )
        # Stored sorted, as (0, 1, 2, 3)
        assert cb.subsystems == [(0, 1, 2, 3, 4), (0, 1, 2, 3)]

    def test_single_qubit_custom_subsystem_can_be_an_int(self, config):
        cb = CB(
            Emulator, config, Cycle({CZ(0, 1), CZ(2, 3), X(4)}), [2],
            analyze_subsystems=[4],
        )
        assert cb.subsystems == [(0, 1, 2, 3, 4), (4,)]

    def test_duplicate_custom_subsystems_are_added_once(self, config):
        cb = CB(
            Emulator, config, Cycle({CZ(0, 1), CZ(2, 3), X(4)}), [2],
            analyze_subsystems=[(0, 1), (1, 0)],
        )
        assert cb.subsystems == [(0, 1, 2, 3, 4), (0, 1)]

    def test_listing_the_full_register_does_not_duplicate_it(self, config):
        cb = CB(
            Emulator, config, Cycle({CZ(0, 1), CZ(2, 3)}), [2],
            analyze_subsystems=[(0, 1, 2, 3)],
        )
        # The full register is always analyzed, and only once
        assert cb.subsystems == [(0, 1, 2, 3)]

    def test_custom_subsystems_must_not_cut_a_gate(self, config):
        # (0, 1, 2) holds all of CZ(0, 1) but only half of CZ(2, 3)
        with pytest.raises(ValueError, match='smallest subsystem'):
            CB(
                Emulator, config, Cycle({CZ(0, 1), CZ(2, 3)}), [2],
                analyze_subsystems=[(0, 1, 2)],
            )

    def test_custom_subsystems_must_be_in_the_cycle(self, config):
        # The cycle does not act on qubit 5
        with pytest.raises(ValueError, match='does not act on'):
            CB(
                Emulator, config, Cycle({CZ(0, 1), CZ(2, 3)}), [2],
                analyze_subsystems=[(0, 1, 5)],
            )

    def test_custom_subsystems_require_a_cycle(self, config):
        circuit = Circuit([Cycle({CZ(0, 1)}), Cycle({CZ(0, 1)})])
        with pytest.raises(ValueError, match='requires cycle_or_circuit'):
            CB(Emulator, config, circuit, [1], analyze_subsystems=[(0, 1)])

    def test_experiments_follow_include_ref_cycle(self, config):
        cb = CB(Emulator, config, Cycle({CZ(0, 1)}), [2])
        assert list(cb.fit) == ['interleaved']
        cb = CB(
            Emulator, config, Cycle({CZ(0, 1)}), [2],
            include_ref_cycle=True,
        )
        assert list(cb.fit) == ['interleaved', 'reference']

    def test_reference_infidelity_is_nan_before_analysis(self, config):
        cb = CB(Emulator, config, Cycle({CZ(0, 1)}), [2])
        assert np.isnan(cb.reference_infidelity)
        assert np.isnan(cb.dressed_infidelity)
        assert cb.subsystem_summary is None


# ---------------------------------------------------------------------
# Circuit generation
# ---------------------------------------------------------------------


class TestCBGenerateCircuits:

    def test_circuit_count_and_metadata(self, config):
        depths, n_rand = [2, 4], 3
        cb = CB(
            Emulator, config, Cycle({CZ(0, 1)}), depths,
            n_randomizations=n_rand,
            targeted_decays=['ZZ', 'XI', 'IZ'],
        )
        cb.generate_circuits()
        circuits = cb.circuits

        # Greedy QWC grouping (heaviest first): {ZZ, IZ} and {XI}.
        groups = {
            ''.join(g.measurement_basis): sorted(
                ''.join(p) for p in g.paulis
            )
            for g in cb._pauli_groups
        }
        assert groups == {'ZZ': ['IZ', 'ZZ'], 'XI': ['XI']}

        assert circuits.n_circuits == len(groups) * len(depths) * n_rand
        assert set(circuits['experiment']) == {'interleaved'}
        assert set(circuits['measurement_basis']) == {'ZZ', 'XI'}
        assert sorted(set(circuits['depth'])) == depths
        assert sorted(set(circuits['randomization'])) == [0, 1, 2]
        for _, row in circuits._df.iterrows():
            assert len(row['twirl_strings']) == row['depth'] + 1
            assert len(row['group_signs']) == len(row['group_paulis'])
            assert set(row['group_signs']) <= {1, -1}
            assert sorted(row['group_paulis']) == (
                groups[row['measurement_basis']]
            )

    def test_all_paulis_used_when_n_decays_exceeds_4n_minus_1(
        self, config
    ):
        cb = CB(
            Emulator, config, Cycle({X(0)}), [2], n_decays=20,
            n_randomizations=1,
        )
        cb.generate_circuits()
        paulis = sorted(
            p for ps in cb.circuits['group_paulis'] for p in ps
        )
        # The identity is dropped; X, Y, Z each get their own basis.
        assert paulis == ['X', 'Y', 'Z']
        assert sorted(cb.circuits['measurement_basis']) == ['X', 'Y', 'Z']

    def test_interleaved_circuit_structure(self, config):
        depth = 4
        cb = CB(
            Emulator, config, Cycle({CZ(0, 1)}), [depth],
            n_randomizations=2, targeted_decays=['XY'],
        )
        cb.generate_circuits()

        for circuit in cb.circuits['circuit']:
            cycles = circuit.cycles
            barriers = [c for c in cycles if c.is_barrier]
            gates = _gate_names_per_cycle(circuit)

            # prep | B | twirl | B | (CZ | twirl | B) x depth | rot | M
            assert len(barriers) == depth + 2
            assert sum(names == ['CZ'] for names in gates) == depth
            assert gates[-1] == ['Meas', 'Meas']
            # X and Y prep/measurement are non-trivial basis changes
            # on both qubits.
            assert len(gates[0]) == 2
            assert len(gates[-2]) == 2
            assert circuit.qubits == (0, 1)

    def test_reference_circuits_never_contain_the_cycle(self, config):
        depth = 2
        cb = CB(
            Emulator, config, Cycle({CZ(0, 1)}), [depth],
            n_randomizations=2, targeted_decays=['ZX'],
            include_ref_cycle=True,
        )
        cb.generate_circuits()
        df = cb.circuits._df

        assert sorted(set(df['experiment'])) == ['interleaved', 'reference']
        assert (df['experiment'] == 'reference').sum() == 2
        for _, row in df.iterrows():
            gates = _gate_names_per_cycle(row['circuit'])
            n_cz = sum(names == ['CZ'] for names in gates)
            barriers = sum(c.is_barrier for c in row['circuit'].cycles)
            assert barriers == depth + 2
            if row['experiment'] == 'reference':
                assert n_cz == 0
            else:
                assert n_cz == depth

    def test_zxzxz_decomposition_structure(self, config):
        # Each of the depth + 1 twirl layers (with the state prep
        # merged into the first and the basis change merged into the
        # last) becomes one 5-cycle Rz-X90-Rz-X90-Rz block; only the
        # inner twirls are followed by a barrier.
        depth = 4
        cb = CB(
            Emulator, config, Cycle({CZ(0, 1)}), [depth],
            n_randomizations=2, targeted_decays=['XY', 'ZI'],
            decompose_to_zxzxz=True,
        )
        cb.generate_circuits()

        for circuit in cb.circuits['circuit']:
            gates = _gate_names_per_cycle(circuit)
            names = {n for cycle in gates for n in cycle}
            assert names == {'Rz', 'X90', 'CZ', 'Meas'}
            assert sum(c == ['CZ'] for c in gates) == depth
            assert len(gates) == 5 * (depth + 1) + depth + 1
            assert gates[:5] == [
                ['Rz', 'Rz'], ['X90', 'X90'], ['Rz', 'Rz'],
                ['X90', 'X90'], ['Rz', 'Rz'],
            ]
            assert gates[-1] == ['Meas', 'Meas']
            assert sum(
                c.is_barrier for c in circuit.cycles
            ) == depth - 1

    def test_measured_qubits_restrict_decays_to_iz(self, config):
        cb = CB(
            Emulator, config, Cycle({Meas(0)}), [1, 2], n_decays=50,
            n_randomizations=1,
        )
        cb.generate_circuits()
        assert cb._measured_qubits == frozenset({0})
        paulis = {p for ps in cb.circuits['group_paulis'] for p in ps}
        assert paulis == {'Z'}

    @pytest.mark.parametrize('n_decays', [1, 5, 14])
    def test_random_decays_are_distinct_and_non_identity(
        self, config, n_decays
    ):
        random.seed(n_decays)
        cb = CB(
            Emulator, config, Cycle({CZ(0, 1)}), [2], n_decays=n_decays,
            n_randomizations=1,
        )
        cb.generate_circuits()
        paulis = {p for ps in cb.circuits['group_paulis'] for p in ps}
        assert len(paulis) == n_decays
        assert 'II' not in paulis

    @pytest.mark.parametrize('n_decays', [15, 100])
    def test_all_paulis_used_once_n_decays_reaches_available(
        self, config, n_decays
    ):
        cb = CB(
            Emulator, config, Cycle({CZ(0, 1)}), [2], n_decays=n_decays,
            n_randomizations=1,
        )
        cb.generate_circuits()
        paulis = {p for ps in cb.circuits['group_paulis'] for p in ps}
        assert len(paulis) == 15
        assert 'II' not in paulis

    def test_measured_qubit_caps_available_decays(self, config):
        # Qubit 0 measured mid-cycle: only I/Z there, so 2 * 4 - 1 = 7
        # non-identity decays exist, and asking for more uses them all.
        cb = CB(
            Emulator, config, Cycle({Meas(0), X(1)}), [2], n_decays=7,
            n_randomizations=1,
        )
        cb.generate_circuits()
        paulis = {p for ps in cb.circuits['group_paulis'] for p in ps}
        assert len(paulis) == 7
        assert all(p[0] in 'IZ' for p in paulis)


# ---------------------------------------------------------------------
# Sign propagation, end to end on noiseless data
# ---------------------------------------------------------------------


class TestCBSignsOnNoiselessData:
    """With no noise, every signed, marginalized EV must be exactly +1
    at every depth if the expected eigenstate signs are right.

    These call generate_circuits()/QPU.run()/analyze() directly and
    check the signed EVs rather than the fits: perfectly flat noiseless
    decays leave the exponential fit's uncertainty undetermined.
    """

    @pytest.mark.parametrize(
        ('cycle_or_circuit', 'depths', 'zxzxz'),
        [
            (Cycle({CZ(0, 1)}), [2, 4], False),
            (Cycle({CZ(0, 1)}), [2, 4], True),
            (Cycle({CNOT(0, 1)}), [2, 4], False),
            (Cycle({X(0)}), [2, 4], False),
            (Cycle({SX(0)}), [4, 8], False),
            (Cycle({S(0)}), [4, 8], False),
            (Cycle({CZ(0, 1), X(2)}), [2], False),
            (Circuit([Cycle({CZ(0, 1)}), Cycle({CZ(0, 1)})]), [1, 2],
             False),
        ],
        ids=[
            'CZ', 'CZ-zxzxz', 'CNOT', 'X', 'SX', 'S', 'CZ+X',
            'CZ-CZ-circuit',
        ],
    )
    def test_signed_evs_are_one(
        self, config, cycle_or_circuit, depths, zxzxz
    ):
        cb = _analyze_noiseless(
            config, cycle_or_circuit, depths, decompose_to_zxzxz=zxzxz
        )
        decays = cb.pauli_decays['interleaved']
        assert decays
        for pauli, decay in decays.items():
            assert len(decay) == len(depths)
            assert np.allclose(unumpy.nominal_values(decay), 1.0), pauli

    def test_signed_evs_are_one_for_order_three_cycle(self, config):
        circuit = Circuit([Cycle({S(0)}), Cycle({H(0)})])
        cb = _analyze_noiseless(config, circuit, [3, 6])
        for pauli, decay in cb.pauli_decays['interleaved'].items():
            assert np.allclose(unumpy.nominal_values(decay), 1.0), pauli


class TestCBInjectedPauliNoise:
    """A realistic, non-uniform two-qubit Pauli channel on the CZ.

    For a Pauli channel E(rho) = sum_k p_k P_k rho P_k, the process
    infidelity is exactly the total probability of a non-identity
    Pauli error, regardless of how it is distributed across Paulis.
    """

    PAULI_ERRORS = {'ZI': 0.004, 'IZ': 0.003, 'ZZ': 0.002, 'XX': 0.001}

    @pytest.fixture(scope='class')
    @staticmethod
    def cb():
        random.seed(2)
        np.random.seed(2)
        noise = CustomErrorModel.from_PNR(
            {CZ(0, 1): TestCBInjectedPauliNoise.PAULI_ERRORS}
        )
        cmat = np.array([[0.98, 0.02], [0.05, 0.95]])
        noise.add_readout_noise(cmat)
        cb = CB(
            Emulator, Config(EXAMPLE_CONFIG_PATH), Cycle({CZ(0, 1)}),
            [2, 4, 8], n_decays=15, n_randomizations=8, n_shots=1000,
            simulator=DensityMatrixSimulator(error_model=noise),
        )
        _quiet(cb.run)
        return cb

    def test_recovers_process_infidelity(self, cb):
        expected = sum(self.PAULI_ERRORS.values())
        e_F = cb.process_infidelity
        assert e_F.n == pytest.approx(expected, abs=N_SIGMA * e_F.s)
        assert e_F.s < 0.5 * expected

    def test_every_pauli_decay_is_fit(self, cb):
        fids = cb.pauli_fidelities['interleaved']
        assert len(fids) == 15
        assert all(np.isfinite(f.n) and f.s > 0 for f in fids.values())


class TestCBReadoutNoiseOnly:
    """SPAM-only noise: CB must report ~zero process infidelity."""

    @pytest.fixture(scope='class')
    @staticmethod
    def cb():
        random.seed(0)
        np.random.seed(0)
        cb = CB(
            Emulator, Config(EXAMPLE_CONFIG_PATH), Cycle({CZ(0, 1)}),
            [2, 4, 8], n_decays=20, n_randomizations=8, n_shots=1000,
            simulator=_simulator(),
        )
        _quiet(cb.run)
        return cb

    def test_process_infidelity_is_zero_within_uncertainty(self, cb):
        e_F = cb.process_infidelity
        assert 0 < e_F.s < 5e-3
        assert abs(e_F.n) < N_SIGMA * e_F.s

    def test_process_fidelity_is_complement(self, cb):
        assert cb.process_fidelity.n == pytest.approx(
            1 - cb.process_infidelity.n
        )
        assert cb.process_fidelity.s == pytest.approx(
            cb.process_infidelity.s
        )

    def test_all_two_qubit_paulis_are_fit(self, cb):
        # n_decays (20) > 4^2 - 1, so every non-identity Pauli is used.
        fids = cb.pauli_fidelities['interleaved']
        assert len(fids) == 15
        assert 'II' not in fids
        assert set(cb.fit['interleaved']) == set(fids)
        assert all(
            isinstance(f, FitExponential)
            for f in cb.fit['interleaved'].values()
        )

    def test_decay_amplitude_absorbs_readout_error(self, cb):
        # Readout error lowers EV(d) uniformly at every depth (A < 1)
        # rather than making it decay.
        for decay in cb.pauli_decays['interleaved'].values():
            evs = unumpy.nominal_values(decay)
            assert len(evs) == 3
            assert np.all(evs < 0.99)
            assert np.all(evs > 0.8)


class TestCBInjectedDepolarizing:
    """Joint two-qubit depolarizing noise on the CZ only."""

    RATE = 0.02

    @pytest.fixture(scope='class')
    @staticmethod
    def cb():
        random.seed(1)
        np.random.seed(1)
        cb = CB(
            Emulator, Config(EXAMPLE_CONFIG_PATH), Cycle({CZ(0, 1)}),
            [2, 4, 8], n_decays=20, n_randomizations=8, n_shots=1000,
            simulator=_simulator(two_qubit=TestCBInjectedDepolarizing.RATE),
        )
        _quiet(cb.run)
        return cb

    def test_recovers_process_infidelity(self, cb):
        expected = _depolarizing_infidelity(self.RATE, 4)
        e_F = cb.process_infidelity
        assert e_F.n == pytest.approx(expected, abs=N_SIGMA * e_F.s)
        assert e_F.s < 0.25 * expected

    def test_dressed_equals_process_without_reference(self, cb):
        assert cb.dressed_infidelity is cb.process_infidelity
        assert np.isnan(cb.reference_infidelity)

    def test_pauli_fidelities_match_depolarizing_value(self, cb):
        expected = np.exp(-self.RATE * 16 / 15)
        fids = cb.pauli_fidelities['interleaved']
        mean = sum(fids.values()) / len(fids)
        assert mean.n == pytest.approx(expected, abs=N_SIGMA * mean.s)

    def test_pauli_decays_decrease_with_depth(self, cb):
        for decay in cb.pauli_decays['interleaved'].values():
            evs = unumpy.nominal_values(decay)
            assert evs[0] > evs[-1]

    def test_loss_is_keyed_by_the_register(self, cb):
        assert cb.loss == {(0, 1): cb.process_infidelity}

    def test_subsystem_summary_has_whole_cycle_row(self, cb):
        summary = cb.subsystem_summary
        assert list(summary.columns) == [
            'Subset', 'Operation', 'Dressed Infidelity'
        ]
        assert len(summary) == 1
        assert summary['Subset'][0] == (0, 1)
        assert summary['Operation'][0] == 'CZ'
        assert summary['Dressed Infidelity'][0].endswith('%')

    def test_subsystem_infidelities_mirror_process_infidelity(self, cb):
        assert cb.subsystem_infidelities[(0, 1)].n == pytest.approx(
            cb.process_infidelity.n
        )
        assert cb.subsystem_pauli_fidelities == {'interleaved': {}}


class TestCBWithReferenceCycle:
    """Depolarizing noise on every single-qubit gate (including the
    twirls) of an X cycle. Depolarizing noise commutes with every
    gate, so the reference experiment isolates the twirl noise
    exactly and the bare infidelity is that of the X gate alone.
    """

    RATE = 0.01

    @pytest.fixture(scope='class')
    @staticmethod
    def cb():
        random.seed(2)
        np.random.seed(2)
        cb = CB(
            Emulator, Config(EXAMPLE_CONFIG_PATH), Cycle({X(0)}),
            [2, 4, 8], n_decays=20, n_randomizations=10, n_shots=1000,
            include_ref_cycle=True,
            simulator=_simulator(
                single_qubit=TestCBWithReferenceCycle.RATE
            ),
        )
        _quiet(cb.run)
        return cb

    def test_reference_infidelity_is_one_twirl_layer(self, cb):
        expected = _depolarizing_infidelity(self.RATE, 2)
        e = cb.reference_infidelity
        assert e.n == pytest.approx(expected, abs=N_SIGMA * e.s)

    def test_dressed_infidelity_is_gate_plus_twirl(self, cb):
        expected = _depolarizing_infidelity(2 * self.RATE, 2)
        e = cb.dressed_infidelity
        assert e.n == pytest.approx(expected, abs=N_SIGMA * e.s)

    def test_bare_process_infidelity_is_gate_only(self, cb):
        expected = _depolarizing_infidelity(self.RATE, 2)
        e = cb.process_infidelity
        assert e.n == pytest.approx(expected, abs=N_SIGMA * e.s)
        assert e.n < cb.dressed_infidelity.n

    def test_both_experiments_are_fit(self, cb):
        assert set(cb.pauli_fidelities) == {'interleaved', 'reference'}
        assert set(cb.pauli_fidelities['interleaved']) == {'X', 'Y', 'Z'}
        assert set(cb.pauli_fidelities['reference']) == {'X', 'Y', 'Z'}

    def test_loss_uses_integer_label_for_single_qubit(self, cb):
        assert cb.loss == {0: cb.process_infidelity}

    def test_summary_has_reference_and_bare_columns(self, cb):
        assert list(cb.subsystem_summary.columns) == [
            'Subset', 'Operation', 'Dressed Infidelity',
            'Reference Infidelity', 'Bare Infidelity',
        ]
        assert cb.subsystem_summary['Operation'][0] == 'X'

    def test_summary_saved_as_csv(self, cb, monkeypatch, tmp_path):
        monkeypatch.setattr(settings.Settings, 'save_data', True)
        monkeypatch.setattr(
            cb._data_manager, '_save_path', f'{tmp_path}/'
        )
        _quiet(cb._build_subsystem_summary)

        # The csv has a value and an uncertainty column per infidelity.
        csv = pd.read_csv(tmp_path / 'CB_summary.csv', index_col=0)
        assert list(csv.columns) == [
            'Subset', 'Operation',
            'Dressed Infidelity', 'Dressed Infidelity Uncertainty',
            'Reference Infidelity', 'Reference Infidelity Uncertainty',
            'Bare Infidelity', 'Bare Infidelity Uncertainty',
        ]
        for name, e_F in [
            ('Dressed Infidelity', cb.dressed_infidelity),
            ('Reference Infidelity', cb.reference_infidelity),
            ('Bare Infidelity', cb.process_infidelity),
        ]:
            assert csv[name][0] == pytest.approx(e_F.n)
            assert csv[f'{name} Uncertainty'][0] == pytest.approx(e_F.s)


class TestCBAnalyzeSubsystems:
    """Two disjoint CZs, each with joint depolarizing noise."""

    RATE = 0.02

    @pytest.fixture(scope='class')
    @staticmethod
    def cb():
        random.seed(3)
        np.random.seed(3)
        cb = CB(
            Emulator, Config(EXAMPLE_CONFIG_PATH),
            Cycle({CZ(0, 1), CZ(2, 3)}), [2, 4, 8], n_decays=30,
            n_randomizations=6, n_shots=1000, analyze_subsystems=True,
            simulator=_simulator(
                two_qubit=TestCBAnalyzeSubsystems.RATE
            ),
        )
        _quiet(cb.run)
        return cb

    def test_each_subsystem_recovers_its_infidelity(self, cb):
        expected = _depolarizing_infidelity(self.RATE, 4)
        for pair in [(0, 1), (2, 3)]:
            e = cb.subsystem_infidelities[pair]
            assert e.n == pytest.approx(expected, abs=N_SIGMA * e.s)

    def test_whole_cycle_is_product_channel(self, cb):
        # Process fidelity of a tensor product is the product of the
        # individual process fidelities.
        e_pair = _depolarizing_infidelity(self.RATE, 4)
        expected = 1 - (1 - e_pair)**2
        e = cb.process_infidelity
        assert e.n == pytest.approx(expected, abs=N_SIGMA * e.s)
        assert cb.subsystem_infidelities[(0, 1, 2, 3)].n == (
            pytest.approx(e.n)
        )

    def test_loss_excludes_the_whole_cycle(self, cb):
        assert set(cb.loss) == {(0, 1), (2, 3)}

    def test_subsystem_pauli_fidelities_are_local(self, cb):
        local = cb.subsystem_pauli_fidelities['interleaved']
        assert set(local) == {(0, 1), (2, 3)}
        for pair, fids in local.items():
            assert all(len(p) == 2 for p in fids)
            assert 'II' not in fids
            assert set(cb.subsystem_fit['interleaved'][pair]) == set(fids)
            assert set(
                cb.subsystem_pauli_decays['interleaved'][pair]
            ) == set(fids)
        # The whole-cycle set stays exactly the sampled 4-qubit Paulis.
        assert all(
            len(p) == 4 for p in cb.pauli_fidelities['interleaved']
        )

    def test_summary_has_one_row_per_subsystem(self, cb):
        summary = cb.subsystem_summary
        assert list(summary['Subset']) == cb.subsystems
        assert list(summary['Operation']) == ['Cycle', 'CZ', 'CZ']

    def test_shared_local_pattern_pooled_once_per_circuit(self):
        # 'XZII' and 'XZZI' are measured from the same circuits and share
        # the local pattern 'XZ' on (0, 1): each circuit's EV must be
        # pooled once, not once per group member.
        n_randomizations = 3
        cb = CB(
            Emulator, Config(EXAMPLE_CONFIG_PATH),
            Cycle({CZ(0, 1), CZ(2, 3)}), [2],
            n_randomizations=n_randomizations, n_shots=10,
            targeted_decays=['XZII', 'XZZI'], analyze_subsystems=True,
        )
        pooled = {}
        fit_subsystem_decays = cb._fit_subsystem_decays

        def capture(experiment, depths, subsystem_local_evs):
            pooled[experiment] = subsystem_local_evs
            return fit_subsystem_decays(
                experiment, depths, subsystem_local_evs
            )

        cb._fit_subsystem_decays = capture
        _quiet(cb.run)

        assert len(cb._pauli_groups) == 1
        evs = pooled['interleaved'][(0, 1)][('X', 'Z')][2]
        assert len(evs) == n_randomizations


class TestCBCustomSubsystems:
    """CB of the cycle {CZ(0, 1), X(2), X(3)}.

    Simulated with 2% depolarizing noise on the CZ only; the X gates
    and readout are noiseless. Run with
    analyze_subsystems=[(0, 1, 2), 3], i.e. CZ(0, 1) and X(2) analyzed
    together as one subcycle, and X(3) on its own.

    Every Pauli supported only on the noiseless X gates measures
    exactly 1 in every randomization, so these tests also check that
    such Paulis are kept (their error is the shot-noise SEM).
    """

    CZ_DEPOLARIZING_RATE = 0.02

    @pytest.fixture(scope='class')
    @staticmethod
    def cb():
        random.seed(4)
        np.random.seed(4)
        noise = DepolarizingNoise(
            single_qubit=0.0,
            two_qubit=TestCBCustomSubsystems.CZ_DEPOLARIZING_RATE,
        )
        cb = CB(
            Emulator, Config(EXAMPLE_CONFIG_PATH),
            cycle_or_circuit=Cycle({CZ(0, 1), X(2), X(3)}),
            circuit_depths=[2, 4, 8],
            n_decays=30,
            n_randomizations=6,
            n_shots=1000,
            analyze_subsystems=[(0, 1, 2), 3],
            simulator=DensityMatrixSimulator(error_model=noise),
        )
        _quiet(cb.run)
        return cb

    def test_subcycle_infidelity_is_the_cz_infidelity(self, cb):
        # X(2) is noiseless, so the subcycle's only error is the CZ's.
        # The process fidelity of (CZ noise) x (no noise) is that of
        # the CZ noise alone.
        expected = _depolarizing_infidelity(
            self.CZ_DEPOLARIZING_RATE, dim=4
        )
        e_F = cb.subsystem_infidelities[(0, 1, 2)]
        assert e_F.n == pytest.approx(expected, abs=N_SIGMA * e_F.s)

    def test_noiseless_x_is_kept_with_zero_infidelity(self, cb):
        # X(3) has no noise, so its 'X', 'Y' and 'Z' decays are exactly
        # 1 at every depth. They must still be fit, not dropped.
        assert set(cb.subsystem_pauli_fidelities['interleaved'][(3,)]) == {
            'X', 'Y', 'Z'
        }
        assert cb.subsystem_infidelities[(3,)].n == pytest.approx(
            0, abs=1e-3
        )

    def test_subsystem_pauli_fidelities_are_keyed_by_local_paulis(
        self, cb
    ):
        local = cb.subsystem_pauli_fidelities['interleaved']
        assert set(local) == {(0, 1, 2), (3,)}
        # e.g. 'XZI' on qubits (0, 1, 2), and 'X' on qubit 3
        assert all(len(pauli) == 3 for pauli in local[(0, 1, 2)])
        assert all(len(pauli) == 1 for pauli in local[(3,)])

    def test_summary_table_rows(self, cb):
        summary = cb.subsystem_summary
        assert list(summary['Subset']) == [(0, 1, 2, 3), (0, 1, 2), (3,)]
        assert list(summary['Operation']) == ['Cycle', 'Subcycle', 'X']

    def test_loss_has_one_entry_per_custom_subsystem(self, cb):
        # The full register is not included, and a single-qubit
        # subsystem is keyed by its qubit (an int)
        assert set(cb.loss) == {(0, 1, 2), 3}


class TestCBAddSubsystems:
    """Two identical CB runs of the cycle {CZ(0, 1), X(2), X(3)}.

    Both use the same seed, settings and noise (2% depolarizing on the
    CZ only; the X gates and readout are noiseless), so they measure
    exactly the same data:
      - cb_upfront: analyze_subsystems=[(0, 1, 2), 3] passed to CB.
      - cb_added: analyze_subsystems=False, then, after run(),
        add_subsystems([(0, 1, 2), 3]).
    Adding the subsystems after the run must give the same results as
    passing them upfront.
    """

    @pytest.fixture(scope='class')
    @staticmethod
    def cb_upfront():
        random.seed(6)
        np.random.seed(6)
        noise = DepolarizingNoise(single_qubit=0.0, two_qubit=0.02)
        cb = CB(
            Emulator, Config(EXAMPLE_CONFIG_PATH),
            cycle_or_circuit=Cycle({CZ(0, 1), X(2), X(3)}),
            circuit_depths=[2, 4],
            n_decays=10,
            n_randomizations=2,
            n_shots=200,
            analyze_subsystems=[(0, 1, 2), 3],
            simulator=DensityMatrixSimulator(error_model=noise),
        )
        _quiet(cb.run)
        return cb

    @pytest.fixture(scope='class')
    @staticmethod
    def cb_added():
        random.seed(6)
        np.random.seed(6)
        noise = DepolarizingNoise(single_qubit=0.0, two_qubit=0.02)
        cb = CB(
            Emulator, Config(EXAMPLE_CONFIG_PATH),
            cycle_or_circuit=Cycle({CZ(0, 1), X(2), X(3)}),
            circuit_depths=[2, 4],
            n_decays=10,
            n_randomizations=2,
            n_shots=200,
            analyze_subsystems=False,
            simulator=DensityMatrixSimulator(error_model=noise),
        )
        _quiet(cb.run)
        _quiet(lambda: cb.add_subsystems([(0, 1, 2), 3], plot=False))
        return cb

    def test_same_subsystems(self, cb_upfront, cb_added):
        assert cb_added.subsystems == [(0, 1, 2, 3), (0, 1, 2), (3,)]
        assert cb_upfront.subsystems == cb_added.subsystems

    def test_same_subsystem_infidelities(self, cb_upfront, cb_added):
        for s in [(0, 1, 2), (3,)]:
            assert cb_added.subsystem_infidelities[s].n == (
                pytest.approx(cb_upfront.subsystem_infidelities[s].n)
            )

    def test_same_summary_table(self, cb_upfront, cb_added):
        assert list(cb_added.subsystem_summary['Operation']) == [
            'Cycle', 'Subcycle', 'X'
        ]
        assert list(cb_added.subsystem_summary['Operation']) == list(
            cb_upfront.subsystem_summary['Operation']
        )

    def test_same_whole_cycle_infidelity(self, cb_upfront, cb_added):
        # Re-analyzing must not change the whole-cycle result
        assert cb_added.process_infidelity.n == pytest.approx(
            cb_upfront.process_infidelity.n
        )

    def test_adding_an_analyzed_subsystem_again_does_nothing(
        self, cb_added
    ):
        _quiet(lambda: cb_added.add_subsystems([(0, 1, 2)], plot=False))
        assert cb_added.subsystems == [(0, 1, 2, 3), (0, 1, 2), (3,)]

    def test_requires_a_run(self, config):
        cb = CB(Emulator, config, Cycle({CZ(0, 1), CZ(2, 3)}), [2])
        # run() was not called
        with pytest.raises(RuntimeError, match='run'):
            cb.add_subsystems([(0, 1)])

    def test_rejects_all_if_any_subsystem_is_invalid(self, config):
        cb = CB(Emulator, config, Cycle({CZ(0, 1), CZ(2, 3)}), [2])
        # (0, 1) is valid, but (0, 1, 2) cuts CZ(2, 3) in half
        with pytest.raises(ValueError, match='smallest subsystem'):
            cb.add_subsystems([(0, 1), (0, 1, 2)])
        # Neither was added
        assert cb.subsystems == [(0, 1, 2, 3)]

    def test_requires_a_cycle(self, config):
        # A two-cycle Circuit, not a single Cycle
        circuit = Circuit([Cycle({CZ(0, 1)}), Cycle({CZ(0, 1)})])
        cb = CB(Emulator, config, circuit, [1])
        with pytest.raises(ValueError, match='requires cycle_or_circuit'):
            cb.add_subsystems([(0, 1)])


class TestCBReadoutCorrection:
    """Symmetric readout bit flips on two disjoint, depolarized CZs.

    The Emulator does not randomize readout, but a symmetric confusion
    matrix is already the stochastic bit-flip channel randomized
    readout produces, so the correction is exact: a weight-k Pauli's
    EV is attenuated by (1 - 2 * FLIP)^k at every depth.
    """

    FLIP = 0.05
    RATE = 0.02

    @pytest.fixture(scope='class')
    @staticmethod
    def cb():
        random.seed(5)
        np.random.seed(5)
        noise = DepolarizingNoise(
            single_qubit=0.0, two_qubit=TestCBReadoutCorrection.RATE
        )
        flip = TestCBReadoutCorrection.FLIP
        noise.add_readout_noise(
            np.array([[1 - flip, flip], [flip, 1 - flip]])
        )
        cb = CB(
            Emulator, Config(EXAMPLE_CONFIG_PATH),
            Cycle({CZ(0, 1), CZ(2, 3)}), [2, 4, 8], n_decays=20,
            n_randomizations=6, n_shots=2000, analyze_subsystems=True,
            readout_correction=True,
            simulator=DensityMatrixSimulator(error_model=noise),
        )
        _quiet(cb.run)
        return cb

    def test_readout_results_cover_every_qubit(self, cb):
        results = cb.readout_results
        assert results is not None
        assert results.n_qudits == 4
        assert results.n_shots == 2000

    def test_readout_scale_matches_flip_rate(self, cb):
        for positions in [(0,), (1, 3), (0, 1, 2, 3)]:
            expected = (1 - 2 * self.FLIP) ** len(positions)
            assert cb._readout_scale(positions) == pytest.approx(
                expected, abs=0.03
            )

    def test_fit_amplitudes_are_near_one(self, cb):
        amplitudes = [
            fit.fit_params['a'].value
            for fit in cb.fit['interleaved'].values()
        ] + [
            fit.fit_params['a'].value
            for fits in cb.subsystem_fit['interleaved'].values()
            for fit in fits.values()
        ]
        assert amplitudes
        assert np.allclose(amplitudes, 1.0, atol=0.08)

    def test_pauli_fidelities_are_unchanged(self, cb):
        corrected = dict(cb.pauli_fidelities['interleaved'])
        readout_results = cb._readout_results
        try:
            cb._readout_results = None
            cb._readout_scales = {}
            cb.analyze()
            for pauli, f in cb.pauli_fidelities['interleaved'].items():
                assert f.n == pytest.approx(corrected[pauli].n, abs=1e-6)
        finally:
            cb._readout_results = readout_results
            cb._readout_scales = {}
            cb.analyze()

    def test_recovers_subsystem_infidelities(self, cb):
        expected = _depolarizing_infidelity(self.RATE, 4)
        for pair in [(0, 1), (2, 3)]:
            e = cb.subsystem_infidelities[pair]
            assert e.n == pytest.approx(expected, abs=N_SIGMA * e.s)

    def test_disabled_by_default(self, config):
        cb = CB(
            Emulator, config, Cycle({X(0)}), [2], n_decays=1,
            n_randomizations=1, n_shots=10,
        )
        _quiet(cb.run)
        assert cb.readout_results is None
        assert cb._readout_scale((0,)) == 1.0

    def test_randomized_compiling_not_passed_to_readout(self, config):

        class RCQPU(QPU):
            def __init__(self, config, randomized_compiling=False, **kwargs):
                super().__init__(config=config, **kwargs)

        cb = CB(
            RCQPU, config, Cycle({X(0)}), [2], n_shots=10,
            readout_correction=True, randomized_compiling=True,
        )
        assert 'randomized_compiling' not in cb._qpu_kwargs

    @pytest.mark.parametrize(
        'kwargs, expected', [
            ({}, 1024), ({'n_shots': None}, 1024),
            ({'n_shots': 10}, 1024), ({'n_shots': 4096}, 4096),
        ]
    )
    def test_readout_uses_at_least_1024_shots(
        self, config, kwargs, expected
    ):
        cb = CB(
            Emulator, config, Cycle({X(0)}), [2],
            readout_correction=True, **kwargs,
        )
        assert cb._qpu_kwargs['n_shots'] == expected

    def test_warns_without_randomized_readout(self, config, caplog):
        with caplog.at_level('WARNING', logger='qcal.benchmarking.cb'):
            CB(
                Emulator, config, Cycle({X(0)}), [2],
                readout_correction=True,
            )
        assert 'randomized_readout' in caplog.text


class TestCBRunSaving:
    """CB.run() must call QPU.run(..., auto_save=False) and then save
    exactly once itself, after analysis.
    """

    def test_run_passes_auto_save_false(self, config, monkeypatch):
        calls = []
        original = Emulator.run

        def spy(self, circuits, *args, **kwargs):
            calls.append(kwargs)
            return original(self, circuits, *args, **kwargs)

        monkeypatch.setattr(Emulator, 'run', spy)
        cb = CB(
            Emulator, config, Cycle({X(0)}), [2], n_decays=1,
            n_randomizations=1, n_shots=10,
        )
        _quiet(cb.run)
        assert calls == [{'auto_save': False}]

    def test_saves_exactly_once_when_save_data_enabled(
        self, config, monkeypatch, tmp_path
    ):
        saves = []
        original = QPU.save

        def spy(self, *args, **kwargs):
            saves.append(self)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(QPU, 'save', spy)
        monkeypatch.setattr(settings.Settings, 'save_data', True)
        monkeypatch.setattr(
            settings.Settings, 'data_save_path', f'{tmp_path}/'
        )

        cb = CB(
            Emulator, config, Cycle({X(0)}), [2, 4], n_decays=3,
            n_randomizations=2, n_shots=50,
        )
        _quiet(cb.run)

        # Once, from CB.save() after analysis -- not also from inside
        # QPU.run() (which auto_save=False suppresses).
        assert saves == [cb]
        assert cb._data_manager._exp_id.endswith('_CBQ0')
        save_path = Path(cb._data_manager._save_path)
        assert save_path.is_relative_to(tmp_path)
        assert (save_path / 'circuits.qc').exists()
        assert (save_path / 'CB_decays_X_0.png').exists()


# ---------------------------------------------------------------------
# Mid-circuit measurement outcomes
# ---------------------------------------------------------------------


class TestMCMLayout:
    """_mcm_layout: which MCM layers can have their outcomes analyzed."""

    def test_layer_with_idle_qubit(self):
        layout, reason = _mcm_layout(Cycle({Meas(0), X(1)}))
        assert layout == ((0,),)
        assert reason == ''

    def test_no_measurements_gives_empty_layout(self):
        assert _mcm_layout(Cycle({CZ(0, 1)})) == ((), '')

    def test_circuit_with_two_measurement_cycles(self):
        circuit = Circuit([Cycle({Meas(0)}), Cycle({X(2)}), Cycle({Meas(1)})])
        assert _mcm_layout(circuit) == (((0,), (1,)), '')

    def test_identity_on_measured_qubit_is_allowed(self):
        circuit = Circuit([Cycle({Id(0)}), Cycle({Meas(0)})])
        assert _mcm_layout(circuit) == (((0,),), '')

    @pytest.mark.parametrize(
        'cycle_or_circuit',
        [
            Circuit([Cycle({X(0)}), Cycle({Meas(0)})]),
            Cycle({Meas(0, basis='X')}),
            Circuit([Cycle({Meas(0)}), Cycle({Meas(0)})]),
        ],
        ids=['gate-on-measured-qubit', 'x-basis', 'measured-twice'],
    )
    def test_unsupported_layers(self, cycle_or_circuit):
        layout, reason = _mcm_layout(cycle_or_circuit)
        assert layout is None
        assert reason


class TestMCMPolarizationAndInfidelity:
    """_mcm_polarization_and_infidelity: average over (Pauli, mask)."""

    def test_perfect_decays_give_zero_infidelity(self):
        one = ufloat(1.0, 0.01)
        _, e_F = _mcm_polarization_and_infidelity(
            {'Z': one, 'Z:Z': one, 'I:Z': one}, 1, 1
        )
        assert e_F.n == pytest.approx(0.0)

    def test_single_measured_qubit_averages_all_three_decays(self):
        # 4^1 - 1 = 3 nontrivial (Pauli, mask) pairs, all fully sampled
        polarization, e_F = _mcm_polarization_and_infidelity(
            {
                'Z': ufloat(0.9, 0),
                'Z:Z': ufloat(0.8, 0),
                'I:Z': ufloat(0.7, 0),
            },
            1, 1,
        )
        assert polarization.n == pytest.approx(0.8)
        assert e_F.n == pytest.approx(0.75 * 0.2)


class TestAbbreviatePauli:

    def test_short_pauli_unchanged(self):
        assert _abbreviate_pauli('IXYZ') == 'IXYZ'

    def test_long_pauli_elided(self):
        assert _abbreviate_pauli('XYIZZIXZXY') == 'XYI...ZXY'

    def test_masked_key_keeps_separator(self):
        # The whole key is longer than max_len, but neither part is.
        assert _abbreviate_pauli('IIIXX:ZIIII') == 'IIIXX:ZIIII'

    def test_masked_key_parts_elided_separately(self):
        assert (
            _abbreviate_pauli('XYIZZIXZXY:ZIIIIIIIIZ')
            == 'XYI...ZXY:ZII...IIZ'
        )

    def test_masked_keys_stay_distinct(self):
        keys = ['IIIIX', 'IIIIX:ZIIII', 'IIIIX:IZIII', 'IIIXI:ZIIII']
        assert len({_abbreviate_pauli(k) for k in keys}) == len(keys)


class TestCBMCMOutcomes:
    """CB of an MCM layer, using the MCM outcomes when reported.

    The layer is an MCM on qubit 0 and an idle (X) gate on qubit 1,
    with a uniform stochastic instrument as the error model (Hines &
    Proctor, arXiv:2406.09299): pre- and post-measurement bit flips
    (a, b) on qubit 0, and Pauli errors on qubit 1. The process
    fidelity is the probability of no error, (1 - p_ab) (1 - p_idle).
    a = b = 1 is a pure assignment error, which is invisible without
    the MCM outcomes.
    """

    DEPTHS = [2, 4, 8]

    @staticmethod
    def _cb(
        config, depths=None, n_randomizations=10, idle_gate=X, **kwargs
    ):
        return CB(
            Emulator, config, Cycle({Meas(0), idle_gate(1)}),
            depths or TestCBMCMOutcomes.DEPTHS, n_decays=50,
            n_randomizations=n_randomizations, n_shots=1000,
            simulator=DensityMatrixSimulator(error_model={}), **kwargs,
        )

    @pytest.fixture(scope='class')
    @staticmethod
    def noisy_cbs():
        random.seed(5)
        np.random.seed(5)
        rng = np.random.default_rng(5)
        config = Config(EXAMPLE_CONFIG_PATH)
        cbs = {}
        for with_per_shot in (True, False):
            cb = TestCBMCMOutcomes._cb(config)
            cb.generate_circuits()
            _simulate_mcm_layer(
                cb, 1000, rng, with_per_shot=with_per_shot,
                **_MCM_NOISE,
            )
            _quiet(cb.analyze)
            cbs[with_per_shot] = cb
        return cbs

    def test_recovers_process_infidelity(self, noisy_cbs):
        cb = noisy_cbs[True]
        assert cb.uses_mcm_outcomes
        e_F = cb.process_infidelity
        assert e_F.n == pytest.approx(
            _mcm_true_infidelity(), abs=N_SIGMA * e_F.s
        )

    def test_every_pauli_and_mask_is_fit(self, noisy_cbs):
        # 8 final Paulis (I/Z on qubit 0) x 2 masks, minus (II, II)
        paulis = [p0 + p1 for p0 in 'IZ' for p1 in 'IXYZ']
        expected = {p for p in paulis if p != 'II'} | {
            f'{p}:ZI' for p in paulis
        }
        cb = noisy_cbs[True]
        assert set(cb.pauli_fidelities['interleaved']) == expected
        assert set(cb.pauli_decays['interleaved']) == expected

    def test_without_per_shot_results_assignment_error_is_missed(
        self, noisy_cbs
    ):
        cb = noisy_cbs[False]
        assert not cb.uses_mcm_outcomes
        assert not any(':' in p for p in cb.pauli_fidelities['interleaved'])
        e_F = cb.process_infidelity
        assert e_F.n < _mcm_true_infidelity() - N_SIGMA * e_F.s

    def test_without_per_shot_results_analysis_is_unchanged(
        self, noisy_cbs
    ):
        cb = noisy_cbs[False]
        _, expected = _polarization_and_infidelity(
            list(cb.pauli_fidelities['interleaved'].values()), 2
        )
        assert cb.process_infidelity.n == pytest.approx(expected.n)

    def test_noiseless_mcm_decays_are_one(self, config):
        cb = self._cb(config, n_randomizations=3)
        cb.generate_circuits()
        _simulate_mcm_layer(cb, 20, np.random.default_rng(0))
        _quiet(cb.analyze)
        assert cb.uses_mcm_outcomes
        decays = cb.pauli_decays['interleaved']
        assert len(decays) == 15
        for key, decay in decays.items():
            assert np.allclose(unumpy.nominal_values(decay), 1.0), key

    def test_subsystem_infidelities(self, config):
        random.seed(6)
        np.random.seed(6)
        cb = self._cb(config, analyze_subsystems=True)
        cb.generate_circuits()
        _simulate_mcm_layer(
            cb, 1000, np.random.default_rng(6), **_MCM_NOISE
        )
        _quiet(cb.analyze)
        expected = {
            (0,): sum(_MCM_NOISE['p_ab'].values()),
            (1,): sum(_MCM_NOISE['p_idle'].values()),
        }
        for s, value in expected.items():
            e_F = cb.subsystem_infidelities[s]
            assert e_F.n == pytest.approx(value, abs=N_SIGMA * e_F.s), s

    def test_reanalysis_without_per_shot_results_drops_masked_decays(
        self, config
    ):
        cb = self._cb(config, n_randomizations=2, analyze_subsystems=True)
        cb.generate_circuits()
        _simulate_mcm_layer(cb, 20, np.random.default_rng(0))
        _quiet(cb.analyze)
        assert any(':' in p for p in cb.pauli_decays['interleaved'])

        for circuit in cb.circuits()['circuit']:
            circuit.per_shot_results = None
        _quiet(cb.analyze)
        assert not cb.uses_mcm_outcomes
        stores = [cb.pauli_decays['interleaved'], cb.fit['interleaved']]
        stores += cb.subsystem_pauli_decays['interleaved'].values()
        stores += cb.subsystem_fit['interleaved'].values()
        for store in stores:
            assert not any(':' in p for p in store)

    def test_odd_depth_falls_back(self, config, caplog):
        cb = self._cb(
            config, depths=[1, 2], n_randomizations=2, idle_gate=Id
        )
        cb.generate_circuits()
        _simulate_mcm_layer(cb, 20, np.random.default_rng(0))
        _quiet(cb.analyze)
        assert not cb.uses_mcm_outcomes
        assert 'even' in caplog.text

    def test_mismatched_per_shot_results_fall_back(self, config, caplog):
        cb = self._cb(config, n_randomizations=2)
        cb.generate_circuits()
        _simulate_mcm_layer(cb, 20, np.random.default_rng(0))
        circuit = cb.circuits()['circuit'].iloc[0]
        psr = circuit.per_shot_results
        circuit.per_shot_results = PerShotResults(
            outcomes=psr.outcomes[:, 1:], kept=psr.kept,
            columns=psr.columns[1:],
        )
        _quiet(cb.analyze)
        assert not cb.uses_mcm_outcomes
        assert 'measurement cycles' in caplog.text


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------


# USI error model of the MCM layer in TestCBMCMOutcomes: probabilities
# of (pre, post) bit flips on the measured qubit 0, Pauli errors on the
# idle qubit 1, and final readout bit flips.
_MCM_NOISE = {
    'p_ab': {(1, 0): 0.01, (0, 1): 0.005, (1, 1): 0.02},
    'p_idle': {'X': 0.004, 'Z': 0.006},
    'p_readout': 0.02,
}


def _mcm_true_infidelity():
    """Process infidelity of the _MCM_NOISE instrument.

    Returns:
        float: 1 - P(no error) = 1 - (1 - p_ab) (1 - p_idle).
    """
    return 1 - (
        (1 - sum(_MCM_NOISE['p_ab'].values()))
        * (1 - sum(_MCM_NOISE['p_idle'].values()))
    )


def _simulate_mcm_layer(
    cb, n_shots, rng, with_per_shot=True, p_ab=None, p_idle=None,
    p_readout=0.0,
):
    """Pauli-frame simulation of CB circuits of an MCM layer.

    The layer measures qubit 0 and applies a Pauli (or nothing) to
    qubit 1, so the Pauli twirls and the layer leave a Pauli error
    frame unchanged, and every ideal outcome is deterministic. Each
    circuit's results (and, if with_per_shot, its per-shot results with
    one measurement cycle per MCM, then the final one) are written to
    the circuit.

    Args:
        cb (CB): CB instance whose circuits were generated.
        n_shots (int): number of shots per circuit.
        rng (np.random.Generator): random number generator.
        with_per_shot (bool): whether to write per-shot results.
        p_ab (dict | None): probabilities of (pre, post) bit flips on
            qubit 0 in each application of the layer.
        p_idle (dict | None): probabilities of 'X'/'Y'/'Z' errors on
            qubit 1 in each application of the layer.
        p_readout (float): probability of a final readout bit flip.
    """
    p_ab = p_ab or {}
    p_idle = p_idle or {}
    ab_keys = [(0, 0), *p_ab]
    ab_probs = [1 - sum(p_ab.values()), *p_ab.values()]
    idle_keys = ['I', *p_idle]
    idle_probs = [1 - sum(p_idle.values()), *p_idle.values()]
    qubits = cb._qubits
    n = len(qubits)

    for _, row in cb.circuits().iterrows():
        depth = row['depth']
        twirls = [tuple(t) for t in row['twirl_strings']]
        interleaved = row['experiment'] == 'interleaved'
        op = cb._cycle_or_circuit if interleaved else Cycle()
        x = np.zeros((n_shots, n), dtype=int)
        z = np.zeros((n_shots, n), dtype=int)
        mcm_reads = []
        for i in range(depth if interleaved else 0):
            ab = rng.choice(len(ab_keys), size=n_shots, p=ab_probs)
            ideal = sum(t[0] in 'XY' for t in twirls[:i + 1]) % 2
            x[:, 0] ^= np.array([ab_keys[k][0] for k in ab])
            mcm_reads.append(ideal ^ x[:, 0])
            x[:, 0] ^= np.array([ab_keys[k][1] for k in ab])
            z[:, 0] = 0  # dephased onto a Z eigenstate
            err = np.array(idle_keys)[
                rng.choice(len(idle_keys), size=n_shots, p=idle_probs)
            ]
            x[:, 1] ^= np.isin(err, ['X', 'Y'])
            z[:, 1] ^= np.isin(err, ['Y', 'Z'])

        final = np.zeros((n_shots, n), dtype=int)
        for q in range(n):
            basis = row['measurement_basis'][q].replace('I', 'Z')
            pattern = tuple(basis if j == q else 'I' for j in range(n))
            ideal = (1 - _propagate_sign(pattern, twirls, op, depth)) // 2
            flip = {'X': z[:, q], 'Y': x[:, q] ^ z[:, q], 'Z': x[:, q]}
            readout = rng.random(n_shots) < p_readout
            final[:, q] = ideal ^ flip[basis] ^ readout

        counts = {}
        for shot in final:
            bits = ''.join(map(str, shot))
            counts[bits] = counts.get(bits, 0) + 1
        circuit = row['circuit']
        circuit.results = counts
        if with_per_shot:
            columns = tuple((j, 0) for j in range(len(mcm_reads))) + tuple(
                (len(mcm_reads), q) for q in qubits
            )
            circuit.per_shot_results = PerShotResults(
                outcomes=np.column_stack([*mcm_reads, final]).astype(
                    np.int8
                ),
                kept=np.ones(n_shots, dtype=bool),
                columns=columns,
            )


class _FakeCollection:
    """Minimal stand-in for a trueq.CircuitCollection.

    Args:
        labels (tuple): qubit labels.
        e_F (float): process infidelity reported by the fit.
        std (float): uncertainty on e_F.
    """

    def __init__(self, labels, e_F, std):
        self.labels = labels
        self._e_F = SimpleNamespace(val=e_F, std=std)

    def fit(self, analyze_dim=2):
        """Mimic CircuitCollection.fit.

        Args:
            analyze_dim (int): ignored.

        Returns:
            list: a single estimate exposing `.e_F`.
        """
        return [SimpleNamespace(e_F=self._e_F)]


def _simulator(single_qubit=0.0, two_qubit=0.0):
    """DensityMatrixSimulator with depolarizing and readout noise.

    Args:
        single_qubit (float): depolarizing rate on single-qubit gates.
        two_qubit (float): joint depolarizing rate on two-qubit gates.

    Returns:
        DensityMatrixSimulator: simulator with an asymmetric readout
            confusion matrix on qubits 0-7.
    """
    noise = DepolarizingNoise(
        single_qubit=single_qubit, two_qubit=two_qubit
    )
    cmat = np.array([[0.98, 0.02], [0.05, 0.95]])
    noise.add_readout_noise(cmat)
    return DensityMatrixSimulator(error_model=noise)


def _analyze_noiseless(config, cycle_or_circuit, depths, **kwargs):
    """Generate, simulate (noiselessly) and analyze CB circuits.

    Args:
        config (Config): qcal config.
        cycle_or_circuit (Cycle | Circuit): cycle to benchmark.
        depths (list[int]): circuit depths.
        **kwargs: extra CB keyword arguments.

    Returns:
        CB: the analyzed CB instance.
    """
    cb = CB(
        Emulator, config, cycle_or_circuit, depths, n_decays=30,
        n_randomizations=4, n_shots=50,
        simulator=DensityMatrixSimulator(error_model={}), **kwargs,
    )

    def run():
        cb.generate_circuits()
        Emulator.run(cb, cb.circuits, auto_save=False)
        cb.analyze()

    _quiet(run)
    return cb


def _gate_names_per_cycle(circuit):
    """Sorted gate class names in each non-barrier cycle.

    Args:
        circuit (Circuit): circuit to inspect.

    Returns:
        list[list[str]]: one sorted list of names per cycle.
    """
    return [
        sorted(type(g).__name__ for g in cycle.gates)
        for cycle in circuit.cycles if not cycle.is_barrier
    ]


def _quiet(func):
    """Call func with stdout suppressed (runtime tables, plots).

    Args:
        func (Callable): zero-argument callable.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        func()
