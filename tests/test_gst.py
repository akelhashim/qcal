"""Unit tests for qcal.characterization.tomography.gst (GST, SingleQubitGST,
TwoQubitGST).

GST circuits are built from native pyGSTi `Circuit` objects, not qcal
`Circuit`s -- `GST.generate_circuits()` stores
`self._circuits = CircuitSet(list(self._edesign.all_circuits_needing_data))`
directly. The pyGSTi -> qcal conversion only happens inside
`qpu.run()` (via the `PyGSTiTranspiler` wired in as `self._transpiler`
by `GST.__init__`), which `GST.run()` calls internally. `GST.run()`
also calls `self.plot()` at the end, which needs `cvxpy` (declared via
`pyproject.toml`'s `pygsti[diamond-norm]` extra) for its diamond-norm
metrics -- harmless here since conftest.py's autouse fixture forces
non-interactive matplotlib/plotly renderers.

`StateVectorSimulator` with `n_shots=None` runs exact-probability (no
shot-noise) simulation, so a noiseless run should recover the target
gates to within floating-point precision -- there is no need to seed
`np.random` or tolerate statistical noise.

Circuit depths are kept to (1, 2) throughout (per the module's
exponential-spacing requirement, any 2-element sequence trivially
qualifies) to keep circuit counts -- and therefore simulation time --
small. Two-qubit GST uses modes=('Target',) only, since 'Target' just
copies the ideal gates into the estimate with no actual GST fit/gauge
optimization, which is both the cheapest possible check that the full
2-qubit pipeline (circuit generation, gate-name mapping e.g.
Gcphase->CZ, dataset construction, protocol execution) runs correctly,
and avoids the much more expensive classical post-processing that a
real 2-qubit fit (e.g. 'full TP') would require.

Error bar tests need gate errors and shot noise, so they run GST
normally (`gst.run()`) on the Emulator with a `DensityMatrixSimulator`
with depolarizing noise and a finite number of shots (seeded via
`np.random.seed`). The runs are module-scoped fixtures, since each
analysis (and each bootstrap refit) is a full GST fit. Bootstrap
resampling is unseeded, so those tests only check structure and order
of magnitude. The exception is quantum-instrument GST: its `save()`
needs per-shot classified mid-circuit-measurement results, which the
Emulator does not produce, so its test analyzes a pyGSTi-simulated
dataset instead.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pygsti
import pygsti.report.reportables as rptbl
import pytest
import scipy.linalg
from pygsti.modelpacks import smq1Q_XYI, smq2Q_XYCPHASE
from scipy.stats import norm
from uncertainties import UFloat, unumpy

import qcal.settings as settings
from qcal.backend.emulator import Emulator
from qcal.characterization.tomography.gst import (
    GST,
    ErrorBarMethod,
    GSTMode,
    QuantumInstrumentGST,
    SingleQubitGST,
    TwoQubitGST,
    _error_budget,
    _error_generator,
    _errorgen_projector,
    _errorgen_rates,
    _gate_label,
    _gauge_optimize_to_estimate,
    _generator_infidelity,
    _refit_converged,
    _resample_dataset,
    _support_names,
    _total_error,
    _with_errors,
)
from qcal.config import Config
from qcal.simulation.error_models import DepolarizingNoise
from qcal.simulation.simulators import (
    DensityMatrixSimulator,
    StateVectorSimulator,
)

EXAMPLE_CONFIG_PATH = str(
    Path(__file__).resolve().parents[1] / 'examples' / 'config' /
    'config.yaml'
)

# Every per-gate metric property that carries error bars.
GATE_METRICS = (
    'avg_gate_infidelity', 'diamond_norm', 'eigenvalue_avg_gate_infidelity',
    'eigenvalue_diamond_norm', 'eigenvalue_entanglement_infidelity',
    'entanglement_infidelity', 'generator_infidelity', 'jtrace_diff',
    'process_infidelity', 'total_error', 'unitarity',
)
FIT_MODES = ('full TP', 'CPTPLND')
N_BOOTSTRAP = 6


def single_qubit_gst(config, circuit_depths=(1, 2), **kwargs):
    """A GST instance for qubit 0 using the smq1Q_XYI modelpack."""
    return GST(
        qpu=Emulator, config=config, qubit_labels=[0],
        pspec=smq1Q_XYI.processor_spec([0]),
        target_model=smq1Q_XYI.target_model(qubit_labels=[0]),
        prep_fiducials=smq1Q_XYI.prep_fiducials([0]),
        meas_fiducials=smq1Q_XYI.meas_fiducials([0]),
        germs=smq1Q_XYI.germs([0]),
        circuit_depths=circuit_depths,
        **kwargs,
    )


class TestGSTConstruction:

    def test_non_exponentially_spaced_depths_raises(self, config):
        with pytest.raises(ValueError):
            GST(
                qpu=Emulator, config=config, qubit_labels=[0],
                circuit_depths=(1, 2, 5),
            )

    def test_two_point_depths_are_always_accepted(self, config):
        # Any 2-element sequence is trivially "exponentially spaced",
        # since np.geomspace(a, b, 2) == [a, b] regardless of a, b.
        GST(qpu=Emulator, config=config, qubit_labels=[0], circuit_depths=(1, 2))

    def test_properties_after_construction(self, config):
        gst = single_qubit_gst(config, modes=('Target', 'full TP'))
        assert gst.circuit_depths == (1, 2)
        assert gst.qubits == [0]
        assert gst.qubit_labels == [0]
        assert gst.modes == ('Target', 'full TP')
        assert gst.germs == smq1Q_XYI.germs([0])
        assert gst.prep_fiducials == smq1Q_XYI.prep_fiducials([0])
        assert gst.meas_fiducials == smq1Q_XYI.meas_fiducials([0])


class TestGSTModes:

    def test_enum_modes_are_stored_as_strings(self, config):
        gst = single_qubit_gst(
            config, modes=[GSTMode.TARGET, GSTMode.CPTPLND, 'H+S']
        )
        assert gst.modes == ('Target', 'CPTPLND', 'H+S')
        assert all(type(mode) is str for mode in gst.modes)

    def test_a_single_mode_is_accepted(self, config):
        assert single_qubit_gst(config, modes=GSTMode.H_S).modes == ('H+S',)
        assert single_qubit_gst(config, modes='full TP').modes == (
            'full TP',
        )

    def test_other_pygsti_parameterizations_are_accepted(self, config):
        assert single_qubit_gst(config, modes=['GLND', 'H']).modes == (
            'GLND', 'H'
        )

    @pytest.mark.parametrize('mode', list(GSTMode))
    def test_every_member_is_a_pygsti_mode(self, config, mode):
        single_qubit_gst(config, modes=[mode])

    def test_unknown_mode_raises(self, config):
        with pytest.raises(ValueError, match="'CPTPLD' is not a GST mode"):
            single_qubit_gst(config, modes=['Target', 'CPTPLD'])

    def test_repeated_mode_raises(self, config):
        with pytest.raises(ValueError, match='unique'):
            single_qubit_gst(config, modes=[GSTMode.CPTPLND, 'CPTPLND'])

    def test_unknown_mode_raises_for_each_simultaneous_gst(self, config):
        with pytest.raises(ValueError, match='not a GST mode'):
            SingleQubitGST(
                qpu=Emulator, config=config, qubits=[0, 1],
                modes=['CPTPLD'],
            )

    def test_models_are_keyed_by_mode_and_member(self, config):
        gst = single_qubit_gst(config, modes=[GSTMode.TARGET])
        gst.generate_circuits()
        gst._dataset = pygsti.data.simulate_data(
            gst.target_model, gst.edesign.all_circuits_needing_data, 100,
            seed=1,
        )
        gst.analyze()
        assert gst.models[GSTMode.TARGET] is gst.models['Target']


class TestGSTGenerateCircuits:

    def test_generate_circuits_matches_edesign(self, config):
        gst = single_qubit_gst(config, modes=('Target',))
        gst.generate_circuits()

        n_expected = len(gst.edesign.all_circuits_needing_data)
        assert n_expected > 0
        assert gst.circuits.n_circuits == n_expected
        assert 'pygsti_circuit' in gst.circuits._df.columns


class TestGSTSimulatedRun:

    def test_noiseless_run_recovers_target_gates(self, config):
        gst = single_qubit_gst(
            config, modes=('Target', 'full TP'),
            simulator=StateVectorSimulator(), n_shots=None,
        )
        gst.run()

        for infidelity in gst.avg_gate_infidelity['full TP'].values():
            assert infidelity == pytest.approx(0.0, abs=1e-4)
        assert gst.state_prep_fidelity['full TP'] == pytest.approx(
            1.0, abs=1e-4
        )


class TestGSTFiducialPairReduction:

    def test_fpr_reduces_circuits_and_still_fits(self, config):
        full_gst = single_qubit_gst(config, modes=('Target',))
        full_gst.generate_circuits()
        n_full = full_gst.circuits.n_circuits

        gst = single_qubit_gst(
            config, modes=('Target', 'full TP'), fpr=True,
            simulator=StateVectorSimulator(), n_shots=None,
        )
        gst.run()

        assert gst.circuits.n_circuits < n_full
        for infidelity in gst.avg_gate_infidelity['full TP'].values():
            assert infidelity == pytest.approx(0.0, abs=1e-4)


class TestSingleQubitGSTConstruction:

    def test_single_qubit_defaults_to_smq1Q_XYI(self, config):
        gst = SingleQubitGST(qpu=Emulator, config=config, qubits=[0])
        assert gst.germs == smq1Q_XYI.germs([0])
        assert gst.prep_fiducials == smq1Q_XYI.prep_fiducials([0])
        assert gst.meas_fiducials == smq1Q_XYI.meas_fiducials([0])

    def test_default_circuit_depths_loads_pregenerated_edesign(self, config):
        # With no custom pspec/fiducials/germs/circuit_depths, the
        # two-qubit simultaneous-single-qubit path defers fiducial/germ
        # computation to generate_circuits(), which should find a
        # pre-generated edesign for the default depths in
        # qcal/default_experiments/ rather than running the expensive
        # find_fiducials()/find_germs() searches.
        gst = SingleQubitGST(qpu=Emulator, config=config, qubits=[0, 1])
        assert gst.germs is None
        assert gst.prep_fiducials is None
        assert gst.meas_fiducials is None

        gst.generate_circuits()

        assert gst.edesign is not None
        assert list(gst.edesign.maxlengths) == list(gst.circuit_depths)
        assert gst.circuits.n_circuits == len(
            gst.edesign.all_circuits_needing_data
        )


class TestTwoQubitGSTConstruction:

    def test_defaults_to_smq2Q_XYCPHASE(self, config):
        gst = TwoQubitGST(qpu=Emulator, config=config, qubit_labels=[(0, 1)])
        assert gst.germs == smq2Q_XYCPHASE.germs((0, 1))
        assert gst.prep_fiducials == smq2Q_XYCPHASE.prep_fiducials((0, 1))
        assert gst.meas_fiducials == smq2Q_XYCPHASE.meas_fiducials((0, 1))


class TestTwoQubitGSTSimulatedRun:

    def test_noiseless_target_mode_run(self, config):
        gst = TwoQubitGST(
            qpu=Emulator, config=config, qubit_labels=[(0, 1)],
            circuit_depths=(1, 2), modes=('Target',),
            simulator=StateVectorSimulator(), n_shots=None,
        )
        gst.run()

        for infidelity in gst.avg_gate_infidelity['Target'].values():
            assert infidelity == pytest.approx(0.0, abs=1e-6)


# The noisy 1Q GST runs below share every setting except the error bar
# method. Depths go up to 8: with depths (1, 2) only, CPTPLND refits of
# resampled data often fail to converge.

@pytest.fixture(scope='module')
def no_error_bar_gst():
    """A noisy 1Q GST run without error bars."""
    np.random.seed(1234)  # shot sampling
    gst = GST(
        qpu=Emulator, config=Config(EXAMPLE_CONFIG_PATH), qubit_labels=[0],
        pspec=smq1Q_XYI.processor_spec([0]),
        target_model=smq1Q_XYI.target_model(qubit_labels=[0]),
        prep_fiducials=smq1Q_XYI.prep_fiducials([0]),
        meas_fiducials=smq1Q_XYI.meas_fiducials([0]),
        germs=smq1Q_XYI.germs([0]),
        circuit_depths=(1, 2, 4, 8),
        modes=('Target', *FIT_MODES),
        simulator=DensityMatrixSimulator(
            error_model=DepolarizingNoise(single_qubit=0.01)
        ),
        n_shots=1000,
    )
    gst.run()
    return gst


@pytest.fixture(scope='module')
def hessian_gst():
    """A noisy 1Q GST run with Hessian error bars."""
    np.random.seed(1234)  # shot sampling
    gst = GST(
        qpu=Emulator, config=Config(EXAMPLE_CONFIG_PATH), qubit_labels=[0],
        pspec=smq1Q_XYI.processor_spec([0]),
        target_model=smq1Q_XYI.target_model(qubit_labels=[0]),
        prep_fiducials=smq1Q_XYI.prep_fiducials([0]),
        meas_fiducials=smq1Q_XYI.meas_fiducials([0]),
        germs=smq1Q_XYI.germs([0]),
        circuit_depths=(1, 2, 4, 8),
        modes=('Target', *FIT_MODES),
        simulator=DensityMatrixSimulator(
            error_model=DepolarizingNoise(single_qubit=0.01)
        ),
        n_shots=1000,
        error_bar_method='hessian',
    )
    gst.run()
    return gst


@pytest.fixture(scope='module', params=['bootstrap', 'parametric bootstrap'])
def bootstrap_gst(request):
    """A noisy 1Q GST run with each kind of bootstrap error bars."""
    np.random.seed(1234)  # shot sampling
    gst = GST(
        qpu=Emulator, config=Config(EXAMPLE_CONFIG_PATH), qubit_labels=[0],
        pspec=smq1Q_XYI.processor_spec([0]),
        target_model=smq1Q_XYI.target_model(qubit_labels=[0]),
        prep_fiducials=smq1Q_XYI.prep_fiducials([0]),
        meas_fiducials=smq1Q_XYI.meas_fiducials([0]),
        germs=smq1Q_XYI.germs([0]),
        circuit_depths=(1, 2, 4, 8),
        modes=('Target', *FIT_MODES),
        simulator=DensityMatrixSimulator(
            error_model=DepolarizingNoise(single_qubit=0.01)
        ),
        n_shots=1000,
        error_bar_method=request.param, n_bootstrap=N_BOOTSTRAP,
    )
    gst.run()
    return gst


class TestGSTErrorBarConstruction:

    def test_error_bars_off_by_default(self, config):
        assert single_qubit_gst(config).error_bar_method is None

    def test_invalid_method_raises(self, config):
        with pytest.raises(ValueError, match='error_bar_method'):
            single_qubit_gst(config, error_bar_method='jackknife')

    @pytest.mark.parametrize('method', ['bootstrap', 'parametric bootstrap'])
    def test_too_few_bootstrap_samples_raises(self, config, method):
        with pytest.raises(ValueError, match='n_bootstrap'):
            single_qubit_gst(config, error_bar_method=method, n_bootstrap=1)

    def test_hessian_ignores_n_bootstrap(self, config):
        single_qubit_gst(config, error_bar_method='hessian', n_bootstrap=1)

    @pytest.mark.parametrize(
        'method', [ErrorBarMethod.HESSIAN, 'hessian']
    )
    def test_enum_and_string_methods_are_equivalent(self, config, method):
        gst = single_qubit_gst(config, error_bar_method=method)
        assert gst.error_bar_method is ErrorBarMethod.HESSIAN
        assert gst.error_bar_method == 'hessian'

    def test_too_few_bootstrap_samples_raises_for_enum(self, config):
        with pytest.raises(ValueError, match='n_bootstrap'):
            single_qubit_gst(
                config, error_bar_method=ErrorBarMethod.BOOTSTRAP,
                n_bootstrap=1,
            )

    def test_options_reach_each_simultaneous_gst(self, config):
        gst = SingleQubitGST(
            qpu=Emulator, config=config, qubits=[0, 1, 2],
            error_bar_method='bootstrap', n_bootstrap=7,
        )
        for q in (0, 1, 2):
            assert gst[q].error_bar_method == 'bootstrap'
            assert gst[q]._n_bootstrap == 7


def _assert_ufloats_for_fitted_modes(gst):
    """Fitted modes hold ufloats with positive errors; 'Target' does not."""
    for name in GATE_METRICS:
        values = getattr(gst, name)
        for mode in FIT_MODES:
            for gate, value in values[mode].items():
                assert isinstance(value, UFloat), (name, mode, gate)
                assert np.isfinite(value.s) and value.s > 0, (
                    name, mode, gate
                )
        for value in values['Target'].values():
            assert not isinstance(value, UFloat)

    for mode in FIT_MODES:
        assert isinstance(gst.state_prep_fidelity[mode], UFloat)
        assert gst.state_prep_fidelity[mode].s > 0
        for ptm in gst.ptm[mode].values():
            assert ptm.dtype == object and ptm.shape == (4, 4)
            assert np.all(np.isfinite(unumpy.std_devs(ptm)))
    assert not isinstance(gst.state_prep_fidelity['Target'], UFloat)
    for ptm in gst.ptm['Target'].values():
        assert ptm.dtype == np.float64


def _assert_nominal_values_unchanged(gst, reference):
    """Error bars must not change the estimates themselves."""
    for name in (*GATE_METRICS, 'ptm'):
        for mode in reference.modes:
            for gate, value in getattr(reference, name)[mode].items():
                np.testing.assert_allclose(
                    unumpy.nominal_values(getattr(gst, name)[mode][gate]),
                    value, rtol=1e-6, atol=1e-10, err_msg=f'{name} {mode}',
                )
    for mode in reference.modes:
        assert unumpy.nominal_values(
            gst.state_prep_fidelity[mode]
        ) == pytest.approx(reference.state_prep_fidelity[mode])


class TestGSTHessianErrorBars:

    def test_metrics_are_ufloats_for_fitted_modes_only(self, hessian_gst):
        _assert_ufloats_for_fitted_modes(hessian_gst)

    def test_nominal_values_match_run_without_error_bars(
        self, hessian_gst, no_error_bar_gst
    ):
        _assert_nominal_values_unchanged(hessian_gst, no_error_bar_gst)

    def test_process_infidelity_is_entanglement_infidelity(self, hessian_gst):
        for mode in FIT_MODES:
            for gate, value in hessian_gst.process_infidelity[mode].items():
                ei = hessian_gst.entanglement_infidelity[mode][gate]
                assert (value.n, value.s) == (ei.n, ei.s)

    @pytest.mark.parametrize('mode', FIT_MODES)
    def test_error_bars_are_one_sigma(self, hessian_gst, mode):
        # pyGSTi's 95% view of the same confidence region gives
        # half-widths of 1.96 sigma.
        crf = hessian_gst.results.estimates[mode].confidence_region_factories[
            'stdgaugeopt', 'final'
        ]
        view_95 = crf.view(95)
        model = hessian_gst.models[mode]
        for gl in model.operations:
            eb_95 = rptbl.evaluate(
                rptbl.HalfDiamondNorm(model, hessian_gst.target_model, gl),
                view_95,
            ).errorbar
            ours = hessian_gst.diamond_norm[mode][_gate_label(gl, model)]
            assert ours.s == pytest.approx(eb_95 / norm.ppf(0.975), rel=1e-6)

    def test_plot_displays_summary_with_error_bars(
        self, hessian_gst, monkeypatch
    ):
        displayed = []
        monkeypatch.setattr(
            'qcal.characterization.tomography.gst.display',
            displayed.append,
        )
        hessian_gst.plot()

        (table,) = displayed
        assert 'Diamond Norm' in table.columns
        for (mode, _), row in table.iterrows():
            has_errors = ['±' in value for value in row]
            assert all(has_errors) if mode in FIT_MODES else not any(
                has_errors
            )


class TestGSTSummary:

    def test_rows_are_modes_and_gates(self, no_error_bar_gst):
        summary = no_error_bar_gst.summary
        assert summary.index.names == ['Mode', 'Gate']
        assert list(summary.columns) == [
            'avg_gate_infidelity', 'diamond_norm',
            'eigenvalue_avg_gate_infidelity', 'eigenvalue_diamond_norm',
            'eigenvalue_entanglement_infidelity', 'entanglement_infidelity',
            'generator_infidelity', 'jtrace_diff', 'total_error', 'unitarity',
        ]
        assert list(summary.index) == [
            (mode, gate)
            for mode in ('Target', *FIT_MODES)
            for gate in ('I(0)', 'X90(0)', 'Y90(0)')
        ]

    def test_values_match_the_metric_properties(self, hessian_gst):
        summary = hessian_gst.summary
        for name in summary.columns:
            for (mode, gate), value in summary[name].items():
                expected = getattr(hessian_gst, name)[mode][gate]
                assert type(value) is type(expected)
                assert unumpy.nominal_values(value) == pytest.approx(
                    unumpy.nominal_values(expected)
                )
                assert unumpy.std_devs(value) == pytest.approx(
                    unumpy.std_devs(expected)
                )

    def test_simultaneous_summary_stacks_qubit_labels(
        self, config, no_error_bar_gst
    ):
        gst = SingleQubitGST(qpu=Emulator, config=config, qubits=[0, 1, 2])
        gst._gst = dict.fromkeys((0, 1, 2), no_error_bar_gst)
        summary = gst.summary
        assert summary.index.names == ['Qubits', 'Mode', 'Gate']
        assert len(summary) == 3 * len(no_error_bar_gst.summary)
        assert summary.loc[(2, 'full TP', 'X90(0)'), 'diamond_norm'] == (
            no_error_bar_gst.diamond_norm['full TP']['X90(0)']
        )


class TestGSTBootstrapErrorBars:

    def test_metrics_are_ufloats_for_fitted_modes_only(self, bootstrap_gst):
        _assert_ufloats_for_fitted_modes(bootstrap_gst)

    def test_nominal_values_match_run_without_error_bars(
        self, bootstrap_gst, no_error_bar_gst
    ):
        _assert_nominal_values_unchanged(bootstrap_gst, no_error_bar_gst)

    def test_bootstrap_models_kept_for_each_fitted_mode(self, bootstrap_gst):
        # Refits that did not converge are discarded.
        assert set(bootstrap_gst.bootstrap_models) == set(FIT_MODES)
        for models in bootstrap_gst.bootstrap_models.values():
            assert 2 <= len(models) <= N_BOOTSTRAP

    def test_same_order_of_magnitude_as_hessian(
        self, bootstrap_gst, hessian_gst
    ):
        # Both estimate the same 1-sigma statistical error, so they
        # should agree up to the (large, with N_BOOTSTRAP samples)
        # sampling error of the bootstrap.
        for mode in FIT_MODES:
            boot = np.mean([
                v.s for v in
                bootstrap_gst.entanglement_infidelity[mode].values()
            ])
            hess = np.mean([
                v.s for v in
                hessian_gst.entanglement_infidelity[mode].values()
            ])
            assert 0.1 < boot / hess < 10, (mode, boot, hess)


class TestGSTSavedSummary:

    def test_summary_saved_as_csv(self, monkeypatch, tmp_path):
        monkeypatch.setattr(settings.Settings, 'save_data', True)
        monkeypatch.setattr(
            settings.Settings, 'data_save_path', f'{tmp_path}/'
        )
        np.random.seed(1234)  # shot sampling
        gst = single_qubit_gst(
            Config(EXAMPLE_CONFIG_PATH), modes=('Target', 'full TP'),
            simulator=DensityMatrixSimulator(
                error_model=DepolarizingNoise(single_qubit=0.01)
            ),
            n_shots=1000, error_bar_method='hessian',
        )
        gst.run()
        save_path = Path(gst.data_manager.save_path)
        assert save_path.is_relative_to(tmp_path)

        # The csv has a value and an uncertainty column per metric.
        csv = pd.read_csv(save_path / 'summary.csv', index_col=[0, 1])
        for name in gst.summary.columns:
            fit = gst.summary.loc[('full TP', 'X90(0)'), name]
            assert csv.loc[('full TP', 'X90(0)'), name] == (
                pytest.approx(fit.n)
            )
            assert csv.loc[('full TP', 'X90(0)'), f'{name} Uncertainty'] == (
                pytest.approx(fit.s)
            )
            assert np.isnan(
                csv.loc[('Target', 'X90(0)'), f'{name} Uncertainty']
            )

        rates = pd.read_csv(
            save_path / 'error_generator_rates.csv', index_col=[0, 1, 2, 3],
        )
        key = ('full TP', 'X90(0)', 'S', 'X')
        fit = gst.error_generator_rates.loc[key, 'Rate']
        assert rates.loc[key, 'Rate'] == pytest.approx(fit.n)
        assert rates.loc[key, 'Rate Uncertainty'] == pytest.approx(fit.s)

        budget = pd.read_csv(
            save_path / 'error_budget.csv', index_col=[0, 1, 2, 3],
        )
        key = ('full TP', 'X90(0)', 'S', 'Q0')
        for name in ('generator_infidelity', 'total_error'):
            fit = gst.error_budget.loc[key, name]
            assert budget.loc[key, name] == pytest.approx(fit.n)
            assert budget.loc[key, f'{name} Uncertainty'] == (
                pytest.approx(fit.s)
            )
        for ext in ('png', 'pdf', 'svg'):
            assert (save_path / f'error_budget.{ext}').exists()
            for mode in ('Target', 'fullTP'):  # PTMs
                assert (save_path / f'{mode}.{ext}').exists()


class TestGSTPlot:

    def test_only_plotly_figures_without_save_data(
        self, hessian_gst, monkeypatch
    ):
        # The matplotlib figures are only made to be saved.
        monkeypatch.setattr(settings.Settings, 'save_data', False)

        def no_matplotlib(*args, **kwargs):
            raise AssertionError('made a matplotlib figure')

        monkeypatch.setattr(
            'qcal.characterization.tomography.gst.plt.subplots',
            no_matplotlib,
        )
        shown = []
        monkeypatch.setattr(
            go.Figure, 'show', lambda fig, *args, **kwargs: shown.append(fig)
        )
        hessian_gst.plot()
        # The error budget, then the PTMs of each mode.
        assert len(shown) == 1 + len(hessian_gst.models)
        heatmaps = [t for t in shown[-1].data if t.type == 'heatmap']
        assert len(heatmaps) == len(hessian_gst.ptm[FIT_MODES[-1]])
        # PTM error bars are in the hover text.
        assert heatmaps[0].customdata is not None


def _cz_with_errors(rates):
    """A CZ PTM ``exp(L) T`` whose error generator ``L`` has ``rates``.

    Args:
        rates (dict): rate of each ``(type, paulis)`` label of
            ``_errorgen_projector(16)``; the others are zero.

    Returns:
        tuple: (noisy PTM, target PTM), in the 'pp' basis.
    """
    target = smq2Q_XYCPHASE.target_model()
    T = target.operations['Gcphase', 0, 1].to_dense()
    L_std = np.zeros((16, 16), complex)
    for typ in 'HSCA':
        gens = pygsti.tools.optools.elementary_errorgens(16, typ, 'PP')
        for label, gen in gens.items():
            key = (typ, ','.join(label.basis_element_labels))
            L_std += rates.get(key, 0.0) * gen
    L = pygsti.tools.change_basis(L_std, 'std', 'pp').real
    return scipy.linalg.expm(L) @ T, T


class TestErrorGeneratorRateHelpers:

    def test_projector_labels(self):
        labels, projector = _errorgen_projector(4)
        assert labels == [
            ('H', 'X'), ('H', 'Y'), ('H', 'Z'),
            ('S', 'X'), ('S', 'Y'), ('S', 'Z'),
            ('C', 'X,Y'), ('C', 'X,Z'), ('C', 'Y,Z'),
            ('A', 'X,Y'), ('A', 'X,Z'), ('A', 'Y,Z'),
        ]
        assert projector.shape == (12, 16)
        assert not projector.flags.writeable

    def test_matches_pygsti_project_errorgen(self):
        rng = np.random.default_rng(7)
        G = pygsti.tools.optools.operation_from_error_generator(
            0.01 * rng.standard_normal((16, 16)) * np.r_[0, np.ones(15)],
            smq2Q_XYCPHASE.target_model().operations[
                'Gcphase', 0, 1
            ].to_dense(),
            'pp', 'logGTi',
        )
        T = smq2Q_XYCPHASE.target_model().operations[
            'Gcphase', 0, 1
        ].to_dense()
        L = _error_generator(G, T)
        labels, _ = _errorgen_projector(16)
        ours = dict(zip(labels, _errorgen_rates(L), strict=True))
        for typ in 'HSCA':
            expected = pygsti.tools.optools.project_errorgen(
                L, typ, 'PP', 'pp'
            )
            for label, value in expected.items():
                key = (typ, ','.join(label.basis_element_labels))
                assert ours[key] == pytest.approx(float(value), abs=1e-12)

    def test_recovers_known_rates_of_a_cz(self):
        known = {
            ('H', 'ZZ'): 0.004, ('H', 'IZ'): -0.002, ('H', 'XI'): 0.001,
            ('S', 'ZI'): 0.0015, ('S', 'IZ'): 0.001, ('S', 'XX'): 0.0005,
            ('C', 'XI,ZI'): 0.0002, ('A', 'IX,IY'): 0.0003,
        }
        G, T = _cz_with_errors(known)
        labels, _ = _errorgen_projector(16)
        rates = dict(zip(labels, _errorgen_rates(_error_generator(G, T)),
                         strict=True))
        for label, rate in rates.items():
            assert rate == pytest.approx(known.get(label, 0.0), abs=1e-10)

    def test_generator_infidelity_is_entanglement_infidelity(self):
        # To first order, sum(S) + sum(H^2) is the entanglement
        # infidelity.
        known = {
            ('H', 'ZZ'): 0.01, ('H', 'IZ'): 0.005,
            ('S', 'ZI'): 0.002, ('S', 'XY'): 0.001,
        }
        G, T = _cz_with_errors(known)
        labels, _ = _errorgen_projector(16)
        rates = dict(zip(labels, _errorgen_rates(_error_generator(G, T)),
                         strict=True))
        generator_infidelity = sum(
            r for (typ, _), r in rates.items() if typ == 'S'
        ) + sum(r**2 for (typ, _), r in rates.items() if typ == 'H')
        assert generator_infidelity == pytest.approx(
            pygsti.tools.optools.entanglement_infidelity(G, T, 'pp'),
            rel=1e-2,
        )

    def test_failed_matrix_log_gives_nan(self, monkeypatch):
        # pyGSTi raises if even its approximate real log fails.
        def raise_value_error(*args, **kwargs):
            raise ValueError('Could not construct a real generator!')

        monkeypatch.setattr(
            'qcal.characterization.tomography.gst.op_error_generator',
            raise_value_error,
        )
        L = _error_generator(np.eye(4), np.eye(4))
        assert L.shape == (4, 4) and np.all(np.isnan(L))
        assert np.all(np.isnan(_errorgen_rates(L)))


class TestGSTErrorGeneratorRates:

    def test_rows_are_modes_gates_types_and_paulis(self, no_error_bar_gst):
        rates = no_error_bar_gst.error_generator_rates
        assert rates.index.names == ['Mode', 'Gate', 'Type', 'Pauli']
        assert list(rates.columns) == ['Rate']
        labels, _ = _errorgen_projector(4)
        assert list(rates.index) == [
            (mode, gate, typ, pauli)
            for mode in ('Target', *FIT_MODES)
            for gate in ('I(0)', 'X90(0)', 'Y90(0)')
            for typ, pauli in labels
        ]

    def test_target_mode_has_no_errors(self, no_error_bar_gst):
        target = no_error_bar_gst.error_generator_rates.loc['Target', 'Rate']
        np.testing.assert_allclose(target.astype(float), 0.0, atol=1e-10)

    @pytest.mark.parametrize('mode', FIT_MODES)
    def test_error_generator_reproduces_the_estimate(
        self, no_error_bar_gst, mode
    ):
        model = no_error_bar_gst.models[mode]
        target = no_error_bar_gst.target_model
        for gl in model.operations:
            L = no_error_bar_gst.error_generator[mode][_gate_label(gl, model)]
            np.testing.assert_allclose(
                scipy.linalg.expm(L) @ target.operations[gl].to_dense(),
                model.operations[gl].to_dense(), atol=1e-8,
            )

    def test_depolarizing_noise_is_stochastic(self, no_error_bar_gst):
        # The simulated noise is depolarizing, so the S rates carry the
        # error: their sum is close to the entanglement infidelity.
        rates = no_error_bar_gst.error_generator_rates['Rate']
        for gate in ('X90(0)', 'Y90(0)'):
            gate_rates = rates.loc[('CPTPLND', gate)]
            s = gate_rates.loc['S']
            h = gate_rates.loc['H']
            assert np.all(s > 0)
            ei = no_error_bar_gst.entanglement_infidelity['CPTPLND'][gate]
            assert s.sum() + (h**2).sum() == pytest.approx(ei, rel=0.05)

    def test_hessian_rates_are_ufloats_for_fitted_modes(self, hessian_gst):
        rates = hessian_gst.error_generator_rates['Rate']
        for (mode, *_), value in rates.items():
            if mode in FIT_MODES:
                assert isinstance(value, UFloat)
                assert np.isfinite(value.s) and value.s >= 0
            else:
                assert not isinstance(value, UFloat)

    def test_bootstrap_rates_are_ufloats_for_fitted_modes(
        self, bootstrap_gst
    ):
        rates = bootstrap_gst.error_generator_rates['Rate']
        for (mode, *_), value in rates.items():
            assert isinstance(value, UFloat) == (mode in FIT_MODES)

    def test_error_bars_do_not_change_the_rates(
        self, hessian_gst, no_error_bar_gst
    ):
        np.testing.assert_allclose(
            unumpy.nominal_values(
                hessian_gst.error_generator_rates['Rate'].to_numpy()
            ),
            no_error_bar_gst.error_generator_rates['Rate'].to_numpy(
                dtype=float
            ),
            rtol=1e-6, atol=1e-10,
        )

    def test_simultaneous_rates_stack_qubit_labels(
        self, config, no_error_bar_gst
    ):
        gst = SingleQubitGST(qpu=Emulator, config=config, qubits=[0, 1, 2])
        gst._gst = dict.fromkeys((0, 1, 2), no_error_bar_gst)
        rates = gst.error_generator_rates
        assert rates.index.names == ['Qubits', 'Mode', 'Gate', 'Type', 'Pauli']
        assert len(rates) == 3 * len(no_error_bar_gst.error_generator_rates)
        assert set(gst.error_generator) == {0, 1, 2}


class TestErrorBudgetHelpers:

    # H: sum h^2 = 0.004^2 + 0.002^2 + 0.001^2 + 0.002^2 = 0.005^2.
    # C+A: C(XI,XX) (commuting) adds 0.0004 to IX and A(IX,IY)
    # (anticommuting) adds 0.0003 to IZ, both on Q_b: 0.0005^2.
    # C(XI,ZI) (anticommuting) adds nothing.
    KNOWN = {
        ('H', 'ZZ'): 0.004, ('H', 'IZ'): -0.002, ('H', 'XI'): 0.001,
        ('H', 'ZI'): 0.002,
        ('S', 'ZI'): 0.0015, ('S', 'IZ'): 0.001, ('S', 'XX'): 0.0005,
        ('S', 'IY'): 0.0002,
        ('C', 'XI,ZI'): 0.0002, ('C', 'XI,XX'): 0.0004,
        ('A', 'IX,IY'): 0.0003,
    }
    EPS = 0.0032
    THETA2 = 0.005**2 + 0.0005**2

    def _budget(self):
        labels, _ = _errorgen_projector(16)
        rates = np.array([self.KNOWN.get(label, 0.0) for label in labels])
        return pd.DataFrame(
            _error_budget(rates),
            index=pd.MultiIndex.from_tuples([
                (typ, support) for typ in ('H', 'S', 'C+A')
                for support in ('Qa', 'Qb', 'QaQb')
            ]),
            columns=['generator_infidelity', 'total_error'],
        )

    def test_breakdown_by_type_and_support(self):
        budget = self._budget()
        theta = np.sqrt(self.THETA2)
        expected = {
            # (generator_infidelity, total_error)
            ('H', 'Qa'): (0.001**2 + 0.002**2,
                          (0.001**2 + 0.002**2) / theta),
            ('H', 'Qb'): (0.002**2, 0.002**2 / theta),
            ('H', 'QaQb'): (0.004**2, 0.004**2 / theta),
            ('S', 'Qa'): (0.0015, 0.0015),
            ('S', 'Qb'): (0.0012, 0.0012),
            ('S', 'QaQb'): (0.0005, 0.0005),
            ('C+A', 'Qa'): (0.0, 0.0),
            ('C+A', 'Qb'): (0.0005**2, 0.0005**2 / theta),
            ('C+A', 'QaQb'): (0.0, 0.0),
        }
        for row, values in expected.items():
            np.testing.assert_allclose(budget.loc[row], values, atol=1e-15)

    def test_columns_sum_to_generator_infidelity_and_total_error(self):
        budget = self._budget()
        theta = np.sqrt(self.THETA2)
        assert budget['generator_infidelity'].sum() == pytest.approx(
            self.EPS + self.THETA2
        )
        assert budget['total_error'].sum() == pytest.approx(self.EPS + theta)
        assert budget.drop(index='S')['total_error'].sum() == (
            pytest.approx(theta)
        )

    def test_metrics_of_a_cz_with_known_rates(self):
        G, T = _cz_with_errors(self.KNOWN)
        assert _generator_infidelity(T, G) == pytest.approx(
            self.EPS + self.THETA2
        )
        assert _total_error(T, G) == pytest.approx(
            self.EPS + np.sqrt(self.THETA2)
        )

    def test_matches_the_choi_state_definition(self):
        # J-probability and J-amplitude of arXiv:2103.01928 (Eqs. 39-41),
        # computed from the Choi state of L built from the paper's
        # definitions of H, S, C, and A (Eqs. 10, 14-16) as maps on
        # matrices, independently of any superoperator convention.
        labels, _ = _errorgen_projector(16)
        paulis = [np.eye(2), np.array([[0, 1], [1, 0]]),
                  np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
        pauli = {
            a + b: np.kron(paulis[i], paulis[j])
            for i, a in enumerate('IXYZ') for j, b in enumerate('IXYZ')
        }

        def generator(rates):
            def L(rho):
                out = np.zeros_like(rho)
                for (typ, pq), r in zip(labels, rates, strict=True):
                    if r == 0:
                        continue
                    P = pauli[pq.split(',')[0]]
                    if typ == 'H':
                        out += -1j * r * (P @ rho - rho @ P)
                    elif typ == 'S':
                        out += r * (P @ rho @ P - rho)
                    else:
                        Q = pauli[pq.split(',')[1]]
                        if typ == 'C':
                            ac = P @ Q + Q @ P
                            out += r * (P @ rho @ Q + Q @ rho @ P
                                        - (ac @ rho + rho @ ac) / 2)
                        else:
                            cm = P @ Q - Q @ P
                            out += 1j * r * (P @ rho @ Q - Q @ rho @ P
                                             + (cm @ rho + rho @ cm) / 2)
                return out
            return L

        rng = np.random.default_rng(5)
        units = np.eye(4)
        psi = sum(np.kron(units[i], units[i]) for i in range(4)) / 2
        for _ in range(3):
            rates = np.where(
                rng.random(len(labels)) < 0.15,
                0.01 * rng.standard_normal(len(labels)), 0.0,
            )
            L = generator(rates)
            rho_J = sum(
                np.kron(L(np.outer(units[i], units[j]).astype(complex)),
                        np.outer(units[i], units[j]))
                for i in range(4) for j in range(4)
            ) / 4
            v = rho_J @ psi
            eps = -(psi @ v).real
            theta = np.linalg.norm(v - psi * (psi @ v))
            budget = _error_budget(rates)
            assert budget[:, 0].sum() == pytest.approx(eps + theta**2)
            assert budget[:, 1].sum() == pytest.approx(eps + theta)

    def test_amplitude_damping_is_stochastic_plus_active(self):
        # T1 decay (gamma = 0.01) is S_X + S_Y + A_XY (arXiv:2103.01928,
        # Eq. 24), all of rate gamma / 4: eps = gamma / 2 and theta =
        # gamma / 4, all on the active ('C+A') part.
        gamma = 0.01
        kraus = [np.diag([1, np.sqrt(1 - gamma)]),
                 np.array([[0, np.sqrt(gamma)], [0, 0]])]
        paulis = [np.eye(2), np.array([[0, 1], [1, 0]]),
                  np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
        G = np.array([[
            sum(np.trace(Pi @ K @ Pj @ K.conj().T) for K in kraus).real / 2
            for Pj in paulis] for Pi in paulis
        ])
        budget = _error_budget(_errorgen_rates(_error_generator(G, np.eye(4))))
        h, s, ca = budget[:, 1]  # total error rows: H, S, C+A on Q0
        assert h == pytest.approx(0.0, abs=1e-12)
        assert s == pytest.approx(gamma / 2, rel=1e-2)
        assert ca == pytest.approx(gamma / 4, rel=1e-2)
        assert _generator_infidelity(np.eye(4), G) == pytest.approx(
            pygsti.tools.optools.entanglement_infidelity(G, np.eye(4), 'pp'),
            rel=1e-2,
        )

    def test_no_coherent_error_gives_zero_coherent_shares(self):
        budget = _error_budget(np.zeros(12))
        assert np.all(budget == 0)

    def test_other_bases_raise(self):
        with pytest.raises(ValueError, match="'pp'"):
            _total_error(np.eye(4), np.eye(4), 'gm')

    def test_support_names_use_the_qubit_labels(self):
        model = smq2Q_XYCPHASE.target_model(qubit_labels=(3, 4))
        assert _support_names(model) == ['Q3', 'Q4', 'Q3Q4']
        assert _support_names(smq1Q_XYI.target_model(qubit_labels=[5])) == [
            'Q5'
        ]


def _rates(G, T):
    """Nonzero error generator rates of G relative to T, by label."""
    labels, _ = _errorgen_projector(G.shape[0])
    rates = _errorgen_rates(_error_generator(G, T))
    return {
        label: rate
        for label, rate in zip(labels, rates, strict=True)
        if abs(rate) > 1e-9
    }


class TestPyGSTiTutorialBenchmarks:
    """Examples from pyGSTi's tutorials (docs/markdown/ in the pyGSTi repo),
    checked against pyGSTi or against closed forms.
    """

    def test_metrics_tutorial_overrotation(self):
        # utilities/Metrics.md: Gxpi2 over-rotated by 0.1 rad about X, a
        # pure H_X error of rate 0.1 / 2. Generator infidelity (h^2) and
        # total error (h) agree with the entanglement infidelity
        # (sin^2 h) and half diamond norm (sin h) to O(h^4).
        model = smq1Q_XYI.target_model()
        T = model['Gxpi2', 0].to_dense()
        G = model.rotate((0.1, 0, 0))['Gxpi2', 0].to_dense()
        h = 0.05
        assert _rates(G, T) == {('H', 'X'): pytest.approx(h, abs=1e-12)}
        assert _generator_infidelity(T, G) == pytest.approx(h**2)
        assert _total_error(T, G) == pytest.approx(h)
        assert rptbl.entanglement_infidelity(T, G, 'pp') == pytest.approx(
            np.sin(h)**2
        )
        assert rptbl.half_diamond_norm(T, G, 'pp') == pytest.approx(
            np.sin(h), rel=1e-6
        )
        assert _generator_infidelity(T, G) == pytest.approx(
            np.sin(h)**2, abs=h**4
        )
        assert _total_error(T, G) == pytest.approx(np.sin(h), abs=h**3)

    def test_model_noise_tutorial_crosstalk_free_model(self):
        # objects/ModelNoise.md: noise built by pyGSTi's own model
        # constructor. S rates are generator rates, not probabilities:
        # a Pauli channel's eigenvalue on P is exp(-2 * sum of s_Q over
        # the Q that anticommute with P).
        pspec = pygsti.processors.QubitProcessorSpec(
            2, ['Gxpi2', 'Gypi2', 'Gcnot'], geometry='line'
        )
        noisy = pygsti.models.create_crosstalk_free_model(
            pspec,
            depolarization_strengths={'Gxpi2': 0.1},
            stochastic_error_probs={'Gypi2': [0.04, 0.05, 0.02]},
            lindblad_error_coeffs={'Gcnot': {('H', 'ZZ'): 0.15}},
        )
        ideal = pygsti.models.create_crosstalk_free_model(pspec)

        def rates(gate):
            return _rates(
                noisy.operation_blks['gates'][gate].to_dense(),
                ideal.operation_blks['gates'][gate].to_dense(),
            )

        assert rates('Gcnot') == {('H', 'ZZ'): pytest.approx(0.15)}

        # Depolarizing: every Pauli eigenvalue is 1 - 4/3 * 0.1.
        s = -np.log(1 - 4 / 3 * 0.1) / 4
        assert rates('Gxpi2') == {
            ('S', P): pytest.approx(s) for P in 'XYZ'
        }

        # Pauli channel with (pX, pY, pZ) = (0.04, 0.05, 0.02).
        pX, pY, pZ = 0.04, 0.05, 0.02
        lX, lY, lZ = 1 - 2 * (pY + pZ), 1 - 2 * (pX + pZ), 1 - 2 * (pX + pY)
        s = rates('Gypi2')
        assert set(s) == {('S', 'X'), ('S', 'Y'), ('S', 'Z')}
        assert np.exp(-2 * (s['S', 'Y'] + s['S', 'Z'])) == pytest.approx(lX)
        assert np.exp(-2 * (s['S', 'X'] + s['S', 'Z'])) == pytest.approx(lY)
        assert np.exp(-2 * (s['S', 'X'] + s['S', 'Y'])) == pytest.approx(lZ)

    def test_model_noise_tutorial_cptp_block_gives_c_and_a(self):
        # objects/ModelNoise.md: the CPTP example's Hermitian S block on
        # (XX, XY, YX) plus H_ZZ. (The tutorial passes it to
        # create_cloud_crosstalk_model, which silently drops the S block,
        # so it is built here directly.) The real parts of the
        # off-diagonal entries are C rates, the imaginary parts A rates;
        # pyGSTi's LindbladErrorgen.coefficients() does that conversion.
        from pygsti.baseobjs import Basis, QubitSpace
        from pygsti.modelmembers.operations import LindbladErrorgen
        from pygsti.modelmembers.operations.lindbladcoefficients import (
            LindbladCoefficientBlock,
        )

        basis = Basis.cast('PP', 16)
        block = np.array([
            [0.05, 0.01 + 0.01j, 0.01],
            [0.01 - 0.01j, 0.05, 0.01 - 0.005j],
            [0.01, 0.01 + 0.005j, 0.05],
        ])
        errgen = LindbladErrorgen(
            [
                LindbladCoefficientBlock(
                    'ham', basis, ['ZZ'], param_mode='elements',
                    initial_block_data=np.array([0.02]),
                ),
                LindbladCoefficientBlock(
                    'other', basis, ['XX', 'XY', 'YX'],
                    param_mode='cholesky', initial_block_data=block,
                ),
            ],
            state_space=QubitSpace(2),
        )
        expected = {
            (label.errorgen_type, ','.join(label.basis_element_labels)):
                float(np.real(rate))
            for label, rate in errgen.coefficients().items()
            if abs(rate) > 1e-12
        }
        assert expected == {
            ('H', 'ZZ'): pytest.approx(0.02),
            ('S', 'XX'): pytest.approx(0.05),
            ('S', 'XY'): pytest.approx(0.05),
            ('S', 'YX'): pytest.approx(0.05),
            ('C', 'XX,XY'): pytest.approx(0.01),
            ('C', 'XX,YX'): pytest.approx(0.01),
            ('C', 'XY,YX'): pytest.approx(0.01),
            ('A', 'XX,XY'): pytest.approx(-0.01),
            ('A', 'XY,YX'): pytest.approx(0.005),
        }
        G = scipy.linalg.expm(errgen.to_dense())
        ours = _rates(G, np.eye(16))
        assert ours.keys() == expected.keys()
        for label, rate in expected.items():
            assert ours[label] == pytest.approx(rate, abs=1e-12)


class TestGSTErrorBudget:

    def test_rows_are_modes_gates_types_and_supports(self, no_error_bar_gst):
        budget = no_error_bar_gst.error_budget
        assert budget.index.names == ['Mode', 'Gate', 'Type', 'Support']
        assert list(budget.columns) == ['generator_infidelity', 'total_error']
        assert list(budget.index) == [
            (mode, gate, typ, 'Q0')
            for mode in ('Target', *FIT_MODES)
            for gate in ('I(0)', 'X90(0)', 'Y90(0)')
            for typ in ('H', 'S', 'C+A')
        ]

    @pytest.mark.parametrize('mode', FIT_MODES)
    def test_rows_sum_to_the_gate_metrics(self, no_error_bar_gst, mode):
        budget = no_error_bar_gst.error_budget
        for name in ('generator_infidelity', 'total_error'):
            for gate, value in getattr(no_error_bar_gst, name)[mode].items():
                assert budget.loc[(mode, gate), name].sum() == (
                    pytest.approx(value)
                )

    def test_metrics_from_the_rates(self, no_error_bar_gst):
        # eps is the sum of the S rates; theta^2 is at least the sum of
        # the squared H rates (C and A can only add to it).
        rates = no_error_bar_gst.error_generator_rates['Rate']
        for gate in ('X90(0)', 'Y90(0)'):
            s = rates.loc[('CPTPLND', gate, 'S')].sum()
            h2 = (rates.loc[('CPTPLND', gate, 'H')]**2).sum()
            total = no_error_bar_gst.total_error['CPTPLND'][gate]
            theta = total - s
            assert theta**2 >= h2 * (1 - 1e-9)
            assert no_error_bar_gst.generator_infidelity['CPTPLND'][
                gate
            ] == pytest.approx(s + theta**2)

    def test_generator_infidelity_near_entanglement_infidelity(
        self, no_error_bar_gst
    ):
        for gate in ('X90(0)', 'Y90(0)'):
            assert no_error_bar_gst.generator_infidelity['CPTPLND'][
                gate
            ] == pytest.approx(
                no_error_bar_gst.entanglement_infidelity['CPTPLND'][gate],
                rel=0.05,
            )

    def test_target_mode_has_no_errors(self, no_error_bar_gst):
        target = no_error_bar_gst.error_budget.loc['Target']
        np.testing.assert_allclose(target.to_numpy(float), 0.0, atol=1e-10)

    def test_hessian_budget_is_ufloats_for_fitted_modes(self, hessian_gst):
        budget = hessian_gst.error_budget
        for (mode, *_), row in budget.iterrows():
            for value in row:
                assert isinstance(value, UFloat) == (mode in FIT_MODES)

    def test_error_bars_do_not_change_the_budget(
        self, hessian_gst, no_error_bar_gst
    ):
        np.testing.assert_allclose(
            unumpy.nominal_values(hessian_gst.error_budget.to_numpy()),
            no_error_bar_gst.error_budget.to_numpy(float),
            rtol=1e-6, atol=1e-10,
        )

    def test_simultaneous_budget_stacks_qubit_labels(
        self, config, no_error_bar_gst
    ):
        gst = SingleQubitGST(qpu=Emulator, config=config, qubits=[0, 1, 2])
        gst._gst = dict.fromkeys((0, 1, 2), no_error_bar_gst)
        budget = gst.error_budget
        assert budget.index.names == [
            'Qubits', 'Mode', 'Gate', 'Type', 'Support'
        ]
        assert len(budget) == 3 * len(no_error_bar_gst.error_budget)
        assert set(gst.total_error) == {0, 1, 2}

    def test_plot_stacks_to_the_total_error(self, hessian_gst, monkeypatch):
        shown = []
        monkeypatch.setattr(
            go.Figure, 'show', lambda fig, *args, **kwargs: shown.append(fig)
        )
        hessian_gst.plot_error_budget()

        (fig,) = shown
        assert fig.layout.barmode == 'relative'
        for k, mode in enumerate(FIT_MODES):
            axis = 'x' if k == 0 else f'x{k + 1}'
            traces = [t for t in fig.data if t.xaxis == axis]
            bars = [t for t in traces if t.type == 'bar']
            # One segment per budget type for the 1 support.
            assert [t.name for t in bars] == [
                'Stochastic Q0', 'Hamiltonian Q0', 'Correlation + Active Q0'
            ]
            gates = list(bars[0].customdata)
            assert 'Target' not in gates
            xaxis = fig.layout['xaxis' if k == 0 else f'xaxis{k + 1}']
            assert list(xaxis.ticktext) == gates
            heights = np.sum([np.asarray(t.y) for t in bars], axis=0)
            totals = [hessian_gst.total_error[mode][g] for g in gates]
            np.testing.assert_allclose(
                heights, [100 * t.n for t in totals], rtol=1e-8
            )
            # Each metric is a line through 3 points per gate (left,
            # center, right) then a gap, with the error bar on the center.
            lines = {t.name: t for t in traces if t.type == 'scatter'}
            assert lines['Total Error'].line.dash == 'solid'
            assert lines['Generator Infidelity'].line.dash == 'dash'
            total_line = lines['Total Error']
            assert total_line.error_y.visible
            np.testing.assert_allclose(
                np.asarray(total_line.y, dtype=float)[1::4],
                [100 * t.n for t in totals],
            )
            np.testing.assert_allclose(
                total_line.error_y.array[1::4], [100 * t.s for t in totals]
            )
            # Hover texts show the uncertainties.
            assert all(
                f'{100 * t.s:.4f}' in text
                for t, text in zip(
                    totals, total_line.hovertext[1::4], strict=True
                )
            )
            assert all(' ± ' in text for text in bars[0].hovertext)


@pytest.fixture(scope='module')
def qi_gst():
    """An analyzed 1Q quantum-instrument GST with Hessian error bars.

    `gst.run()` cannot be used: the Emulator does not produce the
    classified mid-circuit-measurement results that
    `QuantumInstrumentGST.save()` needs. Instead, a pyGSTi-simulated
    dataset is set as `gst._dataset`, which `analyze()` uses as-is.
    """
    gst = QuantumInstrumentGST(
        qpu=Emulator, config=Config(EXAMPLE_CONFIG_PATH), qubits=[0],
        error_bar_method='hessian',
    )
    gst.generate_circuits()
    gst._dataset = pygsti.data.simulate_data(
        gst.target_model.depolarize(op_noise=0.02),
        gst.edesign.all_circuits_needing_data, 2000, seed=3,
    )
    gst.analyze()
    return gst


class TestQuantumInstrumentGSTErrorBars:

    def test_instrument_metrics_match_pygsti(self, qi_gst):
        model = qi_gst.models['full TP']
        target = qi_gst.target_model
        crf = qi_gst.results.estimates['full TP'].confidence_region_factories[
            'stdgaugeopt', 'final'
        ]
        view = crf.view(100 * (2 * norm.cdf(1) - 1))  # 1 sigma
        (instr,) = model.instruments
        for name, fn in (
            ('diamond_norm', rptbl.Instrument_half_diamond_norm),
            ('entanglement_infidelity', rptbl.Instrument_infidelity),
        ):
            expected = rptbl.evaluate(fn(model, target, instr), view)
            ours = getattr(qi_gst, name)['full TP'][_gate_label(instr, model)]
            assert ours.n == pytest.approx(expected.value, rel=1e-8)
            assert ours.s == pytest.approx(expected.errorbar, rel=1e-6)

    def test_summary_has_only_instrument_metrics_for_instruments(
        self, qi_gst
    ):
        row = qi_gst.summary.loc[('full TP', 'MCM(0)')]
        for name, value in row.items():
            if name in ('diamond_norm', 'entanglement_infidelity'):
                assert isinstance(value, UFloat)
            else:
                assert np.isnan(value)

    def test_instrument_member_ptms_have_error_bars(self, qi_gst):
        ptms = qi_gst.ptm['full TP']
        for member in ('MCM(0).p0', 'MCM(0).p1'):
            assert ptms[member].dtype == object
            assert np.all(unumpy.std_devs(ptms[member]) >= 0)


class TestErrorBarHelpers:

    def test_with_errors_leaves_values_without_errors(self):
        values = {'a': 0.5, 'b': np.eye(2)}
        out = _with_errors(values, {'a': 0.1})
        assert isinstance(out['a'], UFloat)
        assert (out['a'].n, out['a'].s) == (0.5, 0.1)
        assert out['b'] is values['b']
        assert _with_errors(values, None) is values

    def test_resample_dataset_keeps_circuits_and_shots(self):
        edesign = smq1Q_XYI.create_gst_experiment_design(2)
        dataset = pygsti.data.simulate_data(
            smq1Q_XYI.target_model().depolarize(op_noise=0.05),
            edesign, 500, seed=1,
        )
        rng = np.random.default_rng(0)
        for model in (None, smq1Q_XYI.target_model()):
            resampled = _resample_dataset(dataset, rng, model)
            assert list(resampled.keys()) == list(dataset.keys())
            for circuit in dataset.keys():
                assert resampled[circuit].total == dataset[circuit].total

    def test_parametric_resample_follows_the_model(self):
        # The ideal model never gives outcome '1' on the empty circuit.
        circuit = pygsti.circuits.Circuit([], line_labels=(0,))
        dataset = pygsti.data.DataSet(outcome_labels=['0', '1'])
        dataset.add_count_dict(circuit, {'0': 60, '1': 40})
        dataset.done_adding_data()
        resampled = _resample_dataset(
            dataset, np.random.default_rng(0), smq1Q_XYI.target_model()
        )
        assert resampled[circuit][('1',)] == 0
        assert resampled[circuit].total == 100

    def test_gauge_optimizing_cptp_models_keeps_gauge_invariants(self):
        # CPTPLND models cannot be gauge-transformed directly; this
        # exercises the conversion to 'full TP'.
        estimate = smq1Q_XYI.target_model().depolarize(op_noise=0.02)
        estimate.set_all_parameterizations('CPTPLND')
        rng = np.random.default_rng(0)
        models = []
        for _ in range(3):
            model = estimate.copy()
            model.from_vector(
                model.to_vector()
                + 1e-3 * rng.standard_normal(model.num_params)
            )
            models.append(model)

        gauged, spam_weight = _gauge_optimize_to_estimate(
            models, estimate, 'CPTPLND'
        )

        assert len(gauged) == len(models)
        assert spam_weight in np.logspace(-4, 0, 13)
        for before, after in zip(models, gauged, strict=True):
            for gl in before.operations:
                # Gate eigenvalues are gauge-invariant.
                np.testing.assert_allclose(
                    np.sort_complex(np.linalg.eigvals(
                        before.operations[gl].to_dense()
                    )),
                    np.sort_complex(np.linalg.eigvals(
                        after.operations[gl].to_dense()
                    )),
                    atol=1e-8,
                )

    def test_gauge_optimization_removes_gauge_differences(self):
        # Copies of the estimate in different (trace-preserving) gauges
        # are the same physical model, so they should all be brought
        # back to the estimate.
        estimate = smq1Q_XYI.target_model().depolarize(op_noise=0.02)
        rng = np.random.default_rng(1)
        models = []
        for _ in range(3):
            gauge = np.eye(4)
            gauge[1:] += 0.05 * rng.standard_normal((3, 4))
            gauge[1:, 0] = 0  # keep the gauge trace-preserving
            model = estimate.copy()
            model.transform_inplace(
                pygsti.models.gaugegroup.FullGaugeGroupElement(gauge)
            )
            models.append(model)

        gauged, _ = _gauge_optimize_to_estimate(models, estimate, 'full TP')

        def dense(model):
            return np.concatenate([
                model.prep.to_dense(),
                *(e.to_dense() for e in model.effects.values()),
                *(op.to_dense().ravel() for op in model.operations.values()),
            ])

        reference = dense(estimate)
        for before, after in zip(models, gauged, strict=True):
            spread_before = np.abs(dense(before) - reference).max()
            spread_after = np.abs(dense(after) - reference).max()
            assert spread_before > 1e-2
            assert spread_after < 0.1 * spread_before

    def test_refit_converged_rejects_stuck_fits(self):
        noisy = smq1Q_XYI.target_model().depolarize(op_noise=0.01)
        dataset = pygsti.data.simulate_data(
            noisy, smq1Q_XYI.create_gst_experiment_design(4), 1000, seed=2
        )
        # The model the data came from is (nearly) as good as the MLE.
        assert _refit_converged(noisy, noisy, dataset)
        # A "refit" whose idle is badly off, as when the optimizer gets
        # stuck, explains the data much worse than the estimate.
        stuck = noisy.copy()
        stuck[()] = smq1Q_XYI.target_model()['Gxpi2', 0].copy()
        assert not _refit_converged(stuck, noisy, dataset)

    def test_refit_converged_accepts_negative_probabilities(
        self, no_error_bar_gst
    ):
        # 'full TP' fits can predict slightly negative probabilities for
        # outcomes that were never observed. A converged refit must
        # still be accepted. (With this seed, comparing the fits with
        # pygsti.tools.logl wrongly rejected it.)
        estimate = no_error_bar_gst.models['full TP']
        resampled = _resample_dataset(
            no_error_bar_gst.dataset, np.random.default_rng(1)
        )
        refit = pygsti.protocols.StandardGST(
            modes=['full TP'], target_model=no_error_bar_gst.target_model,
            verbosity=0,
        ).run(
            pygsti.protocols.ProtocolData(no_error_bar_gst.edesign, resampled),
            disable_checkpointing=True,
        ).estimates['full TP'].models['stdgaugeopt']

        probs = refit.sim.bulk_probs(list(resampled.keys()))
        assert min(min(p.values()) for p in probs.values()) < 0
        assert _refit_converged(refit, estimate, resampled)
