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
import pygsti
import pygsti.report.reportables as rptbl
import pytest
from pygsti.modelpacks import smq1Q_XYI, smq2Q_XYCPHASE
from scipy.stats import norm
from uncertainties import UFloat, unumpy

import qcal.settings as settings
from qcal.backend.emulator import Emulator
from qcal.characterization.tomography.gst import (
    GST,
    QuantumInstrumentGST,
    SingleQubitGST,
    TwoQubitGST,
    _gauge_optimize_to_estimate,
    _refit_converged,
    _resample_dataset,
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
    'entanglement_infidelity', 'jtrace_diff', 'process_infidelity',
    'unitarity',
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
            ours = hessian_gst.diamond_norm[mode][str(gl)]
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
            'jtrace_diff', 'unitarity',
        ]
        assert list(summary.index) == [
            (mode, gate)
            for mode in ('Target', *FIT_MODES)
            for gate in ('[]', 'Gxpi2:0', 'Gypi2:0')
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
        assert summary.loc[(2, 'full TP', 'Gxpi2:0'), 'diamond_norm'] == (
            no_error_bar_gst.diamond_norm['full TP']['Gxpi2:0']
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

        # The csv has a value and an error column per metric.
        csv = pd.read_csv(
            save_path / 'summary.csv', header=[0, 1], index_col=[0, 1]
        )
        for name in gst.summary.columns:
            fit = gst.summary.loc[('full TP', 'Gxpi2:0'), name]
            assert csv.loc[('full TP', 'Gxpi2:0'), (name, 'Value')] == (
                pytest.approx(fit.n)
            )
            assert csv.loc[('full TP', 'Gxpi2:0'), (name, 'Error')] == (
                pytest.approx(fit.s)
            )
            assert np.isnan(csv.loc[('Target', 'Gxpi2:0'), (name, 'Error')])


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
            ours = getattr(qi_gst, name)['full TP'][str(instr)]
            assert ours.n == pytest.approx(expected.value, rel=1e-8)
            assert ours.s == pytest.approx(expected.errorbar, rel=1e-6)

    def test_summary_has_only_instrument_metrics_for_instruments(
        self, qi_gst
    ):
        row = qi_gst.summary.loc[('full TP', 'Iz:0')]
        for name, value in row.items():
            if name in ('diamond_norm', 'entanglement_infidelity'):
                assert isinstance(value, UFloat)
            else:
                assert np.isnan(value)

    def test_instrument_member_ptms_have_error_bars(self, qi_gst):
        ptms = qi_gst.ptm['full TP']
        for member in ('Iz:0.p0', 'Iz:0.p1'):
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
