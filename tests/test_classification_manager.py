"""Unit tests for qcal.managers.classification_manager."""
import numpy as np
import pytest

from qcal.machine_learning.clustering import GMM
from qcal.managers.classification_manager import ClassificationManager


def _two_cluster_data(seed=0, offset=5.0):
    rng = np.random.default_rng(seed)
    return np.vstack([
        rng.standard_normal((50, 2)) + np.array([0, 0]),
        rng.standard_normal((50, 2)) + np.array([offset, offset]),
    ])


class TestConstruction:

    def test_builds_one_gmm_per_qubit(self):
        cm = ClassificationManager(qubits=(0, 1, 2))

        assert set(cm.model.keys()) == {0, 1, 2}
        assert all(isinstance(m, GMM) for m in cm.model.values())

    def test_n_levels_sets_n_components(self):
        cm = ClassificationManager(qubits=(0,), n_levels=3)

        assert cm.model[0].n_components == 3

    def test_kwargs_forwarded_to_gmm(self):
        cm = ClassificationManager(qubits=(0,), covariance_type='diag')

        assert cm.model[0].covariance_type == 'diag'

    def test_unsupported_model_raises(self):
        with pytest.raises(ValueError, match='gmm'):
            ClassificationManager(qubits=(0,), model='bogus')

    @pytest.mark.parametrize('bad_model', ['', 'g', 'm', 'gm', 'mm'])
    def test_substrings_of_gmm_are_rejected(self, bad_model):
        # Regression test: the original validation was
        # `assert model in ('gmm')`, where `('gmm')` is just the
        # string 'gmm' (no trailing comma -> no tuple), making it a
        # substring check that silently accepted any of these.
        with pytest.raises(ValueError, match='gmm'):
            ClassificationManager(qubits=(0,), model=bad_model)


class TestGetItem:

    def test_returns_model_for_qubit(self):
        cm = ClassificationManager(qubits=(0, 1))
        assert cm[1] is cm.model[1]


class TestFit:

    def test_fit_delegates_to_underlying_model(self):
        cm = ClassificationManager(qubits=(0,))
        X = _two_cluster_data()

        cm.fit(0, X)

        assert cm[0].is_fitted is True


class TestMerge:

    def test_merge_combines_qubits_and_fitted_models(self):
        cm1 = ClassificationManager(qubits=(0, 1))
        cm2 = ClassificationManager(qubits=(2,))
        X = _two_cluster_data()
        cm1.fit(0, X)
        cm2.fit(2, X)

        merged = ClassificationManager.merge(cm1, cm2)

        assert merged._qubits == (0, 1, 2)
        assert set(merged.model.keys()) == {0, 1, 2}
        assert merged[0].is_fitted and merged[2].is_fitted
        np.testing.assert_array_equal(
            merged.predict(2, X), cm2.predict(2, X)
        )

    def test_add_operator_matches_merge(self):
        cm1 = ClassificationManager(qubits=(0,))
        cm2 = ClassificationManager(qubits=(1,))

        merged = cm1 + cm2

        assert isinstance(merged, ClassificationManager)
        assert merged._qubits == (0, 1)

    def test_merge_three_managers(self):
        cms = [ClassificationManager(qubits=(q,)) for q in range(3)]

        merged = ClassificationManager.merge(*cms)

        assert merged._qubits == (0, 1, 2)

    def test_merged_models_are_independent_copies(self):
        cm1 = ClassificationManager(qubits=(0,))
        cm2 = ClassificationManager(qubits=(1,))

        merged = cm1 + cm2
        merged.fit(0, _two_cluster_data())

        assert merged[0] is not cm1[0]
        assert not cm1[0].is_fitted

    def test_merge_preserves_n_levels(self):
        cm1 = ClassificationManager(qubits=(0,), n_levels=3)
        cm2 = ClassificationManager(qubits=(1,), n_levels=3)

        merged = cm1 + cm2

        assert merged._n_levels == 3
        assert merged[1].n_components == 3

    def test_overlapping_qubits_raise(self):
        cm1 = ClassificationManager(qubits=(0, 1))
        cm2 = ClassificationManager(qubits=(1, 2))

        with pytest.raises(ValueError, match=r'\[1\]'):
            cm1 + cm2

    def test_mismatched_n_levels_raise(self):
        cm1 = ClassificationManager(qubits=(0,), n_levels=2)
        cm2 = ClassificationManager(qubits=(1,), n_levels=3)

        with pytest.raises(ValueError, match='n_levels'):
            cm1 + cm2

    def test_merge_with_no_managers_raises(self):
        with pytest.raises(ValueError):
            ClassificationManager.merge()

    def test_add_non_manager_raises_type_error(self):
        with pytest.raises(TypeError):
            ClassificationManager(qubits=(0,)) + 1


class TestPredict:

    def test_predict_returns_labels_for_each_sample(self):
        cm = ClassificationManager(qubits=(0,))
        X = _two_cluster_data()
        cm.fit(0, X)

        labels = cm.predict(0, X)

        assert len(labels) == len(X)
        assert set(labels) <= {0, 1}
