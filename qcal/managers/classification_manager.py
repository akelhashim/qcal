"""Submodule for managing the classification of data.

The classification of data is handled by the ClassificationManager class.
"""
import copy
import logging
from typing import Any, List, Tuple

from numpy.typing import ArrayLike, NDArray

from qcal.machine_learning.clustering import GMM

logger = logging.getLogger(__name__)


class ClassificationManager:
    """Manager for handling how raw IQ results are classified."""

    def __init__(
        self,
        qubits:   List | Tuple,
        n_levels: int = 2,
        model:    str = 'gmm',
        **kwargs
    ) -> None:
        """Classification manager.

        This class stores a classification model for each qubit. This model can
        be saved and loaded for future use.

        Args:
            qubits (List | Tuple): list of qubits.
            n_levels (int, optional): number of states to classify. Defaults to
                2.
            model (str, optional): classification algorithm. Defaults to 'gmm'.
        """

        self._qubits = qubits
        self._n_levels = n_levels

        if model not in ('gmm',):
            raise ValueError("Only 'gmm' classifier is currently supported!")

        if model == 'gmm':
            self._model = {
                q: GMM(n_components=n_levels, **kwargs) for q in qubits
            }

    def __getitem__(self, qubit: int) -> Any:
        """Classification model used for each qubit.

        Args:
            qubit (int): qubit label.

        Returns:
            Any: qubit classification model.
        """
        return self._model[qubit]

    def __add__(
        self, other: 'ClassificationManager'
    ) -> 'ClassificationManager':
        """Combine two classification managers into a new one.

        Equivalent to ``ClassificationManager.merge(self, other)``.

        Args:
            other (ClassificationManager): manager to combine with this one.

        Returns:
            ClassificationManager: new manager containing the classifiers for
                the qubits of both managers.
        """
        if not isinstance(other, ClassificationManager):
            return NotImplemented
        return ClassificationManager.merge(self, other)

    @classmethod
    def merge(
        cls, *managers: 'ClassificationManager'
    ) -> 'ClassificationManager':
        """Combine several classification managers into a new one.

        The classification models are deep copied, so fitting or modifying
        the merged manager does not affect the original managers (and vice
        versa).

        Args:
            *managers (ClassificationManager): managers to combine. Each
                qubit may appear in only one manager, and all managers must
                classify the same number of levels.

        Returns:
            ClassificationManager: new manager containing the classifiers for
                the qubits of all input managers, in the order given.

        Raises:
            ValueError: if no managers are given, if a qubit appears in more
                than one manager, or if the managers have different
                ``n_levels``.
        """
        if not managers:
            raise ValueError('At least one ClassificationManager is required!')

        n_levels = {m._n_levels for m in managers}
        if len(n_levels) > 1:
            raise ValueError(
                'Cannot merge ClassificationManagers with different n_levels: '
                f'{sorted(n_levels)}.'
            )

        qubits = [q for m in managers for q in m._qubits]
        duplicates = sorted({q for q in qubits if qubits.count(q) > 1})
        if duplicates:
            raise ValueError(
                f'Qubits {duplicates} appear in more than one '
                'ClassificationManager!'
            )

        merged = cls.__new__(cls)
        merged._qubits = tuple(qubits)
        merged._n_levels = n_levels.pop()
        merged._model = {
            q: copy.deepcopy(m._model[q]) for m in managers for q in m._qubits
        }
        return merged

    @property
    def model(self) -> Any:
        """Model used for clustering and classifying the data.

        Returns:
            Any: model.
        """
        return self._model

    def fit(
        self, qubit: int, X: ArrayLike, y: ArrayLike | None = None
    ) -> None:
        """Fit the data.

        Args:
            qubit (int): qubit label.
            X (ArrayLike): data to fit. Array-like of shape
                (n_samples, n_features).
            y (ArrayLike | None, optional): classification labels. Defaults to
                None.
        """
        self._model[qubit].fit(X, y)

    def predict(self, qubit: int, X: ArrayLike) -> NDArray:
        """Predict the classification labels for an array of data.

        Args:
        qubit (int): qubit label.
            X (ArrayLike): data to predict.

        Returns:
            NDArray: classification labels.
        """
        return self._model[qubit].predict(X)
