"""Submodule for defining the basic gate class.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sympy import Matrix


class Gate:
    """Base class for gates, defined by their matrix.

    Every concrete gate (single/two-qubit, single/two-qutrit) subclasses
    this class. A generic ``Gate`` can also be built directly from any
    matrix, e.g. when merging gates.

    Example:
        >>> import numpy as np
        >>> from qcal.gates.gate import Gate
        >>> gate = Gate(np.array([[0, 1], [1, 0]]), 0)
        >>> gate.qubits
        (0,)
        >>> gate.dim
        2
        >>> gate.name
        'Gate'
        >>> Gate(np.eye(4), (0, 1)).is_multi_qubit
        True
        >>> Gate(np.eye(3), 0).is_single_qubit  # a qutrit gate
        False
    """

    __slots__= ['_matrix', '_matrix_key_cache', '_properties', '_unitary']

    def __init__(self,
        matrix: NDArray,
        qubits: int | tuple = None
    ) -> None:
        """Initialize a gate using its matrix definition.

        Args:
            matrix (NDArray): numpy array defining the unitary matrix.
            qubits (int | tuple): qubit label(s).
        """
        self._matrix = matrix
        self._matrix_key_cache = None
        self._unitary = matrix
        self._properties = {
            'alias':  None,
            'dim':    self._matrix.shape[0],
            'locally_equivalent': None,
            'matrix': matrix,
            'name':   'Gate',
            'qubits': qubits if type(qubits) is tuple else (qubits,),
            'params': {},
            'subspace': 'GE'

        }

    def __call__(self) -> Matrix:
        """The sympy expression for the numpy array.

        Returns:
            Matrix: sympy matrix.
        """
        return Matrix(self._matrix.round(3))

    def __repr__(self) -> str:
        """Returns information about the gate.

        Returns:
            str: string representation of the gate.
        """
        return (
            f'{self.qubits} ' + f'{self.name} \n' +
            np.array_repr(np.around(self._matrix, 3)
        ))

    def __str__(self) -> str:
        """Short label of the gate: its name and qubits.

        A subspace other than 'GE' is shown in brackets after the name.
        Parameters (e.g. rotation angles) are not shown; ``repr`` shows
        the full matrix.

        Example:
            >>> from qcal.gates.single_qubit import X90
            >>> from qcal.gates.two_qubit import CZ
            >>> str(X90(0)), str(CZ((0, 1))), str(X90(2, subspace='EF'))
            ('X90(0)', 'CZ(0, 1)', 'X90[EF](2)')

        Returns:
            str: e.g. 'X90(0)' or 'CZ(0, 1)'.
        """
        subspace = '' if self.subspace == 'GE' else f'[{self.subspace}]'
        qubits = ', '.join(str(q) for q in self.qubits)
        return f'{self.name}{subspace}({qubits})'

    def __eq__(self, other: object) -> bool:
        """Check equality between two gates.

        Two gates are equal if they have the same name, qubits, subspace,
        params, and matrix. Comparing the matrix matters for generic gates
        (e.g. from ``merge_gates``), which all share the name ``'Gate'``
        and empty params regardless of the unitary they implement.

        Example:
            >>> import numpy as np
            >>> from qcal.gates.gate import Gate
            >>> Gate(np.eye(2), 0) == Gate(np.eye(2), 0)
            True
            >>> Gate(np.eye(2), 0) == Gate(np.diag([1, -1]), 0)
            False
            >>> Gate(np.eye(2), 0) == Gate(np.eye(2), 1)
            False

        Args:
            other (object): object to compare against.

        Returns:
            bool: True if the gates are equal, False otherwise.
        """
        if not isinstance(other, Gate):
            return NotImplemented
        return (
            self.name == other.name
            and self.qubits == other.qubits
            and self.subspace == other.subspace
            and _values_equal(
                self._properties.get('params', {}),
                other._properties.get('params', {}),
            )
            and self._matrix_key() == other._matrix_key()
        )

    def __hash__(self) -> int:
        """Hash the gate by its name, qubits, subspace, and matrix.

        Example:
            >>> import numpy as np
            >>> from qcal.gates.gate import Gate
            >>> len({Gate(np.eye(2), 0), Gate(np.eye(2), 0)})
            1
            >>> len({Gate(np.eye(2), 0), Gate(np.diag([1, -1]), 0)})
            2

        Returns:
            int: hash of the gate.
        """
        return hash(
            (self.name, self.qubits, self.subspace, self._matrix_key())
        )

    def _repr_html_(self):
        """Returns information about the gate.

        Returns:
            html: html representation of the gate.
        """
        df = pd.DataFrame([
            [(pd.DataFrame(self._matrix)
                .style
                .format(precision=3)
                .hide(axis='index')
                .hide(axis='columns')
                .set_table_attributes('class="matrix"')
                .to_html()
            )]
        ], dtype="object")
        df.index = [self.qubits]
        df.columns = ['Matrix']
        df.insert(0, 'Gate', [self.name])

        df_styler = df.style.set_table_styles([
            {"selector": ".matrix", "props": "position: relative;"},
            {"selector": ".matrix:before, .matrix:after",
             "props":  'content: ""; position: absolute; top: 0; border: 1px \
                solid #000; width: 6px; height: 100%;'
            },
            {"selector": ".matrix:before",
             "props": "left: -0px; border-right: -0;"},
            {"selector": ".matrix:after",
              "props": "right: -0px; border-left: 0;"}
        ])

        return df_styler.to_html()

    @property
    def alias(self) -> str:
        """The alias(es) of the gate.

        Returns:
            str: alias of the gate.
        """
        return self._properties['alias']

    @property
    def dim(self) -> int:
        """The Hilbert space dimension of the unitary operator.

        Returns:
            int: Hilbert space dimension.
        """
        return self._properties['dim']

    @property
    def is_single_qubit(self) -> bool:
        """Whether or not the gate acts on a single qubit.

        Returns:
            bool: single-qubit gate or not.
        """
        return len(self.qubits) == 1 and self.dim == 2

    @property
    def is_single_qudit(self) -> bool:
        """Whether or not the gate acts on a single qudit.

        Returns:
            bool: single-qudit gate or not.
        """
        return len(self.qudits) == 1

    @property
    def is_multi_qubit(self) -> bool:
        """Whether or not the gate acts on multiple qubits.

        Returns:
            bool: multi-qubit gate or not.
        """
        return len(self.qubits) > 1 and self.dim == 2 ** len(self.qubits)

    @property
    def is_multi_qudit(self) -> bool:
        """Whether or not the gate acts on multiple qudits.

        Returns:
            bool: multi-qudit gate or not.
        """
        return len(self.qudits) > 1

    @property
    def is_identity(self) -> bool:
        """Whether or not the gate is the identity, up to global phase.

        This is determined from the gate's ideal matrix. Non-unitary
        operations (measurements, reset) are never the identity.

        Example:
            >>> import numpy as np
            >>> from qcal.gates.gate import Gate
            >>> from qcal.gates.single_qubit import Meas, X
            >>> Gate(1j * np.eye(2), 0).is_identity
            True
            >>> X(0).is_identity
            False
            >>> Meas(0).is_identity
            False

        Returns:
            bool: identity or not.
        """
        if self.unitary is None:
            return False
        matrix = np.asarray(self._matrix)
        phase = matrix[0, 0]
        return bool(
            np.isclose(abs(phase), 1.0)
            and np.allclose(matrix, phase * np.eye(len(matrix)))
        )

    @property
    def is_measurement(self) -> bool:
        """Whether or not gate is a measurement operation.

        Returns:
            bool: measurement or not.
        """
        return False

    @property
    def locally_equivalent(self) -> str:
        """The names of the locally-equivalent gates.

        Returns:
            str: names of the locally-equivalent gates.
        """
        return self._properties['locally_equivalent']

    @property
    def matrix(self) -> NDArray:
        """The numpy array of the matrix.

        Returns:
            NDArray: numpy array of the matrix.
        """
        return self._matrix

    @property
    def unitary(self) -> NDArray:
        """The unitary matrix of the gate in the full qudit space.

        For 2×2 gates with ``subspace='EF'``, the matrix is embedded
        into the |1⟩–|2⟩ block of a 3×3 qutrit space. All other
        gates are returned as-is::

            2x2 matrix         3x3 unitary (subspace='EF')

                                     |0>  |1>  |2>
            [ a  b ]           |0> [  1    0    0 ]
            [ c  d ]    -->    |1> [  0    a    b ]
                               |2> [  0    c    d ]

        A measured unitary set via the setter replaces the ideal one here
        (and is embedded in the same way), while ``matrix`` keeps the
        ideal matrix.

        Example:
            >>> import numpy as np
            >>> from qcal.gates.single_qubit import X
            >>> X(0).unitary.real
            array([[0., 1.],
                   [1., 0.]])
            >>> X(0, subspace='EF').unitary.real
            array([[1., 0., 0.],
                   [0., 0., 1.],
                   [0., 1., 0.]])
            >>> gate = X(0)
            >>> gate.unitary = 0.99 * gate.matrix
            >>> gate.unitary.real
            array([[0.  , 0.99],
                   [0.99, 0.  ]])
            >>> gate.matrix.real
            array([[0., 1.],
                   [1., 0.]])

        Returns:
            NDArray: numpy array of the unitary matrix, or None for
                non-unitary operations (measurements, reset).
        """
        if (self._properties['subspace'] == 'EF'
                and self._unitary.shape[0] == 2):
            U = np.eye(3, dtype=complex)
            U[1:3, 1:3] = self._unitary
            return U
        return self._unitary

    @unitary.setter
    def unitary(self, matrix: NDArray) -> None:
        """Set a measured (potentially imperfect) unitary matrix.

        Args:
            matrix (NDArray): numpy array of the measured unitary.
        """
        self._unitary = matrix

    @property
    def name(self) -> str:
        """The name of the gate.

        Returns:
            str: name of the gate.
        """
        return self._properties['name']

    @property
    def params(self) -> dict:
        """The parameters of the gate.

        Returns:
            dict: gate parameters.
        """
        return self._properties['params']

    @property
    def properties(self) -> dict:
        """Properties of the gate.

        Returns:
            Dict: gate properties.
        """
        return self._properties

    @property
    def subspace(self) -> str:
        """Subspace (GE or EF) within which the gate acts.

        Returns:
            str: GE or EF.
        """
        return self._properties['subspace']

    @property
    def qubits(self) -> tuple:
        """The qubit(s) that the gate acts on.

        Returns:
            tuple: qubit label(s).
        """
        return self._properties['qubits']

    @property
    def qudits(self) -> tuple:
        """The qudit(s) that the gate acts on.

        Returns:
            tuple: qudit label(s).
        """
        return self.qubits

    def _matrix_key(self) -> tuple:
        """Exact, hashable fingerprint of the gate's matrix.

        Adding 0 maps -0.0 to 0.0, so matrices which compare equal
        elementwise always produce the same key.

        The key is computed once and cached, since it is used by
        ``__hash__`` and ``__eq__`` on hot cached paths (e.g. Pauli
        conjugation). Gate matrices must therefore not be mutated in
        place after the gate is hashed or compared.

        Returns:
            tuple: matrix shape and the bytes of its complex entries.
        """
        # getattr: gates unpickled from older versions lack this slot.
        if getattr(self, '_matrix_key_cache', None) is None:
            matrix = np.asarray(self._matrix, dtype=complex) + 0
            self._matrix_key_cache = (matrix.shape, matrix.tobytes())
        return self._matrix_key_cache


def _values_equal(a: Any, b: Any) -> bool:
    """Compare gate parameter values, including numpy arrays.

    Params may hold arrays (e.g. the rotation axis of ``H`` or ``Rn``),
    for which ``==`` is elementwise and has no single truth value.

    Args:
        a (Any): first value.
        b (Any): second value.

    Returns:
        bool: True if the values are equal, False otherwise.
    """
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(
            _values_equal(a[k], b[k]) for k in a
        )
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(
            _values_equal(x, y) for x, y in zip(a, b, strict=True)
        )
    return bool(a == b)
