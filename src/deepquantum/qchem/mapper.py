"""Quantum chemistry helpers for photonic simulations.

This module builds molecular fermionic Hamiltonians with OpenFermion/PySCF and maps
fixed-particle electronic-structure problems to bosonic Fock-space representations for
photonic qumode circuits.
"""

import math
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from openfermion import FermionOperator


def _is_strict_int(value: Any) -> bool:
    """Return True if ``value`` is an integer scalar and not a boolean."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_1d_sequence(value: Any) -> bool:
    """Return True if ``value`` is a non-string Sequence or a 1D NumPy array."""
    if isinstance(value, (str, bytes)):
        return False
    if isinstance(value, np.ndarray):
        return value.ndim == 1
    return isinstance(value, Sequence)


def _validate_non_negative_tol(value: Any, name: str) -> float:
    """Validate that a tolerance parameter is a finite non-negative real number (not bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f'{name} must be a finite non-negative number.')
    tol = float(value)
    if tol < 0 or not math.isfinite(tol):
        raise ValueError(f'{name} must be a finite non-negative number.')
    return tol


def _normalize_geometry(
    geometry: Sequence[tuple[str, Sequence[float]]],
) -> tuple[tuple[str, tuple[float, float, float]], ...]:
    """Validate and normalize molecular geometry into an immutable tuple."""
    if isinstance(geometry, (str, bytes)) or not isinstance(geometry, Sequence) or len(geometry) == 0:
        raise ValueError('geometry must be a non-empty sequence of (atom_symbol, (x, y, z)) entries.')
    normalized: list[tuple[str, tuple[float, float, float]]] = []
    for entry in geometry:
        if isinstance(entry, (str, bytes)) or not isinstance(entry, Sequence) or len(entry) != 2:
            raise ValueError('Each geometry entry must be a (atom_symbol, (x, y, z)) pair.')
        symbol, coords = entry
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError('Each atom symbol in geometry must be a non-empty string.')
        if not _is_1d_sequence(coords) or len(coords) != 3:
            raise ValueError(f'Coordinates for atom {symbol!r} must be a 3-element sequence of real numbers.')
        parsed_coords: list[float] = []
        for coord in coords:
            if isinstance(coord, bool) or not isinstance(coord, (int, float, np.integer, np.floating)):
                raise ValueError(f'Coordinates for atom {symbol!r} must be finite real numbers.')
            val = float(coord)
            if not math.isfinite(val):
                raise ValueError(f'Coordinates for atom {symbol!r} must be finite real numbers.')
            parsed_coords.append(val)
        normalized.append((symbol.strip(), (parsed_coords[0], parsed_coords[1], parsed_coords[2])))
    return tuple(normalized)


def _normalize_orbital_indices(indices: Sequence[int] | None, name: str) -> tuple[int, ...]:
    """Validate and normalize spatial orbital indices into a duplicate-free tuple."""
    if indices is None:
        return ()
    if not _is_1d_sequence(indices):
        raise ValueError(f'{name} must be a sequence of non-negative integers.')
    normalized: list[int] = []
    seen: set[int] = set()
    for idx in indices:
        if not _is_strict_int(idx) or int(idx) < 0:
            raise ValueError(f'All entries in {name} must be non-negative integers.')
        idx_int = int(idx)
        if idx_int in seen:
            raise ValueError(f'{name} must not contain duplicate orbital indices.')
        seen.add(idx_int)
        normalized.append(idx_int)
    return tuple(normalized)


def _apply_annihilation(state: tuple[int, ...], k: int) -> tuple[tuple[int, ...], int] | None:
    r"""Apply the annihilation operator :math:`f_k` to a Slater determinant.

    Args:
        state: An ordered tuple of occupied spin-orbital indices :math:`(p_1, \dots, p_N)`
            satisfying :math:`p_1 < p_2 < \dots < p_N`.
        k: Spin-orbital index to annihilate.

    Returns:
        ``(new_state, sign)`` if ``k`` is occupied, or ``None`` if the result vanishes.
    """
    if k not in state:
        return None
    pos = state.index(k)
    sign = -1 if pos % 2 else 1
    new_state = state[:pos] + state[pos + 1 :]
    return new_state, sign


def _apply_creation(state: tuple[int, ...], k: int) -> tuple[tuple[int, ...], int] | None:
    r"""Apply the creation operator :math:`f^\dagger_k` to a Slater determinant.

    Args:
        state: An ordered tuple of occupied spin-orbital indices :math:`(p_1, \dots, p_N)`
            satisfying :math:`p_1 < p_2 < \dots < p_N`.
        k: Spin-orbital index to create.

    Returns:
        ``(new_state, sign)`` if ``k`` is unoccupied, or ``None`` if the result vanishes.
    """
    if k in state:
        return None
    pos = sum(1 for p in state if p < k)
    sign = -1 if pos % 2 else 1
    new_state = state[:pos] + (k,) + state[pos:]
    return new_state, sign


def _apply_one_body(ket: tuple[int, ...], p: int, q: int) -> tuple[tuple[int, ...], float] | None:
    r"""Apply the one-body excitation :math:`f^\dagger_p f_q` to ``ket``."""
    step1 = _apply_annihilation(ket, q)
    if step1 is None:
        return None
    int1, sign1 = step1
    step2 = _apply_creation(int1, p)
    if step2 is None:
        return None
    final_state, sign2 = step2
    return final_state, float(sign1 * sign2)


def _apply_two_body(ket: tuple[int, ...], p: int, q: int, r: int, s: int) -> tuple[tuple[int, ...], float] | None:
    r"""Apply the two-body excitation :math:`f^\dagger_p f^\dagger_q f_r f_s` to ``ket``."""
    step1 = _apply_annihilation(ket, s)
    if step1 is None:
        return None
    int1, sign_s = step1
    step2 = _apply_annihilation(int1, r)
    if step2 is None:
        return None
    int2, sign_r = step2
    step3 = _apply_creation(int2, q)
    if step3 is None:
        return None
    int3, sign_q = step3
    step4 = _apply_creation(int3, p)
    if step4 is None:
        return None
    final_state, sign_p = step4
    return final_state, float(sign_p * sign_q * sign_r * sign_s)


def _extract_integrals(
    fermion_op: 'FermionOperator',
    *,
    imag_atol: float = 1e-12,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int, int, int], float], float]:
    r"""Extract real 0-, 1-, and 2-body integrals from a normal-ordered ``FermionOperator``.

    Assumes ``fermion_op`` is a real-valued, particle-number-conserving, normal-ordered
    molecular Hamiltonian whose non-constant terms have the exact operator order
    :math:`f^\dagger_p f_q` (one-body) or :math:`f^\dagger_p f^\dagger_q f_r f_s` (two-body).
    Non-normal-ordered terms, unsupported body ranks, or complex coefficients with
    ``abs(imag) > imag_atol`` raise ``ValueError``.

    Args:
        fermion_op: Input OpenFermion ``FermionOperator``.
        imag_atol: Tolerance below which tiny imaginary rounding noise is treated as zero.

    Returns:
        ``(one_body, two_body, constant)`` where ``one_body`` maps ``(p, q) -> h_pq``,
        ``two_body`` maps ``(p, q, r, s) -> v_pqrs``, and ``constant`` is the scalar offset.
    """
    imag_atol = _validate_non_negative_tol(imag_atol, 'imag_atol')

    one_body: dict[tuple[int, int], float] = {}
    two_body: dict[tuple[int, int, int, int], float] = {}
    constant = 0.0

    for term, coeff in fermion_op.terms.items():
        if coeff == 0:
            continue
        if abs(np.imag(coeff)) > imag_atol:
            raise ValueError(
                'Complex Hamiltonian coefficients are not supported; expected a real-valued molecular Hamiltonian.'
            )
        real_coeff = float(np.real(coeff))
        dag_pattern = tuple(dag for _, dag in term)

        if dag_pattern == ():
            constant += real_coeff
        elif dag_pattern == (1, 0):
            (p, _), (q, _) = term
            one_body[(p, q)] = one_body.get((p, q), 0.0) + real_coeff
        elif dag_pattern == (1, 1, 0, 0):
            (p, _), (q, _), (r, _), (s, _) = term
            two_body[(p, q, r, s)] = two_body.get((p, q, r, s), 0.0) + real_coeff
        else:
            raise ValueError(
                'fermion_op must be a normal-ordered molecular Hamiltonian containing only '
                '0-, 1-, and 2-body number-conserving terms; apply openfermion.normal_ordered(...) first if needed.'
            )

    return one_body, two_body, constant


def _compute_hamiltonian_matrix(
    fermion_op: 'FermionOperator',
    n: int,
    m: int,
    *,
    atol: float = 1e-8,
    imag_atol: float = 1e-12,
) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    """Compute the real Hamiltonian matrix in the ``n``-particle, ``m``-spin-orbital subspace.

    The constant energy term of ``fermion_op`` is excluded from the returned matrix.

    Args:
        fermion_op: Normal-ordered real OpenFermion molecular Hamiltonian.
        n: Number of active electrons.
        m: Number of active spin-orbitals.
        atol: Magnitude threshold below which extracted one-/two-body integrals are skipped.
        imag_atol: Tolerance for imaginary coefficient noise.

    Returns:
        ``(h_matrix, basis)`` where ``h_matrix`` has shape ``(C(m, n), C(m, n))`` and
        ``basis`` is the ordered list of ``n``-electron Slater determinants.
    """
    if not _is_strict_int(n) or n < 0:
        raise ValueError('The number of active electrons n must be a non-negative integer.')
    if not _is_strict_int(m) or m < n:
        raise ValueError('The number of active spin orbitals m must be an integer >= n.')
    atol = _validate_non_negative_tol(atol, 'atol')

    basis = list(combinations(range(m), n))
    basis_to_idx = {state: idx for idx, state in enumerate(basis)}
    dim = len(basis)

    h_integrals, v_integrals, _ = _extract_integrals(fermion_op, imag_atol=imag_atol)
    h_matrix = np.zeros((dim, dim), dtype=np.float64)

    for (p, q), h_pq in h_integrals.items():
        if p < 0 or q < 0 or p >= m or q >= m:
            raise ValueError(f'One-body orbital indices {(p, q)} are out of range for m={m} spin orbitals.')
        if abs(h_pq) < atol:
            continue
        for j, ket in enumerate(basis):
            applied = _apply_one_body(ket, p, q)
            if applied is not None:
                bra, sign = applied
                h_matrix[basis_to_idx[bra], j] += h_pq * sign

    for (p, q, r, s), v_pqrs in v_integrals.items():
        if min(p, q, r, s) < 0 or max(p, q, r, s) >= m:
            raise ValueError(f'Two-body orbital indices {(p, q, r, s)} are out of range for m={m} spin orbitals.')
        if abs(v_pqrs) < atol:
            continue
        for j, ket in enumerate(basis):
            applied = _apply_two_body(ket, p, q, r, s)
            if applied is not None:
                bra, sign = applied
                h_matrix[basis_to_idx[bra], j] += v_pqrs * sign

    return h_matrix, basis


def _dms_bosonic_state(fermion_state: tuple[int, ...]) -> tuple[int, ...]:
    """Map an ordered ``n``-electron Slater determinant to its DMS bosonic Fock occupation tuple."""
    n = len(fermion_state)
    if n == 0:
        return ()
    q = [0] * n
    q[n - 1] = fermion_state[0]
    for j in range(1, n):
        q[j - 1] = fermion_state[n - j] - fermion_state[n - j - 1] - 1
    return tuple(q)


def _get_dms_mapping(
    h_f: np.ndarray,
    n: int,
    m: int,
    *,
    atol: float = 0.0,
) -> tuple[list[tuple[float, tuple[int, ...], tuple[int, ...]]], dict[int, list[Any]]]:
    """Convert a fermionic subspace Hamiltonian matrix to sparse DMS bosonic Fock transitions."""
    atol = _validate_non_negative_tol(atol, 'atol')
    f_basis = list(combinations(range(m), n))
    dim = len(f_basis)
    if h_f.shape != (dim, dim):
        raise ValueError(f'Expected h_f with shape {(dim, dim)}, got {h_f.shape}.')

    mapping: dict[int, list[Any]] = {}
    for i, p in enumerate(f_basis):
        mapping[i] = ['F:', p, 'B:', _dms_bosonic_state(p)]

    rows, cols = np.nonzero(np.abs(h_f) > atol)
    fock_mapping = [(float(h_f[k, j]), mapping[k][-1], mapping[j][-1]) for k, j in zip(rows, cols, strict=True)]
    return fock_mapping, mapping


@dataclass(frozen=True)
class FermionToBosonConfig:
    """Validated, immutable configuration for :class:`FermionToBosonMapper`.

    Args:
        geometry: Molecular structure, for example
            ``[('H', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 0.74))]``.
        basis: Quantum chemistry basis set such as ``'sto-3g'`` or ``'6-31g'``.
        multiplicity: Spin multiplicity ``2S + 1`` (positive integer).
        charge: Net molecular charge.
        n_electrons: Total number of electrons in the full molecular system.
        occupied_indices: Spatial orbital indices frozen as doubly occupied core orbitals.
            Default: ``()``
        active_indices: Spatial orbital indices forming the active space. When ``None``, all
            spatial orbitals outside ``occupied_indices`` are used after running PySCF.
            Default: ``None``
    """

    geometry: tuple[tuple[str, tuple[float, float, float]], ...]
    basis: str
    multiplicity: int
    charge: int
    n_electrons: int
    occupied_indices: tuple[int, ...] = ()
    active_indices: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        geometry = _normalize_geometry(self.geometry)
        if not isinstance(self.basis, str) or not self.basis.strip():
            raise ValueError('basis must be a non-empty string.')
        if not _is_strict_int(self.multiplicity) or int(self.multiplicity) < 1:
            raise ValueError('multiplicity must be an integer >= 1.')
        if not _is_strict_int(self.charge):
            raise ValueError('charge must be an integer.')
        if not _is_strict_int(self.n_electrons) or int(self.n_electrons) < 0:
            raise ValueError('n_electrons must be a non-negative integer.')

        multiplicity = int(self.multiplicity)
        charge = int(self.charge)
        n_electrons = int(self.n_electrons)
        unpaired = multiplicity - 1
        if n_electrons < unpaired or (n_electrons - unpaired) % 2 != 0:
            raise ValueError(
                f'multiplicity={multiplicity} is incompatible with n_electrons={n_electrons}: '
                'n_electrons - (multiplicity - 1) must be a non-negative even integer.'
            )

        occupied = _normalize_orbital_indices(self.occupied_indices, 'occupied_indices')
        active = (
            None if self.active_indices is None else _normalize_orbital_indices(self.active_indices, 'active_indices')
        )
        if active is not None and set(occupied).intersection(active):
            raise ValueError('occupied_indices and active_indices must be disjoint.')

        n_active_electrons = n_electrons - 2 * len(occupied)
        if n_active_electrons < 0:
            raise ValueError('The number of active electrons must be non-negative.')
        if n_active_electrons < unpaired:
            raise ValueError(
                f'Active space has {n_active_electrons} electron(s) after freezing {len(occupied)} '
                f'core orbital(s), which cannot accommodate {unpaired} unpaired electron(s) for '
                f'multiplicity={multiplicity}.'
            )
        if active is not None:
            if 2 * len(active) < n_active_electrons:
                raise ValueError('The number of active spin orbitals must be at least the number of active electrons.')
            n_alpha = (n_active_electrons + unpaired) // 2
            if len(active) < n_alpha:
                raise ValueError(
                    f'Active space has {len(active)} spatial orbital(s), which cannot hold {n_alpha} '
                    f'majority-spin electron(s) for n_active={n_active_electrons} and multiplicity={multiplicity}.'
                )

        object.__setattr__(self, 'geometry', geometry)
        object.__setattr__(self, 'basis', self.basis.strip())
        object.__setattr__(self, 'multiplicity', multiplicity)
        object.__setattr__(self, 'charge', charge)
        object.__setattr__(self, 'n_electrons', n_electrons)
        object.__setattr__(self, 'occupied_indices', occupied)
        object.__setattr__(self, 'active_indices', active)


class FermionToBosonMapper:
    r"""Map molecular fermionic Hamiltonians to bosonic Fock-space representations.

    This class uses OpenFermion and PySCF (optional extra ``deepquantum[qchem]``) to compute
    the molecular electronic Hamiltonian and applies the Dhar-Mandal-Suryanarayana (DMS)
    bijection to map the fixed-particle fermionic subspace onto bosonic Fock states for
    photonic qumode simulations.

    Important semantics and boundaries:

    - **Constant energy offset**: The scalar constant term (nuclear repulsion plus frozen-core
      energy) is stored separately in ``self.constant`` and is **not** included on the diagonal
      of ``h_matrix`` or in the mapped ``h_fock`` terms. Total molecular eigenvalues are given
      by ``eigval(h_matrix) + self.constant``.
    - **Real normal-ordered molecular Hamiltonians**: The subspace builder expects a real-valued,
      particle-number-conserving, normal-ordered molecular Hamiltonian with 0-, 1-, and 2-body
      terms (as returned by OpenFermion's ``get_fermion_operator(hamiltonian)``). Complex
      coefficients above numerical noise or non-normal-ordered terms raise ``ValueError``.
    - **Integral truncation**: In :meth:`construct_h_fermion`, one- and two-body integrals with
      magnitude strictly below ``atol`` (default ``1e-8``) are omitted when assembling
      ``h_matrix``.

    Args:
        geometry: Molecular structure, e.g.
            ``[('H', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 0.74))]``. Required unless ``config`` is
            provided.
        basis: Quantum chemistry basis set (e.g. ``'sto-3g'``, ``'6-31g'``). Required unless
            ``config`` is provided.
        multiplicity: Spin multiplicity ``2S + 1`` (usually ``1`` for closed-shell). Required
            unless ``config`` is provided.
        charge: Net charge of the molecule. Required unless ``config`` is provided.
        n_electrons: Total number of electrons in the full system. Required unless ``config`` is
            provided.
        occupied_indices: Spatial orbital indices frozen as doubly occupied core orbitals.
            Default: ``None`` (no frozen core)
        active_indices: Spatial orbital indices that define the active space. When ``None``, all
            spatial orbitals outside ``occupied_indices`` are selected after running PySCF.
            Default: ``None``
        config: Optional pre-built :class:`FermionToBosonConfig`. Cannot be combined with the
            individual molecular arguments above. Default: ``None``
    """

    def __init__(
        self,
        geometry: Sequence[tuple[str, Sequence[float]]] | None = None,
        basis: str | None = None,
        multiplicity: int | None = None,
        charge: int | None = None,
        n_electrons: int | None = None,
        occupied_indices: Sequence[int] | None = None,
        active_indices: Sequence[int] | None = None,
        *,
        config: FermionToBosonConfig | None = None,
    ) -> None:
        raw_fields = (geometry, basis, multiplicity, charge, n_electrons, occupied_indices, active_indices)
        if config is not None:
            if any(field is not None for field in raw_fields):
                raise ValueError('Pass either config or individual molecular arguments, not both.')
            if not isinstance(config, FermionToBosonConfig):
                raise TypeError(f'config must be a FermionToBosonConfig, got {type(config).__name__}.')
            resolved_config = config
        else:
            missing = [
                name
                for name, value in (
                    ('geometry', geometry),
                    ('basis', basis),
                    ('multiplicity', multiplicity),
                    ('charge', charge),
                    ('n_electrons', n_electrons),
                )
                if value is None
            ]
            if missing:
                raise ValueError(f'Missing required molecular argument(s): {", ".join(missing)}.')
            assert geometry is not None
            assert basis is not None
            assert multiplicity is not None
            assert charge is not None
            assert n_electrons is not None
            resolved_config = FermionToBosonConfig(
                geometry=geometry,  # type: ignore[arg-type]
                basis=basis,
                multiplicity=multiplicity,
                charge=charge,
                n_electrons=n_electrons,
                occupied_indices=occupied_indices,  # type: ignore[arg-type]
                active_indices=active_indices,  # type: ignore[arg-type]
            )

        self.config = resolved_config
        self.geometry = resolved_config.geometry
        self.basis = resolved_config.basis
        self.multiplicity = resolved_config.multiplicity
        self.charge = resolved_config.charge
        self.n_electrons = resolved_config.n_electrons
        self.occupied_indices = resolved_config.occupied_indices
        self.active_indices = resolved_config.active_indices
        self.n = self.n_electrons - 2 * len(self.occupied_indices)
        self.m: int | None = None if self.active_indices is None else 2 * len(self.active_indices)

        self.molecule: Any = None
        self.hamiltonian: Any = None
        self.constant: float | None = None
        self.fermion_op: Any = None
        self.basis_f: list[tuple[int, ...]] | None = None
        self.h_matrix: np.ndarray | None = None
        self.h_fock: list[tuple[float, tuple[int, ...], tuple[int, ...]]] | None = None
        self.map_dic: dict[int, list[Any]] | None = None

    def construct_h_fermion(self, atol: float = 1e-8) -> np.ndarray:
        """Build the molecular fermionic Hamiltonian matrix in the active ``n``-electron subspace.

        Runs SCF and FCI with PySCF via OpenFermion, extracts the normal-ordered molecular
        Hamiltonian in the configured active space, and assembles the real-valued subspace matrix.
        The scalar constant energy offset (nuclear repulsion plus frozen-core energy) is stored
        on ``self.constant`` and is **not** added to the diagonal of the returned matrix. When
        ``active_indices`` was omitted (``None``), ``self.active_indices`` and ``self.m`` are
        populated on the instance while ``self.config`` remains immutable.

        Args:
            atol: Magnitude threshold below which extracted one- and two-body integrals are
                skipped when building the matrix. Default: ``1e-8``

        Returns:
            Real symmetric NumPy array of shape ``(C(m, n), C(m, n))`` representing the active-space
            fermionic Hamiltonian without the constant offset.
        """
        atol = _validate_non_negative_tol(atol, 'atol')

        try:
            from openfermion import get_fermion_operator
            from openfermion.chem import MolecularData
            from openfermionpyscf import run_pyscf
        except ImportError as exc:
            raise ImportError(
                'FermionToBosonMapper.construct_h_fermion requires optional quantum chemistry dependencies. '
                "Install them with `pip install 'deepquantum[qchem]'`."
            ) from exc

        with tempfile.TemporaryDirectory() as tmpdir:
            molecule = MolecularData(
                list(self.geometry),
                self.basis,
                self.multiplicity,
                self.charge,
                filename=os.path.join(tmpdir, 'molecule'),
            )
            if molecule.n_electrons != self.n_electrons:
                raise ValueError(
                    f'Configured n_electrons={self.n_electrons} does not match the molecule electron count '
                    f'({molecule.n_electrons}) implied by geometry and charge={self.charge}.'
                )
            molecule = run_pyscf(molecule, run_scf=True, run_fci=True)

        n_orbitals = int(molecule.n_orbitals)
        for idx in self.occupied_indices:
            if idx >= n_orbitals:
                raise ValueError(f'occupied_indices entry {idx} is out of range for {n_orbitals} spatial orbitals.')

        if self.active_indices is None:
            occupied_set = set(self.occupied_indices)
            active_indices = tuple(i for i in range(n_orbitals) if i not in occupied_set)
        else:
            for idx in self.active_indices:
                if idx >= n_orbitals:
                    raise ValueError(f'active_indices entry {idx} is out of range for {n_orbitals} spatial orbitals.')
            active_indices = self.active_indices

        m = 2 * len(active_indices)
        if m < self.n:
            raise ValueError('The number of active spin orbitals must be at least the number of active electrons.')
        n_alpha = (self.n + self.multiplicity - 1) // 2
        if len(active_indices) < n_alpha:
            raise ValueError(
                f'Active space has {len(active_indices)} spatial orbital(s), which cannot hold {n_alpha} '
                f'majority-spin electron(s) for n_active={self.n} and multiplicity={self.multiplicity}.'
            )

        hamiltonian = molecule.get_molecular_hamiltonian(
            occupied_indices=list(self.occupied_indices) if self.occupied_indices else None,
            active_indices=list(active_indices),
        )
        fermion_op = get_fermion_operator(hamiltonian)
        h_matrix, basis_f = _compute_hamiltonian_matrix(fermion_op, self.n, m, atol=atol)

        self.active_indices = active_indices
        self.m = m
        self.molecule = molecule
        self.hamiltonian = hamiltonian
        self.constant = float(np.real(hamiltonian.constant))
        self.fermion_op = fermion_op
        self.basis_f = basis_f
        self.h_matrix = h_matrix
        self.h_fock = None
        self.map_dic = None
        return h_matrix

    def mapping(self, atol: float = 0.0) -> list[tuple[float, tuple[int, ...], tuple[int, ...]]]:
        """Map the fermionic subspace Hamiltonian to sparse DMS bosonic Fock-space terms.

        Requires :meth:`construct_h_fermion` to have been called first. The returned entries
        exclude the constant offset ``self.constant``.

        Args:
            atol: Magnitude threshold above which matrix elements of ``self.h_matrix`` are
                included in the sparse bosonic list. Default: ``0.0`` (all nonzero entries)

        Returns:
            List of ``(coeff, bra_fock, ket_fock)`` tuples where ``bra_fock`` and ``ket_fock``
            are ``self.n``-mode bosonic Fock occupation tuples.
        """
        if self.h_matrix is None or self.m is None:
            raise RuntimeError('Call construct_h_fermion() before mapping().')
        self.h_fock, self.map_dic = _get_dms_mapping(self.h_matrix, self.n, self.m, atol=atol)
        return self.h_fock

    def fci_energy(self) -> float:
        """Return the full-system FCI ground-state energy computed by PySCF.

        Requires :meth:`construct_h_fermion` to have been called first.
        """
        if self.molecule is None:
            raise RuntimeError('Call construct_h_fermion() before fci_energy().')
        return float(self.molecule.fci_energy)
