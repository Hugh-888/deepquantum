import builtins
import math
from itertools import combinations

import numpy as np
import pytest

import deepquantum as dq
from deepquantum.qchem import FermionToBosonConfig, FermionToBosonMapper
from deepquantum.qchem.mapper import (
    _apply_annihilation,
    _apply_creation,
    _apply_one_body,
    _apply_two_body,
    _compute_hamiltonian_matrix,
    _dms_bosonic_state,
    _extract_integrals,
    _get_dms_mapping,
)

H2_GEOM = [('H', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 0.74))]


def test_exports_and_public_api_surface():
    assert dq.FermionToBosonMapper is FermionToBosonMapper
    assert dq.FermionToBosonConfig is FermionToBosonConfig
    assert dq.qchem.FermionToBosonMapper is FermionToBosonMapper
    assert dq.qchem.FermionToBosonConfig is FermionToBosonConfig

    # Stateless helpers must stay outside the public class API.
    for helper_name in (
        '_apply_annihilation',
        '_apply_creation',
        'matrix_element_one_body',
        'matrix_element_two_body',
        '_extract_integrals',
        'compute_hamiltonian_matrix',
        '_get_dms_mapping',
    ):
        assert not hasattr(FermionToBosonMapper, helper_name)


def test_config_and_mapper_initialization_validation():
    mapper = FermionToBosonMapper(
        geometry=H2_GEOM,
        basis='sto-3g',
        multiplicity=1,
        charge=0,
        n_electrons=2,
        occupied_indices=[],
        active_indices=[0, 1],
    )
    assert mapper.n == 2
    assert mapper.m == 4
    assert mapper.occupied_indices == ()
    assert mapper.active_indices == (0, 1)
    assert mapper.config == FermionToBosonConfig(
        geometry=(('H', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 0.74))),
        basis='sto-3g',
        multiplicity=1,
        charge=0,
        n_electrons=2,
        occupied_indices=(),
        active_indices=(0, 1),
    )

    # Config-based initialization matches keyword initialization.
    mapper_from_cfg = FermionToBosonMapper(config=mapper.config)
    assert mapper_from_cfg.config == mapper.config
    assert mapper_from_cfg.n == 2
    assert mapper_from_cfg.m == 4

    # 1D NumPy arrays are accepted for coordinates and orbital indices.
    mapper_np = FermionToBosonMapper(
        geometry=[('H', np.array([0.0, 0.0, 0.0])), ('H', np.array([0.0, 0.0, 0.74]))],
        basis='sto-3g',
        multiplicity=1,
        charge=0,
        n_electrons=2,
        occupied_indices=np.array([], dtype=int),
        active_indices=np.array([0, 1]),
    )
    assert mapper_np.config == mapper.config

    # Omitting active_indices defers active-space size until construct_h_fermion().
    mapper_full = FermionToBosonMapper(H2_GEOM, 'sto-3g', 1, 0, 2)
    assert mapper_full.occupied_indices == ()
    assert mapper_full.active_indices is None
    assert mapper_full.m is None

    # Calling mapping() or fci_energy() before construct_h_fermion() raises RuntimeError.
    with pytest.raises(RuntimeError, match='construct_h_fermion'):
        mapper.mapping()
    with pytest.raises(RuntimeError, match='construct_h_fermion'):
        mapper.fci_energy()

    # Missing required fields or mixing config with raw arguments.
    with pytest.raises(ValueError, match='Missing required molecular argument'):
        FermionToBosonMapper()
    with pytest.raises(ValueError, match='either config or individual'):
        FermionToBosonMapper(geometry=H2_GEOM, config=mapper.config)
    with pytest.raises(TypeError, match='FermionToBosonConfig'):
        FermionToBosonMapper(config='invalid')  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ('kwargs', 'match'),
    [
        ({'geometry': []}, 'non-empty sequence'),
        ({'geometry': [('H', (0.0, 0.0))]}, '3-element sequence'),
        ({'geometry': [('', (0.0, 0.0, 0.0))]}, 'atom symbol'),
        ({'geometry': [('H', (0.0, math.nan, 0.0))]}, 'finite real numbers'),
        ({'basis': '  '}, 'basis must be a non-empty string'),
        ({'multiplicity': 0}, 'multiplicity must be an integer >= 1'),
        ({'multiplicity': True}, 'multiplicity must be an integer >= 1'),
        ({'multiplicity': 2}, 'incompatible with n_electrons'),
        ({'charge': 0.5}, 'charge must be an integer'),
        ({'n_electrons': -1}, 'n_electrons must be a non-negative integer'),
        ({'occupied_indices': [-1]}, 'non-negative integers'),
        ({'occupied_indices': [0, 0]}, 'duplicate orbital indices'),
        ({'active_indices': [0, 0]}, 'duplicate orbital indices'),
        ({'occupied_indices': [0], 'active_indices': [0, 1]}, 'disjoint'),
        ({'occupied_indices': [0, 1], 'active_indices': [2, 3]}, 'active electrons must be non-negative'),
        ({'occupied_indices': [], 'active_indices': []}, 'at least the number of active electrons'),
        ({'occupied_indices': 123}, 'sequence of non-negative integers'),
        ({'occupied_indices': np.zeros((1, 1), dtype=int)}, 'sequence of non-negative integers'),
        (
            {'n_electrons': 4, 'multiplicity': 3, 'occupied_indices': [0, 1], 'active_indices': [2, 3]},
            'unpaired electron',
        ),
        (
            {'n_electrons': 2, 'multiplicity': 3, 'occupied_indices': [], 'active_indices': [0]},
            'majority-spin electron',
        ),
    ],
)
def test_config_rejects_invalid_inputs(kwargs, match):
    params = {
        'geometry': H2_GEOM,
        'basis': 'sto-3g',
        'multiplicity': 1,
        'charge': 0,
        'n_electrons': 2,
        'occupied_indices': [],
        'active_indices': [0, 1],
    }
    params.update(kwargs)
    with pytest.raises(ValueError, match=match):
        FermionToBosonMapper(**params)


def test_fermion_ladder_helpers_and_dms_bijection():
    assert _apply_annihilation((0, 2, 3), 2) == ((0, 3), -1)
    assert _apply_annihilation((0, 2, 3), 1) is None
    assert _apply_creation((0, 3), 2) == ((0, 2, 3), -1)
    assert _apply_creation((0, 3), 0) is None
    assert _apply_one_body((0, 2), 1, 2) == ((0, 1), 1.0)
    assert _apply_one_body((0, 2), 3, 0) == ((2, 3), -1.0)
    assert _apply_two_body((0, 1), 2, 3, 1, 0) == ((2, 3), 1.0)
    assert _apply_two_body((0, 1), 2, 3, 0, 1) == ((2, 3), -1.0)

    # Verify DMS mapping is a bijection onto n-mode Fock states with sum(q) <= m - n.
    for n, m in [(0, 4), (1, 4), (2, 4), (3, 6)]:
        f_basis = list(combinations(range(m), n))
        b_states = [_dms_bosonic_state(p) for p in f_basis]
        assert len(set(b_states)) == len(f_basis)
        for q in b_states:
            assert len(q) == n
            assert all(x >= 0 for x in q)
            assert sum(q) <= m - n

    # Zero-electron subspace (n=0) maps cleanly without IndexError.
    h0 = np.array([[2.5]], dtype=np.float64)
    fock_terms, map_dic = _get_dms_mapping(h0, n=0, m=4)
    assert fock_terms == [(2.5, (), ())]
    assert map_dic == {0: ['F:', (), 'B:', ()]}

    # Mapping atol filters small entries and rejects mismatched shapes.
    h2 = np.array([[1.0, 1e-10], [1e-10, -2.0]], dtype=np.float64)
    fock_filtered, _ = _get_dms_mapping(h2, n=1, m=2, atol=1e-9)
    assert len(fock_filtered) == 2
    with pytest.raises(ValueError, match='Expected h_f with shape'):
        _get_dms_mapping(h2, n=2, m=4)
    with pytest.raises(ValueError, match='atol must be a finite non-negative number'):
        _get_dms_mapping(h2, n=1, m=2, atol=True)  # type: ignore[arg-type]


def test_extract_integrals_and_matrix_boundaries_with_openfermion():
    of = pytest.importorskip('openfermion')
    fermion_op = of.FermionOperator

    # Valid normal-ordered real Hamiltonian (with tiny imaginary noise and constant).
    op = (
        fermion_op((), 1.25 + 1e-15j)
        + fermion_op(((0, 1), (0, 0)), -0.5)
        + fermion_op(((1, 1), (1, 0)), -0.3)
        + fermion_op(((0, 1), (2, 0)), 0.2)
        + fermion_op(((2, 1), (0, 0)), 0.2)
        + fermion_op(((0, 1), (1, 1), (2, 0), (3, 0)), 0.15)
        + fermion_op(((3, 1), (2, 1), (1, 0), (0, 0)), 0.15)
    )
    one_body, two_body, constant = _extract_integrals(op)
    assert constant == pytest.approx(1.25)
    assert one_body[(0, 2)] == pytest.approx(0.2)
    assert two_body[(0, 1, 2, 3)] == pytest.approx(0.15)

    # Spectrum of h_matrix + constant matches OpenFermion's exact particle-conserving operator.
    h_mat, basis = _compute_hamiltonian_matrix(op, n=2, m=4, atol=0.0)
    assert h_mat.dtype == np.float64
    assert len(basis) == 6
    np.testing.assert_allclose(h_mat, h_mat.T, atol=1e-15)
    eigs_ours = np.linalg.eigvalsh(h_mat) + constant
    h_sparse = of.get_number_preserving_sparse_operator(op, num_qubits=4, num_electrons=2).toarray()
    eigs_ref = np.linalg.eigvalsh(h_sparse)
    np.testing.assert_allclose(eigs_ours, eigs_ref, atol=1e-12)

    # Complex coefficients raise ValueError instead of being silently discarded.
    with pytest.raises(ValueError, match='Complex Hamiltonian coefficients'):
        _extract_integrals(fermion_op(((0, 1), (1, 0)), 0.5j))

    # Non-normal-ordered terms raise ValueError instead of miscomputing signs.
    with pytest.raises(ValueError, match='normal-ordered'):
        _extract_integrals(fermion_op(((0, 0), (1, 1)), 0.5))

    # Non-number-conserving and 3-body terms raise ValueError.
    with pytest.raises(ValueError, match='normal-ordered'):
        _extract_integrals(fermion_op(((0, 1),), 0.5))
    with pytest.raises(ValueError, match='normal-ordered'):
        _extract_integrals(fermion_op(((0, 1), (1, 1), (2, 1), (0, 0), (1, 0), (2, 0)), 0.5))

    # Out-of-range orbital indices raise ValueError.
    with pytest.raises(ValueError, match='out of range'):
        _compute_hamiltonian_matrix(fermion_op(((4, 1), (0, 0)), 0.5), n=2, m=4)


def test_h2_end_to_end_matches_fci_and_dms_reconstruction():
    of = pytest.importorskip('openfermion')
    pytest.importorskip('openfermionpyscf')

    mapper = FermionToBosonMapper(
        geometry=[('H', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 3.0))],
        basis='sto-3g',
        multiplicity=1,
        charge=0,
        n_electrons=2,
        occupied_indices=[],
        active_indices=[0, 1],
    )
    h_f = mapper.construct_h_fermion()
    assert h_f.shape == (6, 6)
    assert h_f.dtype == np.float64
    np.testing.assert_allclose(h_f, h_f.T, atol=1e-12)
    assert mapper.constant is not None

    eigs = np.linalg.eigvalsh(h_f) + mapper.constant
    assert eigs[0] == pytest.approx(mapper.fci_energy(), abs=1e-10)

    h_ref = of.get_number_preserving_sparse_operator(mapper.fermion_op, num_qubits=4, num_electrons=2).toarray()
    np.testing.assert_allclose(eigs, np.linalg.eigvalsh(h_ref), atol=1e-10)

    # Reconstruct dense bosonic matrix from sparse DMS mapping and check exact identity with h_f.
    h_fock = mapper.mapping()
    assert mapper.map_dic is not None
    boson_to_idx = {entry[-1]: idx for idx, entry in mapper.map_dic.items()}
    reconstructed = np.zeros_like(h_f)
    for coeff, bra_b, ket_b in h_fock:
        reconstructed[boson_to_idx[bra_b], boson_to_idx[ket_b]] += coeff
    np.testing.assert_allclose(reconstructed, h_f, atol=1e-15)

    # Omitting active_indices uses the full orbital space and gives identical results.
    mapper_auto = FermionToBosonMapper(
        geometry=[('H', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 3.0))],
        basis='sto-3g',
        multiplicity=1,
        charge=0,
        n_electrons=2,
    )
    h_auto = mapper_auto.construct_h_fermion()
    assert mapper_auto.active_indices == (0, 1)
    assert mapper_auto.m == 4
    np.testing.assert_allclose(h_auto, h_f, atol=1e-15)


def test_lih_active_space_and_open_shell_h2_plus():
    of = pytest.importorskip('openfermion')
    pytest.importorskip('openfermionpyscf')

    lih_cfg = FermionToBosonConfig(
        geometry=(('Li', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 1.5))),
        basis='sto-3g',
        multiplicity=1,
        charge=0,
        n_electrons=4,
        occupied_indices=(0,),
        active_indices=(1, 2),
    )
    lih = FermionToBosonMapper(config=lih_cfg)
    h_lih = lih.construct_h_fermion()
    assert h_lih.shape == (6, 6)
    assert lih.constant is not None
    eigs_lih = np.linalg.eigvalsh(h_lih) + lih.constant
    h_lih_ref = of.get_number_preserving_sparse_operator(lih.fermion_op, num_qubits=4, num_electrons=2).toarray()
    np.testing.assert_allclose(eigs_lih, np.linalg.eigvalsh(h_lih_ref), atol=1e-10)
    assert len(lih.mapping()) > 0

    # Open-shell H2+ (1 electron, doublet).
    h2p = FermionToBosonMapper(
        geometry=[('H', (0.0, 0.0, 0.0)), ('H', (0.0, 0.0, 1.0))],
        basis='sto-3g',
        multiplicity=2,
        charge=1,
        n_electrons=1,
        occupied_indices=[],
        active_indices=[0, 1],
    )
    h_h2p = h2p.construct_h_fermion()
    assert h_h2p.shape == (4, 4)
    assert h2p.constant is not None
    assert np.linalg.eigvalsh(h_h2p)[0] + h2p.constant == pytest.approx(h2p.fci_energy(), abs=1e-10)


def test_construct_h_fermion_runtime_validation():
    pytest.importorskip('openfermion')
    pytest.importorskip('openfermionpyscf')

    # Mismatched n_electrons vs geometry + charge.
    bad_electrons = FermionToBosonMapper(
        geometry=H2_GEOM,
        basis='sto-3g',
        multiplicity=1,
        charge=0,
        n_electrons=4,
        occupied_indices=[],
        active_indices=[0, 1],
    )
    with pytest.raises(ValueError, match='does not match the molecule electron count'):
        bad_electrons.construct_h_fermion()

    # Out-of-range active_indices for H2/sto-3g (only 2 spatial orbitals: 0, 1).
    bad_orbitals = FermionToBosonMapper(
        geometry=H2_GEOM,
        basis='sto-3g',
        multiplicity=1,
        charge=0,
        n_electrons=2,
        occupied_indices=[],
        active_indices=[0, 2],
    )
    with pytest.raises(ValueError, match='out of range'):
        bad_orbitals.construct_h_fermion()


def test_missing_qchem_optional_dependencies_error(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith('openfermion'):
            raise ImportError(f"No module named '{name}'")
        return real_import(name, *args, **kwargs)

    mapper = FermionToBosonMapper(H2_GEOM, 'sto-3g', 1, 0, 2, [], [0, 1])
    monkeypatch.setattr(builtins, '__import__', fake_import)
    with pytest.raises(ImportError, match=r'deepquantum\[qchem\]'):
        mapper.construct_h_fermion()
