"""Decompose the unitary matrix"""

import warnings
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

_VALID_METHODS = (
    'rssr',
    'rsdr',
    'rdsr',
    'rddr',
    'rssl',
    'rsdl',
    'rdsl',
    'rddl',
    'cssr',
    'csdr',
    'cdsr',
    'cddr',
    'cssl',
    'csdl',
    'cdsl',
    'cddl',
)


def _get_periods(method: str) -> tuple[float, float]:
    """Return ``(period_theta, period_phi)`` for a decomposition method."""
    if 'dd' in method:
        return 2 * np.pi, 4 * np.pi
    if 'ds' in method:
        return 4 * np.pi, 4 * np.pi
    return 2 * np.pi, 2 * np.pi


def _period_cut(input_angle: Any, period: float = 2 * np.pi) -> Any:
    """Wrap an angle (scalar, NumPy array, or PyTorch tensor) into ``[0, period)``."""
    if isinstance(input_angle, torch.Tensor):
        return torch.remainder(input_angle, period)
    return input_angle - np.floor(input_angle / period) * period


def _calc_factor_inverse_np(method: str, phi: float, theta: float) -> complex:
    """Compute the global phase prefactor of ``T^{-1}`` for NumPy inputs."""
    if 'sd' in method:
        return -1j
    if 'ss' in method:
        return -1j * np.exp(-0.5j * theta)
    if 'dd' in method:
        return -1j * np.exp(-0.5j * (theta - phi))
    if 'ds' in method:
        return -1j * np.exp(0.5j * phi)
    raise ValueError(f'Unsupported decomposition method {method!r}.')


def _calc_factor_inverse_torch(method: str, phi: torch.Tensor, theta: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Compute the global phase prefactor of ``T^{-1}`` for PyTorch inputs."""
    if 'sd' in method:
        return torch.full_like(theta, -1j, dtype=dtype)
    if 'ss' in method:
        return (-1j * torch.exp(-0.5j * theta)).to(dtype)
    if 'dd' in method:
        return (-1j * torch.exp(-0.5j * (theta - phi))).to(dtype)
    if 'ds' in method:
        return (-1j * torch.exp(0.5j * phi)).to(dtype)
    raise ValueError(f'Unsupported decomposition method {method!r}.')


def _apply_left_r_np(
    unitary: np.ndarray,
    r0: int,
    r1: int,
    phi: float,
    theta: float,
    method: str,
    *,
    inverse: bool = False,
    transpose: bool = False,
) -> None:
    """In-place left multiplication ``unitary <- T @ unitary`` on rows ``(r0, r1)``, ``T = T_r^{(-1)}[^T]``."""
    factor = _calc_factor_inverse_np(method, phi, theta)
    if not inverse:
        factor = factor.conjugate()
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    if inverse:
        ep = np.exp(-1j * phi)
        m00, m01 = factor * ep * s, factor * ep * c
        m10, m11 = factor * c, -factor * s
    else:
        ep = np.exp(1j * phi)
        m00, m01 = factor * ep * s, factor * c
        m10, m11 = factor * ep * c, -factor * s
    if transpose:  # T_l = T_r^T
        m01, m10 = m10, m01
    row0 = unitary[r0].copy()
    row1 = unitary[r1].copy()
    unitary[r0] = m00 * row0 + m01 * row1
    unitary[r1] = m10 * row0 + m11 * row1


def _apply_right_r_np(
    unitary: np.ndarray,
    c0: int,
    c1: int,
    phi: float,
    theta: float,
    method: str,
    *,
    inverse: bool = False,
    transpose: bool = False,
) -> None:
    """In-place right multiplication ``unitary <- unitary @ T`` on columns ``(c0, c1)``, ``T = T_r^{(-1)}[^T]``."""
    factor = _calc_factor_inverse_np(method, phi, theta)
    if not inverse:
        factor = factor.conjugate()
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    if inverse:
        ep = np.exp(-1j * phi)
        m00, m01 = factor * ep * s, factor * ep * c
        m10, m11 = factor * c, -factor * s
    else:
        ep = np.exp(1j * phi)
        m00, m01 = factor * ep * s, factor * c
        m10, m11 = factor * ep * c, -factor * s
    if transpose:  # T_l = T_r^T
        m01, m10 = m10, m01
    col0 = unitary[:, c0].copy()
    col1 = unitary[:, c1].copy()
    unitary[:, c0] = col0 * m00 + col1 * m10
    unitary[:, c1] = col0 * m01 + col1 * m11


def _mzi_block_torch(
    phi: torch.Tensor, theta: torch.Tensor, method: str, dtype: torch.dtype, *, inverse: bool, transpose: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the 2x2 block ``(m00, m01, m10, m11)`` of ``T = T_r^{(-1)}[^T]`` on its mode pair."""
    factor = _calc_factor_inverse_torch(method, phi, theta, dtype)
    if not inverse:
        factor = factor.conj()
    c = torch.cos(theta / 2)
    s = torch.sin(theta / 2)
    if inverse:
        ep = torch.exp(-1j * phi)
        m00, m01 = factor * ep * s, factor * ep * c
        m10, m11 = factor * c, -factor * s
    else:
        ep = torch.exp(1j * phi)
        m00, m01 = factor * ep * s, factor * c
        m10, m11 = factor * ep * c, -factor * s
    if transpose:  # T_l = T_r^T
        m01, m10 = m10, m01
    return m00, m01, m10, m11


def _rotate_rows_torch(
    row0: torch.Tensor, row1: torch.Tensor, block: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return rows ``(r0, r1)`` of ``T @ unitary`` from rows ``(r0, r1)`` of ``unitary``, each of shape (batch, N)."""
    m00, m01, m10, m11 = block
    return (
        m00.unsqueeze(-1) * row0 + m01.unsqueeze(-1) * row1,
        m10.unsqueeze(-1) * row0 + m11.unsqueeze(-1) * row1,
    )


def _rotate_cols_torch(
    col0: torch.Tensor, col1: torch.Tensor, block: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return columns ``(c0, c1)`` of ``unitary @ T`` from columns ``(c0, c1)`` of ``unitary``, each (batch, N)."""
    m00, m01, m10, m11 = block
    return (
        col0 * m00.unsqueeze(-1) + col1 * m10.unsqueeze(-1),
        col0 * m01.unsqueeze(-1) + col1 * m11.unsqueeze(-1),
    )


def _ratio_phase(a: Any, b: Any) -> Any:
    """Return a complex number with the phase of ``a / b`` (or of ``a`` when ``b == 0``), without dividing.

    MZI phases are principal values of ``angle(+-ratio)`` with ``ratio = a / b``. Keeping that branch matters
    for methods whose phase period is ``4 * pi``, where ``phi`` and ``phi + 2 * pi`` are different settings.
    """
    if isinstance(a, torch.Tensor):
        return torch.where(b == 0, a, a * b.conj())
    return a if b == 0 else a * np.conj(b)


def _track_singular_pair(singular: torch.Tensor | None, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor | None:
    """Accumulate which batch entries eliminate a pair ``(a, b)`` with a (near-)zero entry.

    The MZI angles of such a pair sit at the origin of polar coordinates: the forward values are valid,
    but the angles only have direction-dependent derivatives, so reverse-mode gradients are not defined.
    """
    with torch.no_grad():
        tol = 100 * torch.finfo(a.real.dtype).eps
        hit = torch.minimum(a.abs(), b.abs()) <= tol
    return hit if singular is None else singular | hit


def _warn_singular_gradient(singular: torch.Tensor | None) -> None:
    """Warn once per decomposition if a differentiable input hit a singular elimination pair."""
    if singular is not None and bool(singular.any()):
        warnings.warn(
            'The unitary has a zero entry during the decomposition (e.g. identity, permutation or block-diagonal '
            'blocks). The decomposed angles have no gradient there, so gradients through the decomposition may '
            'be wrong.',
            UserWarning,
            stacklevel=4,
        )


def _clements_diagonal_transform(phi: Any, theta: Any, a1: Any, a2: Any, method: str) -> tuple[Any, Any, Any, Any]:
    """Commute a left MZI past the diagonal phase layer: ``T^{-1} D = D' T'``."""
    theta_ = theta
    phi_ = a1 - a2
    if 'sd' in method:
        b1 = a2 - phi + np.pi
        b2 = a2 + np.pi
    elif 'ss' in method:
        b1 = a2 - phi + np.pi - theta
        b2 = a2 + np.pi - theta
    elif 'dd' in method:
        b1 = a2 - phi + np.pi - theta + (phi + phi_) / 2
        b2 = a2 + np.pi - theta + (phi + phi_) / 2
    elif 'ds' in method:
        b1 = a2 - phi + np.pi + (phi + phi_) / 2
        b2 = a2 + np.pi + (phi + phi_) / 2
    else:
        raise ValueError(f'Unsupported decomposition method {method!r}.')
    return phi_, theta_, b1, b2


class UnitaryDecomposer:
    """Decompose a unitary matrix (or batch of unitary matrices) into the Clements or Reck architecture.

    Supports both NumPy arrays of shape ``(N, N)`` and PyTorch tensors of shape ``(N, N)`` or
    ``(batch, N, N)`` across CPU, CUDA, and MPS devices.

    For right-ordered methods (ending in ``'r'``), the decomposed parameters satisfy
    ``U = D @ T_r(M_K) @ ... @ T_r(M_1)``. For left-ordered methods (ending in ``'l'``), they
    satisfy ``U = T_l(M_1) @ ... @ T_l(M_K) @ D`` with ``T_l = T_r^T``. For ``'cssr'`` and ``'cssl'``, the MZIs
    follow the layers of :class:`~deepquantum.photonic.ansatz.Clements` with ``phi_first=True`` and
    ``phi_first=False``, respectively.

    PyTorch inputs are differentiable where every eliminated pair of entries ``(a, b)`` is nonzero. Each
    MZI takes ``theta = 2 * atan2(|a|, |b|)`` and a phase from ``angle(a)`` and ``angle(b)``, i.e. polar
    coordinates of ``a / b``. When ``a`` or ``b`` vanishes, as for identity, permutation or block-diagonal
    unitaries, the angles are still valid but only have direction-dependent derivatives, so reverse-mode
    gradients there are not defined and can be wrong. A ``UserWarning`` is emitted when an input that
    requires gradients hits such a pair.

    Args:
        unitary: The unitary matrix (``(N, N)``) or batch of unitary matrices (``(batch, N, N)``
            for ``torch.Tensor``) to be decomposed.
        method: The decomposition method, one of 16 values: ``'rssr'``, ``'rsdr'``, ``'rdsr'``,
            ``'rddr'``, ``'rssl'``, ``'rsdl'``, ``'rdsl'``, ``'rddl'``, ``'cssr'``, ``'csdr'``,
            ``'cdsr'``, ``'cddr'``, ``'cssl'``, ``'csdl'``, ``'cdsl'``, ``'cddl'``.
            The first char denotes the Clements (``'c'``) or Reck (``'r'``) architecture.
            The second char denotes single (``'s'``) or double (``'d'``) arms of outer phase shifters.
            The third char denotes single (``'s'``) or double (``'d'``) arms of inner phase shifters.
            The fourth char denotes the right (``'r'``) or left (``'l'``) side of the diagonal
            phase-shifter layer. Default: ``'cssr'``
    """

    def __init__(self, unitary: np.ndarray | torch.Tensor, method: str = 'cssr') -> None:
        self._is_torch = isinstance(unitary, torch.Tensor)
        self._batched = False
        if isinstance(unitary, np.ndarray):
            if unitary.ndim != 2 or unitary.shape[0] != unitary.shape[1]:
                raise TypeError('The matrix to be decomposed must be a 2D square matrix.')
            self.unitary: np.ndarray | torch.Tensor = np.array(unitary, dtype=np.complex128, copy=True)
            n_dim = self.unitary.shape[0]
            if n_dim > 0 and np.abs(self.unitary @ self.unitary.conj().T - np.eye(n_dim)).mean() > 1e-6:
                warnings.warn(
                    'Make sure the input matrix is unitary, in case of an abnormal computation result.',
                    UserWarning,
                    stacklevel=2,
                )
        elif isinstance(unitary, torch.Tensor):
            if unitary.ndim not in (2, 3) or unitary.shape[-1] != unitary.shape[-2]:
                raise TypeError('The tensor to be decomposed must have shape (N, N) or (batch, N, N).')
            self._batched = unitary.ndim == 3
            complex_dtype = torch.complex128 if unitary.dtype in (torch.float64, torch.complex128) else torch.complex64
            u_tensor = unitary.to(dtype=complex_dtype)
            if not self._batched:
                u_tensor = u_tensor.unsqueeze(0)
            self.unitary = u_tensor
            n_dim = u_tensor.shape[-1]
            if n_dim > 0:
                with torch.no_grad():
                    eye = torch.eye(n_dim, dtype=u_tensor.real.dtype, device=u_tensor.device)
                    # Explicit real/imag Gram product avoids PyTorch MPS complex .mH matmul bugs.
                    gram_re = u_tensor.real @ u_tensor.real.mT + u_tensor.imag @ u_tensor.imag.mT
                    gram_im = u_tensor.imag @ u_tensor.real.mT - u_tensor.real @ u_tensor.imag.mT
                    # Average within each matrix only, so unitary entries cannot dilute a non-unitary one.
                    unitary_err = torch.hypot(gram_re - eye, gram_im).mean(dim=(-2, -1))
                    tol = 1e-5 if complex_dtype == torch.complex64 else 1e-6
                    bad = (unitary_err > tol).nonzero().flatten().tolist()
                if bad:
                    where = ''
                    if self._batched:
                        shown = ', '.join(str(i) for i in bad[:5]) + (', ...' if len(bad) > 5 else '')
                        where = f' (batch indices {shown})'
                    warnings.warn(
                        f'Make sure the input matrix is unitary{where}, in case of an abnormal computation result.',
                        UserWarning,
                        stacklevel=2,
                    )
        else:
            raise TypeError('The matrix to be decomposed must be in the type of numpy array or torch tensor.')
        self.method = method

    def decomp(
        self,
    ) -> tuple[dict[str, Any], dict[tuple[int, int], list[Any]], dict[tuple[int, int], Any] | None]:
        """Decompose the unitary matrix.

        Returns:
            ``(info, dic_mzi, dic_pos)`` where:
            - ``info`` contains ``'N'``, ``'method'``, ``'MZI_list'``, and ``'phase_angle'``
              (plus ``'left'``, ``'right'``, and ``'phase_angle_ori'`` for Clements).
            - ``dic_mzi`` groups MZI angles by waveguide pair ``(mode_i, mode_j)``.
            - ``dic_pos`` maps ``(mode, column)`` to phase-shifter angles for ``'cssr'`` and
              ``'cssl'`` (or ``None`` for other methods).
        """
        method = self.method
        if method not in _VALID_METHODS:
            raise LookupError(f'Unsupported decomposition method {method!r}; expected one of {_VALID_METHODS}.')

        if self._is_torch:
            assert isinstance(self.unitary, torch.Tensor)
            if method[0] == 'c':
                temp_0, _ = self._decomp_c_torch(self.unitary, method, method[-1])
            else:
                temp_0, _ = self._decomp_r_torch(self.unitary, method, method[-1])
            temp_1 = self._sort_mzi_torch(temp_0)
            temp_2 = self._ps_pos_torch(temp_1, temp_0['phase_angle'])
            if not self._batched:
                temp_0 = self._squeeze_info_torch(temp_0)
                temp_1 = self._squeeze_dic_mzi_torch(temp_1)
                if temp_2 is not None:
                    temp_2 = {k: v.squeeze(0) for k, v in temp_2.items()}
            return temp_0, temp_1, temp_2

        assert isinstance(self.unitary, np.ndarray)
        if method[0] == 'c':
            temp_0, _ = self._decomp_c_np(self.unitary, method, method[-1])
        else:
            temp_0, _ = self._decomp_r_np(self.unitary, method, method[-1])
        temp_1 = self.sort_mzi(temp_0)
        temp_2 = self.ps_pos(temp_1, temp_0['phase_angle'])
        return temp_0, temp_1, temp_2

    def _decomp_r_np(self, unitary: np.ndarray, method: str, mode: str) -> tuple[dict[str, Any], np.ndarray]:
        """Decompose a NumPy unitary using the Reck structure (``mode='r'`` or ``'l'``)."""
        work = unitary.T.copy() if mode == 'l' else unitary.copy()
        n_dim = work.shape[0]
        info: dict[str, Any] = {'N': n_dim, 'method': method, 'MZI_list': []}
        period_theta, period_phi = _get_periods(method)
        for i in range(n_dim):
            ii = n_dim - 1 - i
            for jj in range(ii)[::-1]:
                a = work[ii, ii]
                b = work[ii, jj]
                theta = float(2 * np.arctan2(np.abs(a), np.abs(b)))
                phi = float(-np.angle(-_ratio_phase(a, b)))
                _apply_right_r_np(work, jj, ii, phi, theta, method, inverse=True)
                info['MZI_list'].append(
                    [jj, ii, float(_period_cut(phi, period_phi)), float(_period_cut(theta, period_theta))]
                )
        info['phase_angle'] = _period_cut(np.angle(np.diag(work)), 2 * np.pi)
        return info, work

    def _decomp_c_np(self, unitary: np.ndarray, method: str, mode: str) -> tuple[dict[str, Any], np.ndarray]:
        """Decompose a NumPy unitary using the Clements structure (``mode='r'`` or ``'l'``).

        Odd anti-diagonals are eliminated from the left (rows) and even ones from the right (columns), with
        ``T_r`` for ``mode='r'`` and ``T_l = T_r^T`` for ``mode='l'``. The MZIs on the far side of the phase
        layer are then moved through it, which gives the same mesh as the ``Clements`` circuit for either mode.
        """
        left_mode = mode == 'l'
        work = unitary.copy()
        n_dim = work.shape[0]
        info: dict[str, Any] = {'N': n_dim, 'method': method, 'MZI_list': [], 'right': [], 'left': []}
        period_theta, period_phi = _get_periods(method)
        for i in range(n_dim - 1):
            if i % 2:
                for j in range(i + 1):
                    jj = j
                    ii = n_dim - 1 - i + j
                    a = work[ii - 1, jj]
                    b = work[ii, jj]
                    theta = float(2 * np.arctan2(np.abs(a), np.abs(b)))
                    phase = np.angle(_ratio_phase(a, b))
                    phi = float(phase if left_mode else -phase)
                    # T_r @ U for mode 'r', T_l^{-1} @ U for mode 'l'
                    _apply_left_r_np(work, ii - 1, ii, phi, theta, method, inverse=left_mode, transpose=left_mode)
                    info['left'].append([ii - 1, ii, phi, theta])
            else:
                for j in range(i + 1)[::-1]:
                    jj = j
                    ii = n_dim - 1 - i + j
                    a = work[ii, jj + 1]
                    b = work[ii, jj]
                    theta = float(2 * np.arctan2(np.abs(a), np.abs(b)))
                    phase = np.angle(-_ratio_phase(a, b))
                    phi = float(phase if left_mode else -phase)
                    # U @ T_r^{-1} for mode 'r', U @ T_l for mode 'l'
                    _apply_right_r_np(work, jj, jj + 1, phi, theta, method, inverse=not left_mode, transpose=left_mode)
                    info['right'].append([jj, jj + 1, phi, theta])
        phase_angle = np.angle(np.diag(work))
        info['phase_angle_ori'] = phase_angle.copy()
        kept, moved = (info['left'], info['right']) if left_mode else (info['right'], info['left'])
        for entry in kept:
            entry[2] = float(_period_cut(entry[2], period_phi))
            entry[3] = float(_period_cut(entry[3], period_theta))
            info['MZI_list'].append(entry)
        for jj, ii, phi, theta in reversed(moved):
            phi_, theta_, phase_angle[jj], phase_angle[ii] = _clements_diagonal_transform(
                phi, theta, phase_angle[jj], phase_angle[ii], method
            )
            info['MZI_list'].append(
                [jj, ii, float(_period_cut(phi_, period_phi)), float(_period_cut(theta_, period_theta))]
            )
        info['phase_angle'] = _period_cut(phase_angle, 2 * np.pi)
        return info, work

    def _decomp_r_torch(self, unitary: torch.Tensor, method: str, mode: str) -> tuple[dict[str, Any], torch.Tensor]:
        """Decompose a batched PyTorch unitary using the Reck structure (``mode='r'`` or ``'l'``).

        Every step mixes two columns, so the columns are kept in a list and each step replaces two of them,
        which costs O(batch * N) instead of copying the whole matrix.
        """
        work = unitary.mT if mode == 'l' else unitary
        n_dim = work.shape[-1]
        info: dict[str, Any] = {'N': n_dim, 'method': method, 'MZI_list': []}
        period_theta, period_phi = _get_periods(method)
        track = unitary.requires_grad and torch.is_grad_enabled()
        singular = None
        cols = list(work.unbind(-1))
        for i in range(n_dim):
            ii = n_dim - 1 - i
            for jj in range(ii)[::-1]:
                a = cols[ii][:, ii]
                b = cols[jj][:, ii]
                if track:
                    singular = _track_singular_pair(singular, a, b)
                theta = 2 * torch.atan2(a.abs(), b.abs())
                phi = -torch.angle(-_ratio_phase(a, b))
                block = _mzi_block_torch(phi, theta, method, work.dtype, inverse=True, transpose=False)
                cols[jj], cols[ii] = _rotate_cols_torch(cols[jj], cols[ii], block)
                info['MZI_list'].append([jj, ii, _period_cut(phi, period_phi), _period_cut(theta, period_theta)])
        work = torch.stack(cols, dim=-1)
        info['phase_angle'] = _period_cut(torch.angle(torch.diagonal(work, dim1=-2, dim2=-1)), 2 * torch.pi)
        _warn_singular_gradient(singular)
        return info, work

    def _decomp_c_torch(self, unitary: torch.Tensor, method: str, mode: str) -> tuple[dict[str, Any], torch.Tensor]:
        """Decompose a batched PyTorch unitary using the Clements structure (``mode='r'`` or ``'l'``).

        Same elimination order as :meth:`_decomp_c_np`. Each anti-diagonal only mixes rows (odd) or only
        columns (even), so the matrix is split into rows or columns once per anti-diagonal and each step
        replaces two of them. A step costs O(batch * N) and autograd keeps one full matrix per anti-diagonal.
        """
        left_mode = mode == 'l'
        work = unitary
        n_dim = work.shape[-1]
        info: dict[str, Any] = {'N': n_dim, 'method': method, 'MZI_list': [], 'right': [], 'left': []}
        period_theta, period_phi = _get_periods(method)
        track = unitary.requires_grad and torch.is_grad_enabled()
        singular = None
        for i in range(n_dim - 1):
            if i % 2:
                rows = list(work.unbind(-2))
                for j in range(i + 1):
                    jj = j
                    ii = n_dim - 1 - i + j
                    a = rows[ii - 1][:, jj]
                    b = rows[ii][:, jj]
                    if track:
                        singular = _track_singular_pair(singular, a, b)
                    theta = 2 * torch.atan2(a.abs(), b.abs())
                    phase = torch.angle(_ratio_phase(a, b))
                    phi = phase if left_mode else -phase
                    # T_r @ U for mode 'r', T_l^{-1} @ U for mode 'l'
                    block = _mzi_block_torch(phi, theta, method, work.dtype, inverse=left_mode, transpose=left_mode)
                    rows[ii - 1], rows[ii] = _rotate_rows_torch(rows[ii - 1], rows[ii], block)
                    info['left'].append([ii - 1, ii, phi, theta])
                work = torch.stack(rows, dim=-2)
            else:
                cols = list(work.unbind(-1))
                for j in range(i + 1)[::-1]:
                    jj = j
                    ii = n_dim - 1 - i + j
                    a = cols[jj + 1][:, ii]
                    b = cols[jj][:, ii]
                    if track:
                        singular = _track_singular_pair(singular, a, b)
                    theta = 2 * torch.atan2(a.abs(), b.abs())
                    phase = torch.angle(-_ratio_phase(a, b))
                    phi = phase if left_mode else -phase
                    # U @ T_r^{-1} for mode 'r', U @ T_l for mode 'l'
                    block = _mzi_block_torch(phi, theta, method, work.dtype, inverse=not left_mode, transpose=left_mode)
                    cols[jj], cols[jj + 1] = _rotate_cols_torch(cols[jj], cols[jj + 1], block)
                    info['right'].append([jj, jj + 1, phi, theta])
                work = torch.stack(cols, dim=-1)
        _warn_singular_gradient(singular)
        phase_angle = torch.angle(torch.diagonal(work, dim1=-2, dim2=-1))
        info['phase_angle_ori'] = phase_angle
        kept, moved = (info['left'], info['right']) if left_mode else (info['right'], info['left'])
        for entry in kept:
            entry[2] = _period_cut(entry[2], period_phi)
            entry[3] = _period_cut(entry[3], period_theta)
            info['MZI_list'].append(entry)
        phase_list = list(phase_angle.unbind(dim=-1))
        for jj, ii, phi, theta in reversed(moved):
            phi_, theta_, phase_list[jj], phase_list[ii] = _clements_diagonal_transform(
                phi, theta, phase_list[jj], phase_list[ii], method
            )
            info['MZI_list'].append([jj, ii, _period_cut(phi_, period_phi), _period_cut(theta_, period_theta)])
        info['phase_angle'] = _period_cut(torch.stack(phase_list, dim=-1), 2 * torch.pi)
        return info, work

    @staticmethod
    def _squeeze_info_torch(info: dict[str, Any]) -> dict[str, Any]:
        """Remove the synthetic batch axis for unbatched 2D PyTorch inputs."""
        squeezed: dict[str, Any] = {
            'N': info['N'],
            'method': info['method'],
            'MZI_list': [[jj, ii, phi.squeeze(0), theta.squeeze(0)] for jj, ii, phi, theta in info['MZI_list']],
            'phase_angle': info['phase_angle'].squeeze(0),
        }
        if 'phase_angle_ori' in info:
            squeezed['phase_angle_ori'] = info['phase_angle_ori'].squeeze(0)
        if 'right' in info:
            squeezed['right'] = [[jj, ii, phi.squeeze(0), theta.squeeze(0)] for jj, ii, phi, theta in info['right']]
        if 'left' in info:
            squeezed['left'] = [[jj, ii, phi.squeeze(0), theta.squeeze(0)] for jj, ii, phi, theta in info['left']]
        return squeezed

    @staticmethod
    def _squeeze_dic_mzi_torch(
        dic_mzi: dict[tuple[int, int], list[torch.Tensor]],
    ) -> dict[tuple[int, int], list[torch.Tensor]]:
        """Remove the synthetic batch axis from grouped MZI tensors."""
        out: dict[tuple[int, int], list[torch.Tensor]] = defaultdict(list)
        for key, items in dic_mzi.items():
            out[key] = [item.squeeze(0) for item in items]
        return out

    def sort_mzi(self, mzi_info: dict[str, Any]) -> dict[tuple[int, int], list[list[float]]]:
        """Sort MZI parameters by waveguide pair for plotting and circuit encoding."""
        dic_mzi: dict[tuple[int, int], list[list[float]]] = defaultdict(list)
        mzi_list = mzi_info['MZI_list']
        if self.method == 'cssl':
            for entry in mzi_list:
                dic_mzi[tuple(entry[0:2])].append(list(entry[2:][::-1]))
            for items in dic_mzi.values():
                items.reverse()
        else:
            for entry in mzi_list:
                dic_mzi[tuple(entry[0:2])].append(list(entry[2:]))
        return dic_mzi

    def _sort_mzi_torch(self, mzi_info: dict[str, Any]) -> dict[tuple[int, int], list[torch.Tensor]]:
        """Sort batched PyTorch MZI parameters by waveguide pair."""
        dic_mzi: dict[tuple[int, int], list[torch.Tensor]] = defaultdict(list)
        mzi_list = mzi_info['MZI_list']
        if self.method == 'cssl':
            for entry in mzi_list:
                dic_mzi[tuple(entry[0:2])].append(torch.stack([entry[3], entry[2]], dim=-1))
            for items in dic_mzi.values():
                items.reverse()
        else:
            for entry in mzi_list:
                dic_mzi[tuple(entry[0:2])].append(torch.stack([entry[2], entry[3]], dim=-1))
        return dic_mzi

    def ps_pos(
        self, dic_mzi: dict[tuple[int, int], list[Sequence[float]]], phase_angle: np.ndarray
    ) -> dict[tuple[int, int], float] | None:
        """Label the ``(mode, column)`` position of each phase shifter for ``'cssr'`` and ``'cssl'``."""
        if self.method not in ('cssr', 'cssl'):
            return None
        dic_pos: dict[tuple[int, int], float] = {}
        nmode = int(self.unitary.shape[-1])
        for mode in range(nmode - 1):
            pair = (mode, mode + 1)
            value = np.asarray(dic_mzi[pair], dtype=np.float64).reshape(-1)
            if self.method == 'cssr':
                for k, angle in enumerate(value):
                    dic_pos[(mode, k)] = float(angle)
                dic_pos[(mode, len(value))] = float(phase_angle[mode])
            else:
                dic_pos[(mode, 0)] = float(phase_angle[mode])
                for k, angle in enumerate(value):
                    dic_pos[(mode, k + 1)] = float(angle)
        dic_pos[(nmode - 1, 0)] = float(phase_angle[nmode - 1])
        return dic_pos

    def _ps_pos_torch(
        self, dic_mzi: dict[tuple[int, int], list[torch.Tensor]], phase_angle: torch.Tensor
    ) -> dict[tuple[int, int], torch.Tensor] | None:
        """Label the ``(mode, column)`` position of each phase shifter for batched PyTorch inputs."""
        if self.method not in ('cssr', 'cssl'):
            return None
        dic_pos: dict[tuple[int, int], torch.Tensor] = {}
        nmode = int(self.unitary.shape[-1])
        for mode in range(nmode - 1):
            pair = (mode, mode + 1)
            items = dic_mzi[pair]
            value = torch.cat(items, dim=-1) if items else phase_angle.new_empty(phase_angle.shape[0], 0)
            if self.method == 'cssr':
                for k in range(value.shape[-1]):
                    dic_pos[(mode, k)] = value[:, k]
                dic_pos[(mode, value.shape[-1])] = phase_angle[:, mode]
            else:
                dic_pos[(mode, 0)] = phase_angle[:, mode]
                for k in range(value.shape[-1]):
                    dic_pos[(mode, k + 1)] = value[:, k]
        dic_pos[(nmode - 1, 0)] = phase_angle[:, nmode - 1]
        return dic_pos
