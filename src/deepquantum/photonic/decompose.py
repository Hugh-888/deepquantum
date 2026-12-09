"""Decompose the unitary matrix"""

import warnings
from collections import defaultdict
from collections.abc import Callable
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


def _period_cut(input_angle: torch.Tensor, period: float = 2 * np.pi) -> torch.Tensor:
    """Wrap an angle into ``[0, period)``."""
    return torch.remainder(input_angle, period)


def _calc_factor_inverse(method: str, phi: torch.Tensor, theta: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Compute the global phase prefactor of ``T^{-1}``."""
    if 'sd' in method:
        return torch.full_like(theta, -1j, dtype=dtype)
    if 'ss' in method:
        return (-1j * torch.exp(-0.5j * theta)).to(dtype)
    if 'dd' in method:
        return (-1j * torch.exp(-0.5j * (theta - phi))).to(dtype)
    if 'ds' in method:
        return (-1j * torch.exp(0.5j * phi)).to(dtype)
    raise ValueError(f'Unsupported decomposition method {method!r}.')


def _mzi_block(
    phi: torch.Tensor, theta: torch.Tensor, method: str, dtype: torch.dtype, *, inverse: bool, transpose: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the 2x2 block ``(m00, m01, m10, m11)`` of ``T = T_r^{(-1)}[^T]`` on its mode pair."""
    factor = _calc_factor_inverse(method, phi, theta, dtype)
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


def _rotate_rows(
    row0: torch.Tensor, row1: torch.Tensor, block: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return rows ``(r0, r1)`` of ``T @ unitary`` from rows ``(r0, r1)`` of ``unitary``, each of shape (batch, N)."""
    m00, m01, m10, m11 = block
    return (
        m00.unsqueeze(-1) * row0 + m01.unsqueeze(-1) * row1,
        m10.unsqueeze(-1) * row0 + m11.unsqueeze(-1) * row1,
    )


def _rotate_cols(
    col0: torch.Tensor, col1: torch.Tensor, block: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return columns ``(c0, c1)`` of ``unitary @ T`` from columns ``(c0, c1)`` of ``unitary``, each (batch, N)."""
    m00, m01, m10, m11 = block
    return (
        col0 * m00.unsqueeze(-1) + col1 * m10.unsqueeze(-1),
        col0 * m01.unsqueeze(-1) + col1 * m11.unsqueeze(-1),
    )


def _ratio_phase(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return a complex number with the phase of ``a / b`` (or of ``a`` when ``b == 0``), without dividing.

    MZI phases are principal values of ``angle(+-ratio)`` with ``ratio = a / b``. Keeping that branch matters
    for methods whose phase period is ``4 * pi``, where ``phi`` and ``phi + 2 * pi`` are different settings.
    """
    return torch.where(b == 0, a, a * b.conj())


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
    ``(batch, N, N)`` across CPU, CUDA, and MPS devices. NumPy inputs are decomposed by the same PyTorch
    implementation in ``complex128`` and returned as Python floats and NumPy arrays.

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
            tensor = torch.from_numpy(self.unitary).unsqueeze(0)
        elif isinstance(unitary, torch.Tensor):
            if unitary.ndim not in (2, 3) or unitary.shape[-1] != unitary.shape[-2]:
                raise TypeError('The tensor to be decomposed must have shape (N, N) or (batch, N, N).')
            self._batched = unitary.ndim == 3
            complex_dtype = torch.complex128 if unitary.dtype in (torch.float64, torch.complex128) else torch.complex64
            tensor = unitary.to(dtype=complex_dtype)
            if not self._batched:
                tensor = tensor.unsqueeze(0)
            self.unitary = tensor
        else:
            raise TypeError('The matrix to be decomposed must be in the type of numpy array or torch tensor.')
        self._tensor = tensor
        self._check_unitary(tensor)
        self.method = method

    def _check_unitary(self, tensor: torch.Tensor) -> None:
        """Warn if any matrix of the batch deviates from unitarity on average over its entries."""
        n_dim = tensor.shape[-1]
        if n_dim == 0:
            return
        with torch.no_grad():
            eye = torch.eye(n_dim, dtype=tensor.real.dtype, device=tensor.device)
            # Explicit real/imag Gram product avoids PyTorch MPS complex .mH matmul bugs.
            gram_re = tensor.real @ tensor.real.mT + tensor.imag @ tensor.imag.mT
            gram_im = tensor.imag @ tensor.real.mT - tensor.real @ tensor.imag.mT
            # Average within each matrix only, so unitary entries cannot dilute a non-unitary one.
            unitary_err = torch.hypot(gram_re - eye, gram_im).mean(dim=(-2, -1))
            tol = 1e-5 if tensor.dtype == torch.complex64 else 1e-6
            bad = (unitary_err > tol).nonzero().flatten().tolist()
        if bad:
            where = ''
            if self._batched:
                shown = ', '.join(str(i) for i in bad[:5]) + (', ...' if len(bad) > 5 else '')
                where = f' (batch indices {shown})'
            warnings.warn(
                f'Make sure the input matrix is unitary{where}, in case of an abnormal computation result.',
                UserWarning,
                stacklevel=3,
            )

    def decomp(
        self,
    ) -> tuple[dict[str, Any], dict[tuple[int, int], list[Any]], dict[tuple[int, int], Any] | None]:
        """Decompose the unitary matrix.

        Angles are Python floats and phase arrays are NumPy arrays of shape ``(N,)`` for a NumPy input. For a
        tensor input, they are real tensors on its device, ``float32`` for ``complex64``/``float32`` inputs and
        ``float64`` otherwise, with shape ``()`` and ``(N,)``, or ``(batch,)`` and ``(batch, N)`` for a batch.
        ``theta`` and ``phi`` are wrapped to ``[0, period)`` with periods ``2 * pi`` or ``4 * pi`` depending on
        the method, and phases of the diagonal layer to ``[0, 2 * pi)``.

        Returns:
            ``(info, dic_mzi, dic_pos)`` where:
            - ``info`` contains ``'N'``, ``'method'``, ``'MZI_list'`` and ``'phase_angle'`` (plus ``'left'``,
              ``'right'`` and ``'phase_angle_ori'`` for Clements). Each entry of ``'MZI_list'`` is
              ``[mode_j, mode_i, phi, theta]``, in the order ``M_1, ..., M_K`` of the class formula, and
              ``'phase_angle'`` holds the phases of ``D``.
            - ``dic_mzi`` maps each mode pair ``(mode_j, mode_i)`` to its MZIs, each as ``[phi, theta]`` (a list
              for floats, a tensor with a trailing axis of size 2 otherwise). For ``'cssl'`` they are
              ``[theta, phi]`` in circuit order.
            - ``dic_pos`` maps ``(mode, column)`` to the angle of each phase shifter in the column order of
              :class:`~deepquantum.photonic.ansatz.Clements` for ``'cssr'`` and ``'cssl'``, for use with
              :meth:`~deepquantum.photonic.ansatz.Clements.dict2data`, and is ``None`` for other methods.
        """
        method = self.method
        if method not in _VALID_METHODS:
            raise LookupError(f'Unsupported decomposition method {method!r}; expected one of {_VALID_METHODS}.')
        info = self._decomp_c(self._tensor) if method[0] == 'c' else self._decomp_r(self._tensor)
        if not self._is_torch:
            info = self._convert_info(info, lambda t: float(t.squeeze(0)), lambda t: t.squeeze(0).numpy())
        elif not self._batched:
            info = self._convert_info(info, lambda t: t.squeeze(0), lambda t: t.squeeze(0))
        dic_mzi = self.sort_mzi(info)
        dic_pos = self.ps_pos(dic_mzi, info['phase_angle'])
        return info, dic_mzi, dic_pos

    def _decomp_r(self, unitary: torch.Tensor) -> dict[str, Any]:
        """Decompose a batch of unitaries using the Reck structure.

        Every step mixes two columns, so the columns are kept in a list and each step replaces two of them,
        which costs O(batch * N) instead of copying the whole matrix.
        """
        method = self.method
        work = unitary.mT if method[-1] == 'l' else unitary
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
                block = _mzi_block(phi, theta, method, work.dtype, inverse=True, transpose=False)
                cols[jj], cols[ii] = _rotate_cols(cols[jj], cols[ii], block)
                info['MZI_list'].append([jj, ii, _period_cut(phi, period_phi), _period_cut(theta, period_theta)])
        work = torch.stack(cols, dim=-1)
        info['phase_angle'] = _period_cut(torch.angle(torch.diagonal(work, dim1=-2, dim2=-1)), 2 * torch.pi)
        _warn_singular_gradient(singular)
        return info

    def _decomp_c(self, unitary: torch.Tensor) -> dict[str, Any]:
        """Decompose a batch of unitaries using the Clements structure.

        Odd anti-diagonals are eliminated from the left (rows) and even ones from the right (columns), with
        ``T_r`` for right-ordered and ``T_l = T_r^T`` for left-ordered methods. The MZIs on the far side of the
        phase layer are then moved through it, which gives the same mesh as the ``Clements`` circuit.

        Each anti-diagonal only mixes rows or only columns, so the matrix is split into rows or columns once
        per anti-diagonal and each step replaces two of them. A step costs O(batch * N) and autograd keeps
        one full matrix per anti-diagonal.
        """
        method = self.method
        left_mode = method[-1] == 'l'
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
                    # T_r @ U for right-ordered methods, T_l^{-1} @ U for left-ordered ones
                    block = _mzi_block(phi, theta, method, work.dtype, inverse=left_mode, transpose=left_mode)
                    rows[ii - 1], rows[ii] = _rotate_rows(rows[ii - 1], rows[ii], block)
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
                    # U @ T_r^{-1} for right-ordered methods, U @ T_l for left-ordered ones
                    block = _mzi_block(phi, theta, method, work.dtype, inverse=not left_mode, transpose=left_mode)
                    cols[jj], cols[jj + 1] = _rotate_cols(cols[jj], cols[jj + 1], block)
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
        return info

    @staticmethod
    def _convert_info(
        info: dict[str, Any], angle_fn: Callable[[torch.Tensor], Any], array_fn: Callable[[torch.Tensor], Any]
    ) -> dict[str, Any]:
        """Apply ``angle_fn`` to every MZI angle and ``array_fn`` to every phase array of ``info``."""
        converted: dict[str, Any] = {'N': info['N'], 'method': info['method']}
        for key in ('MZI_list', 'right', 'left'):
            if key in info:
                converted[key] = [[jj, ii, angle_fn(phi), angle_fn(theta)] for jj, ii, phi, theta in info[key]]
        for key in ('phase_angle', 'phase_angle_ori'):
            if key in info:
                converted[key] = array_fn(info[key])
        return converted

    def sort_mzi(self, mzi_info: dict[str, Any]) -> dict[tuple[int, int], list[Any]]:
        """Sort MZI parameters by waveguide pair for plotting and circuit encoding.

        Each entry is ``[phi, theta]`` (``[theta, phi]`` for ``'cssl'``, in circuit order), as a list of floats
        for float angles or a tensor with a trailing axis of size 2 for tensor angles.
        """
        dic_mzi: dict[tuple[int, int], list[Any]] = defaultdict(list)
        for jj, ii, phi, theta in mzi_info['MZI_list']:
            pair = (theta, phi) if self.method == 'cssl' else (phi, theta)
            dic_mzi[(jj, ii)].append(torch.stack(pair, dim=-1) if isinstance(phi, torch.Tensor) else list(pair))
        if self.method == 'cssl':
            for items in dic_mzi.values():
                items.reverse()
        return dic_mzi

    def ps_pos(
        self, dic_mzi: dict[tuple[int, int], list[Any]], phase_angle: np.ndarray | torch.Tensor
    ) -> dict[tuple[int, int], Any] | None:
        """Label the ``(mode, column)`` position of each phase shifter for ``'cssr'`` and ``'cssl'``.

        Float angles give float values; tensor angles give tensors with the leading batch shape of
        ``phase_angle``. Other methods return ``None``.
        """
        if self.method not in ('cssr', 'cssl'):
            return None

        def split(item: Any) -> list[Any]:
            return list(item.unbind(-1)) if isinstance(item, torch.Tensor) else [float(angle) for angle in item]

        dic_pos: dict[tuple[int, int], Any] = {}
        for mode in range(phase_angle.shape[-1]):
            angles = [angle for item in dic_mzi.get((mode, mode + 1), []) for angle in split(item)]
            phase = phase_angle[..., mode] if isinstance(phase_angle, torch.Tensor) else float(phase_angle[mode])
            column = angles + [phase] if self.method == 'cssr' else [phase] + angles
            for k, angle in enumerate(column):
                dic_pos[(mode, k)] = angle
        return dic_pos
