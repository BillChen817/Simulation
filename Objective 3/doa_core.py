"""
doa_core.py
================================================================================
Core algorithms for OBJECTIVE 3 -- 2D direction-of-arrival (DOA) estimation.

Array model: uniform planar array (UPA), Nx x Ny elements, spacing d = lambda/2.
A source with direction cosines (u, v) = (sin th cos ph, sin th sin ph) produces
the steering vector
        a(u,v)[m,n] = exp( j*pi*(m*u + n*v) ),   m=0..Nx-1, n=0..Ny-1.

Estimators implemented:
  * sim_dft_doa  -- the WAVE-DOMAIN estimator: the SIM computes the 2D-DFT of the
                    array snapshot (Objective 2), giving the angular-energy map;
                    the peak (+ quadratic interpolation) is the DOA estimate.
  * music_2d     -- classical subspace super-resolution (digital baseline).
  * esprit_2d    -- 2D TLS-ESPRIT with eigenvalue pairing (digital baseline).
  * crb_2d       -- deterministic Cramer-Rao bound (theoretical limit).

All plain NumPy so the Monte-Carlo results are reproducible.
================================================================================
"""

import numpy as np

C_LIGHT = 299_792_458.0


# ----------------------------------------------------------------------------
def steering(Nx, Ny, u, v):
    """Return the (Nx*Ny,) steering vector for direction cosines (u,v)."""
    m = np.arange(Nx); n = np.arange(Ny)
    ax = np.exp(1j * np.pi * m * u)          # (Nx,)
    ay = np.exp(1j * np.pi * n * v)          # (Ny,)
    return np.kron(ax, ay)                    # (Nx*Ny,)


def steering_matrix(Nx, Ny, U, V):
    """Steering matrix (N, K) for arrays of direction cosines U,V (len K)."""
    return np.column_stack([steering(Nx, Ny, u, v) for u, v in zip(U, V)])


def snapshots(Nx, Ny, U, V, T, snr_db, powers=None, rng=None):
    """Generate T array snapshots.  SNR is per-source (signal power / noise
    power).  Returns Y of shape (N, T)."""
    rng = rng or np.random.default_rng()
    N = Nx * Ny; K = len(U)
    A = steering_matrix(Nx, Ny, U, V)         # (N,K)
    if powers is None:
        powers = np.ones(K)
    snr = 10 ** (snr_db / 10.0)
    noise_p = 1.0
    sig_amp = np.sqrt(snr * noise_p * powers)  # per-source amplitude
    # random complex source symbols
    S = (rng.standard_normal((K, T)) + 1j * rng.standard_normal((K, T))) / np.sqrt(2)
    S = sig_amp[:, None] * S
    Nz = (rng.standard_normal((N, T)) + 1j * rng.standard_normal((N, T))) * np.sqrt(noise_p / 2)
    return A @ S + Nz


# ----------------------------------------------------------------------------
# WAVE-DOMAIN estimator: SIM 2D-DFT (Bartlett) beamformer + quadratic interp
# ----------------------------------------------------------------------------
def _quad_interp_peak(P, ki, axis_len):
    """1-D quadratic peak offset (in bins) from 3 samples around a maximum."""
    im1 = P[(ki - 1) % axis_len]; i0 = P[ki]; ip1 = P[(ki + 1) % axis_len]
    denom = (im1 - 2 * i0 + ip1)
    if abs(denom) < 1e-12:
        return 0.0
    delta = 0.5 * (im1 - ip1) / denom
    return float(np.clip(delta, -0.5, 0.5))


def sim_angular_spectrum(Nx, Ny, y, os=8):
    """The SIM output: |2D-DFT(snapshot)|^2 as an (os*Nx, os*Ny) angular-energy
    map on the direction-cosine grid, fftshifted so u,v run over [-1,1).

    ``os`` is the angular oversampling factor -- physically the SIM emits an
    N->M zero-padded DFT (more output meta-atoms), which finely samples the same
    continuous beamformer response.  os=1 is the plain array DFT grid."""
    Y = y.reshape(Nx, Ny)
    Z = np.fft.fftshift(np.fft.fft2(Y, s=(os * Nx, os * Ny)))
    return np.abs(Z) ** 2


def sim_dft_doa(Nx, Ny, Y, K=1, os=8):
    """Estimate K DOAs from the SIM angular spectrum (averaged over snapshots).
    Peak picking on the oversampled grid + quadratic interpolation."""
    if Y.ndim == 1:
        Y = Y[:, None]
    Mx, My = os * Nx, os * Ny
    P = np.zeros((Mx, My))
    for t in range(Y.shape[1]):
        P += sim_angular_spectrum(Nx, Ny, Y[:, t], os=os)
    P /= Y.shape[1]
    ug = (np.arange(Mx) - Mx // 2) * (2.0 / Mx)
    vg = (np.arange(My) - My // 2) * (2.0 / My)
    U_hat, V_hat = [], []
    Pw = P.copy()
    null = max(1, os)                          # null ~one beamwidth for next src
    for _ in range(K):
        ki, li = np.unravel_index(np.argmax(Pw), Pw.shape)
        du = _quad_interp_peak(Pw[:, li], ki, Mx)
        dv = _quad_interp_peak(Pw[ki, :], li, My)
        U_hat.append(ug[ki] + du * (2.0 / Mx))
        V_hat.append(vg[li] + dv * (2.0 / My))
        for a in range(-null, null + 1):
            for b in range(-null, null + 1):
                Pw[(ki + a) % Mx, (li + b) % My] = 0.0
    return np.array(U_hat), np.array(V_hat), P


# ----------------------------------------------------------------------------
# 2D-MUSIC  (digital subspace baseline)
# ----------------------------------------------------------------------------
def music_2d(Nx, Ny, Y, K, grid=121, refine=True):
    N = Nx * Ny
    R = (Y @ Y.conj().T) / Y.shape[1]
    w, E = np.linalg.eigh(R)                   # ascending eigenvalues
    En = E[:, :N - K]                          # noise subspace
    ug = np.linspace(-1, 1, grid, endpoint=False)
    vg = np.linspace(-1, 1, grid, endpoint=False)
    m = np.arange(Nx); n = np.arange(Ny)
    # build steering for whole grid: A_grid (N, grid*grid)
    AX = np.exp(1j * np.pi * np.outer(m, ug))  # (Nx,grid)
    AY = np.exp(1j * np.pi * np.outer(n, vg))  # (Ny,grid)
    # spectrum P[iu,iv] = 1/|| En^H a(u,v) ||^2  (vectorised)
    EnH = En.conj().T                          # (N-K, N)
    P = _music_spectrum(EnH, AX, AY, Nx, Ny, grid)
    ki, li = np.unravel_index(np.argmax(P), P.shape)
    U_hat = [ug[ki]]; V_hat = [vg[li]]
    if K > 1:
        Pw = P.copy()
        # crude multi-peak: null neighbourhood, repeat
        rad = max(2, grid // 30)
        for _ in range(K - 1):
            for a in range(-rad, rad + 1):
                for b in range(-rad, rad + 1):
                    Pw[(ki + a) % grid, (li + b) % grid] = 0
            ki, li = np.unravel_index(np.argmax(Pw), Pw.shape)
            U_hat.append(ug[ki]); V_hat.append(vg[li])
    U_hat = np.array(U_hat); V_hat = np.array(V_hat)
    if refine:
        du = ug[1] - ug[0]
        U_hat, V_hat = _refine_music(EnH, Nx, Ny, U_hat, V_hat, du)
    return U_hat, V_hat, P


def _music_spectrum(EnH, AX, AY, Nx, Ny, grid):
    # a(u,v) = kron(ax(u), ay(v)); En^H a = sum over (m,n)
    # reshape EnH into (N-K, Nx, Ny); then contract with ax and ay
    r = EnH.shape[0]
    E3 = EnH.reshape(r, Nx, Ny)
    # tmp[u] = sum_m E3[:,m,:] * ax[m,u]  -> (r, grid_u, Ny)
    tmp = np.einsum('rmn,mu->run', E3, AX)     # (r, grid, Ny)
    proj = np.einsum('run,nv->ruv', tmp, AY)   # (r, grid_u, grid_v)
    denom = np.sum(np.abs(proj) ** 2, axis=0)  # (grid,grid)
    return 1.0 / (denom + 1e-12)


def _refine_music(EnH, Nx, Ny, U, V, step):
    """Local Newton-free refine: sample a fine sub-grid around each estimate."""
    m = np.arange(Nx); n = np.arange(Ny); r = EnH.shape[0]
    E3 = EnH.reshape(r, Nx, Ny)
    Uo, Vo = [], []
    fu = np.linspace(-step, step, 21)
    for u0, v0 in zip(U, V):
        uu = u0 + fu; vv = v0 + fu
        AX = np.exp(1j * np.pi * np.outer(m, uu))
        AY = np.exp(1j * np.pi * np.outer(n, vv))
        tmp = np.einsum('rmn,mu->run', E3, AX)
        proj = np.einsum('run,nv->ruv', tmp, AY)
        P = 1.0 / (np.sum(np.abs(proj) ** 2, axis=0) + 1e-12)
        ki, li = np.unravel_index(np.argmax(P), P.shape)
        Uo.append(uu[ki]); Vo.append(vv[li])
    return np.array(Uo), np.array(Vo)


# ----------------------------------------------------------------------------
# 2D TLS-ESPRIT  (digital baseline)
# ----------------------------------------------------------------------------
def esprit_2d(Nx, Ny, Y, K):
    N = Nx * Ny
    R = (Y @ Y.conj().T) / Y.shape[1]
    w, E = np.linalg.eigh(R)
    Es = E[:, N - K:]                           # signal subspace (N,K)
    Es3 = Es.reshape(Nx, Ny, K)
    # x-direction shift invariance (rows m -> m+1)
    Es_x1 = Es3[:-1, :, :].reshape((Nx - 1) * Ny, K)
    Es_x2 = Es3[1:, :, :].reshape((Nx - 1) * Ny, K)
    Psi_x = np.linalg.pinv(Es_x1) @ Es_x2
    # y-direction shift invariance (cols n -> n+1)
    Es_y1 = Es3[:, :-1, :].reshape(Nx * (Ny - 1), K)
    Es_y2 = Es3[:, 1:, :].reshape(Nx * (Ny - 1), K)
    Psi_y = np.linalg.pinv(Es_y1) @ Es_y2
    # joint diagonalisation for automatic pairing: eig of Psi_x, apply vecs to Psi_y
    eigvals_x, Wv = np.linalg.eig(Psi_x)
    Winv = np.linalg.inv(Wv)
    phy = np.diag(Winv @ Psi_y @ Wv)
    u = np.angle(eigvals_x) / np.pi
    v = np.angle(phy) / np.pi
    return u, v


# ----------------------------------------------------------------------------
# Deterministic Cramer-Rao Bound (2D)
# ----------------------------------------------------------------------------
def crb_2d(Nx, Ny, U, V, snr_db, T, powers=None):
    """Deterministic CRB for direction cosines. Returns (crb_u, crb_v) variances
    for each source."""
    K = len(U)
    if powers is None:
        powers = np.ones(K)
    snr = 10 ** (snr_db / 10.0)
    return _crb_numeric(Nx, Ny, U, V, snr, T, powers)


def _crb_numeric(Nx, Ny, U, V, snr, T, powers):
    K = len(U); N = Nx * Ny
    A = steering_matrix(Nx, Ny, U, V)
    m = np.arange(Nx); n = np.arange(Ny)
    mm = np.kron(m, np.ones(Ny)); nn = np.kron(np.ones(Nx), n)
    Du = 1j * np.pi * (mm[:, None] * A)
    Dv = 1j * np.pi * (nn[:, None] * A)
    D = np.hstack([Du, Dv])                    # (N, 2K): [du_1..du_K, dv_1..dv_K]
    Pperp = np.eye(N) - A @ np.linalg.pinv(A)
    p = np.asarray(powers) * snr               # source SNR (noise power = 1)
    Pmat = np.diag(np.concatenate([p, p]))
    FIM = 2 * T * np.real((D.conj().T @ Pperp @ D) * Pmat.conj())
    CRBm = np.linalg.inv(FIM)
    crb_u = np.diag(CRBm)[:K]
    crb_v = np.diag(CRBm)[K:]
    return crb_u, crb_v


# ----------------------------------------------------------------------------
def sim_latency_ns(n_layers, layer_gap, io_gap):
    """Physical propagation latency through the SIM stack [nanoseconds]."""
    dist = 2 * io_gap + (n_layers - 1) * layer_gap
    return dist / C_LIGHT * 1e9


if __name__ == "__main__":
    # quick self-test at high SNR
    Nx = Ny = 8
    U = [0.30]; V = [-0.45]
    rng = np.random.default_rng(0)
    Y = snapshots(Nx, Ny, U, V, T=50, snr_db=20, rng=rng)
    us, vs, _ = sim_dft_doa(Nx, Ny, Y, K=1)
    um, vm, _ = music_2d(Nx, Ny, Y, K=1)
    ue, ve = esprit_2d(Nx, Ny, Y, K=1)
    cu, cv = crb_2d(Nx, Ny, U, V, 20, 50)
    print(f"true      u,v = {U[0]:+.3f}, {V[0]:+.3f}")
    print(f"SIM-DFT   u,v = {us[0]:+.3f}, {vs[0]:+.3f}")
    print(f"MUSIC     u,v = {um[0]:+.3f}, {vm[0]:+.3f}")
    print(f"ESPRIT    u,v = {ue[0]:+.3f}, {ve[0]:+.3f}")
    print(f"CRB rmse  u,v = {np.sqrt(cu[0]):.4f}, {np.sqrt(cv[0]):.4f}")
