"""
sim_core.py
================================================================================
Shared physical-layer model for the MSc project

    "Electromagnetic information processing using physical neural networks"
    Zhaoyang Chen (K25071498) -- supervised by Prof. Marco Di Renzo

This module implements the electromagnetic forward model of a Stacked
Intelligent Metasurface (SIM) that behaves as a Physical Neural Network (PNN).

Physics references (all from the project reading list):
  [3] J. An et al., "Two-Dimensional Direction-of-Arrival Estimation Using
      Stacked Intelligent Metasurfaces," IEEE JSAC 42(10), 2024.
      -> Rayleigh-Sommerfeld inter-layer propagation, phase == weight mapping.
  [4] A. Abrardo, A. Toccafondi, M. Di Renzo, "Design of Reconfigurable
      Intelligent Surfaces by Using S-Parameter Multiport Network Theory,"
      IEEE TWC 23(11), 2024.
      -> mutual-coupling model  S_total = S_iso (I - C S_iso)^-1.
  [5] C. C. Wanjura, F. Marquardt, "Fully nonlinear neuromorphic computing
      with linear wave scattering," Nat. Phys. 20, 2024.
      -> structural nonlinearity: input encoded into the physical configuration.

Everything is plain NumPy so the results are fully reproducible on any machine.
================================================================================
"""

import numpy as np

# ----------------------------------------------------------------------------
# Physical constants / default 6G (mmWave) operating point
# ----------------------------------------------------------------------------
C_LIGHT = 299_792_458.0          # speed of light [m/s]
F0      = 28e9                    # carrier frequency [Hz]  (28 GHz, 6G FR2)
LAMBDA  = C_LIGHT / F0            # wavelength [m]  ~ 10.71 mm
K0      = 2.0 * np.pi / LAMBDA    # free-space wavenumber [rad/m]


# ----------------------------------------------------------------------------
# Geometry helper
# ----------------------------------------------------------------------------
def layer_coordinates(n_side, pitch, z):
    """Return (N,3) array of meta-atom centre coordinates for one planar layer.

    The N = n_side*n_side atoms sit on a centred square lattice in the x-y
    plane at longitudinal position ``z``.
    """
    idx = (np.arange(n_side) - (n_side - 1) / 2.0) * pitch
    xx, yy = np.meshgrid(idx, idx, indexing="ij")
    pts = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, z)])
    return pts


# ----------------------------------------------------------------------------
# Rayleigh-Sommerfeld inter-layer propagation  (reference [3], Eq. of An et al.)
# ----------------------------------------------------------------------------
def rayleigh_sommerfeld_matrix(src_pts, dst_pts, area, normalize=True):
    """Free-space propagation matrix W between two parallel atom planes.

    The (q, p) entry is the field at destination atom q produced by a unit
    excitation of source atom p, using the first Rayleigh-Sommerfeld solution
    (identical to the diffractive-network / An-et-al. transmission coefficient):

        w_qp = (A * cos(chi) / r) * ( 1/(2*pi*r) - j/lambda ) * exp(j*k*r)

    with r the atom-to-atom distance, cos(chi)=dz/r the obliquity factor and
    A the physical area of a meta-atom.

    Parameters
    ----------
    src_pts, dst_pts : (N,3) and (M,3) atom coordinates [m]
    area             : meta-atom area A [m^2]
    normalize        : rescale W by its spectral norm so the cascade stays
                       well-conditioned (does not change the physics, only the
                       global gain -- standard practice for SIM optimisation).

    Returns
    -------
    W : (M, N) complex propagation matrix.
    """
    # pairwise vector r_q - r_p
    diff = dst_pts[:, None, :] - src_pts[None, :, :]      # (M,N,3)
    r = np.sqrt(np.sum(diff**2, axis=-1))                 # (M,N)
    r = np.maximum(r, 1e-9)                               # avoid /0
    dz = np.abs(diff[..., 2])                             # longitudinal gap
    cos_chi = dz / r
    W = (area * cos_chi / r) * (1.0 / (2.0 * np.pi * r) - 1j / LAMBDA) \
        * np.exp(1j * K0 * r)
    if normalize:
        s = np.linalg.norm(W, 2)          # largest singular value
        if s > 0:
            W = W / s
    return W


# ----------------------------------------------------------------------------
# SIM: cascade of propagation + programmable phase layers
# ----------------------------------------------------------------------------
class StackedMetasurface:
    """Multi-layer SIM forward model  y = W_out Phi_L W_L ... Phi_1 W_1 x.

    Each layer l owns:
      * a fixed propagation matrix W_l (Rayleigh-Sommerfeld), and
      * a diagonal phase screen  Phi_l = diag(exp(j*theta_l))  whose phases
        theta_l ARE the trainable weights of the physical neural network.

    This is the object referred to by Objective 1: "phase responses of the
    meta-atoms are directly associated with the network weights".
    """

    def __init__(self, n_side=8, n_layers=5, pitch=None, layer_gap=None,
                 src_gap=None, out_gap=None):
        self.n_side = n_side
        self.N = n_side * n_side
        self.L = n_layers
        self.pitch = pitch if pitch is not None else LAMBDA / 2.0
        self.layer_gap = layer_gap if layer_gap is not None else LAMBDA
        self.src_gap = src_gap if src_gap is not None else LAMBDA
        self.out_gap = out_gap if out_gap is not None else LAMBDA
        self.area = self.pitch ** 2

        # atom coordinates for every layer
        self.z_layers = [self.src_gap + l * self.layer_gap for l in range(n_layers)]
        self.layers_pts = [layer_coordinates(n_side, self.pitch, z)
                           for z in self.z_layers]
        # source plane (single centred aperture where the input field lives)
        self.src_pts = layer_coordinates(n_side, self.pitch, 0.0)
        # receiver plane behind the last layer
        self.out_pts = layer_coordinates(n_side, self.pitch,
                                         self.z_layers[-1] + self.out_gap)

        # Fixed propagation matrices ------------------------------------------
        self.W = []                      # W[0]: source->layer0, W[l]: layer(l-1)->layer l
        self.W.append(rayleigh_sommerfeld_matrix(self.src_pts,
                                                 self.layers_pts[0], self.area))
        for l in range(1, n_layers):
            self.W.append(rayleigh_sommerfeld_matrix(self.layers_pts[l - 1],
                                                     self.layers_pts[l], self.area))
        # last-layer -> receiver
        self.W_out = rayleigh_sommerfeld_matrix(self.layers_pts[-1],
                                                self.out_pts, self.area)

    # ----- forward pass ------------------------------------------------------
    def forward(self, x, thetas, return_all=False):
        """Propagate input field x through the SIM with phase config `thetas`.

        x       : (N,) complex incident field on the source aperture
        thetas  : (L, N) real phase screens
        returns : y (N,) complex field on the receiver plane
                  (and the list of intermediate fields if return_all).
        """
        fields = []
        a = self.W[0] @ x                       # source -> layer 0
        for l in range(self.L):
            p = np.exp(1j * thetas[l])          # Phi_l
            u = p * a                            # apply phase screen
            if l < self.L - 1:
                a = self.W[l + 1] @ u            # -> next layer
            else:
                a = self.W_out @ u               # last layer -> receiver
            fields.append(a)
        y = a
        if return_all:
            return y, fields
        return y

    # ----- realised end-to-end transform matrix  G(theta) -------------------
    def transfer_matrix(self, thetas):
        """Return the N x N complex matrix G(theta) with y = G(theta) x.

        Because the medium is physically linear, for a *fixed* configuration
        theta the whole SIM is exactly a linear operator -- this function makes
        that operator explicit (used for the 2D-DFT study in Objective 2 and to
        visualise the 'weight matrix' of the physical network).
        """
        G = self.W[0].copy()
        for l in range(self.L):
            G = np.diag(np.exp(1j * thetas[l])) @ G
            G = (self.W[l + 1] if l < self.L - 1 else self.W_out) @ G
        return G


# ----------------------------------------------------------------------------
# Mutual-coupling / multiport model  (reference [4])  -> STRUCTURAL NONLINEARITY
# ----------------------------------------------------------------------------
def inplane_coupling_matrix(pts, rho_target=0.5):
    """Build an in-plane mutual-coupling matrix C between meta-atoms.

    Uses the free-space scalar Green's function  exp(j k r)/(k r)  between atom
    centres (zero self-coupling), then globally scales it so that the spectral
    radius of C equals ``rho_target``.  Guaranteeing rho(C) < 1 makes the
    multiple-reflection series  (I - C S_iso)^-1 = sum_n (C S_iso)^n  converge,
    exactly as required by the multiport formulation of [4].
    """
    d = pts[:, None, :] - pts[None, :, :]
    r = np.sqrt(np.sum(d**2, axis=-1))
    N = pts.shape[0]
    C = np.zeros((N, N), dtype=complex)
    off = ~np.eye(N, dtype=bool)
    C[off] = np.exp(1j * K0 * r[off]) / (K0 * r[off])
    # scale to a prescribed spectral radius
    rho = np.max(np.abs(np.linalg.eigvals(C)))
    if rho > 0:
        C = C * (rho_target / rho)
    return C


def multiport_response(theta, C, b_inc):
    """Self-consistent scattered field from a coupled tunable-load metasurface.

    Physical picture (single reflective SIM layer, ref [4]):
      * each atom n is a 1-port tunable load with reflection  Gamma_n=exp(j*th).
      * atoms exchange energy through the coupling matrix C.
      * the self-consistent scattered amplitudes obey
              a = Gamma (b_inc + C a)  ==>  a = (I - Gamma C)^-1 Gamma b_inc
        which is the  S_total = S_iso (I - C S_iso)^-1  law of the proposal.

    Returns the coupled response  a  (nonlinear in theta) AND the naive cascade
    prediction  a_lin = Gamma b_inc  (the unidirectional model that ignores
    multiple reflections -- linear in exp(j*theta)).
    """
    Gamma = np.exp(1j * np.asarray(theta))
    N = Gamma.size
    M = np.eye(N) - (Gamma[:, None] * C)          # I - Gamma C
    a = np.linalg.solve(M, Gamma * b_inc)         # coupled (nonlinear)
    a_lin = Gamma * b_inc                          # no-coupling (linear cascade)
    return a, a_lin


if __name__ == "__main__":
    sim = StackedMetasurface()
    print(f"lambda = {LAMBDA*1e3:.3f} mm,  k0 = {K0:.1f} rad/m")
    print(f"SIM: {sim.L} layers x {sim.N} atoms,  pitch = {sim.pitch*1e3:.2f} mm")
    x = np.ones(sim.N, dtype=complex)
    th = np.zeros((sim.L, sim.N))
    y = sim.forward(x, th)
    print("forward output energy:", np.sum(np.abs(y)**2))
