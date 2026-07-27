"""
obj1_em_pnn.py
================================================================================
OBJECTIVE 1  --  Formulate an EM-PNN model in which the phase responses of the
meta-atoms are directly associated with the network weights, so that NONLINEAR
EXPRESSIVITY can be achieved through the physical structure.

This script delivers three self-contained studies:

  A. PHYSICAL MODEL & PHASE<->WEIGHT MAPPING
     The SIM is written as  y = W_out Phi_L W_L ... Phi_1 W_1 x.
     For a fixed configuration it is exactly a linear operator G(theta); the
     programmable phases theta play the role of trainable network weights.

  B. STRUCTURAL NONLINEARITY  (the project's key novelty, refs [4],[5])
     Using the multiport model  a = (I - Gamma C)^-1 Gamma b_inc, we show the
     end-to-end response is a genuinely NONLINEAR function of the control phase,
     whereas the naive unidirectional cascade is linear in exp(j*theta).
     (This replaces the earlier broken "proof" that only showed 1e-16 noise.)

  C. NONLINEAR EXPRESSIVITY / TRAINABILITY
     Encoding the input into the physical configuration theta(x) turns the SIM
     into a nonlinear map x -> output-energy.  We train it by gradient descent
     (exact Wirtinger back-propagation, validated vs finite differences) to
     solve a non-linearly-separable task and beat the best linear classifier.

Run:  python obj1_em_pnn.py
Outputs: obj1_fig1_model.png, obj1_fig2_nonlinearity.png,
         obj1_fig3_expressivity.png, obj1_results.json
================================================================================
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec

from sim_core import (StackedMetasurface, inplane_coupling_matrix,
                      multiport_response, layer_coordinates,
                      rayleigh_sommerfeld_matrix, LAMBDA, K0, F0)

RNG = np.random.default_rng(20260706)

# dark, report-consistent style
plt.rcParams.update({
    "figure.facecolor": "#0e1117", "axes.facecolor": "#0e1117",
    "savefig.facecolor": "#0e1117", "text.color": "#e6e6e6",
    "axes.labelcolor": "#e6e6e6", "xtick.color": "#c8c8c8",
    "ytick.color": "#c8c8c8", "axes.edgecolor": "#555555",
    "axes.titlecolor": "#ffffff", "font.size": 10,
    "axes.grid": True, "grid.color": "#333333", "grid.alpha": 0.4,
})


# ============================================================================
# Trainable SIM classifier used in Study C  (vectorised over the whole batch)
# ============================================================================
class SIMClassifier:
    """SIM-PNN as a nonlinear PHYSICAL FEATURE MAP followed by a linear readout.

    Pipeline (all physical, refs [3],[5]):
      1. the 2-D input (x1,x2) is written into the first metasurface layer as a
         wavefront tilt   theta_1 = base_1 + gain*(x1*u_x + x2*u_y)
         (the DOA-style 'structural nonlinearity mapping', assumption (a)).
      2. the wave propagates through the trainable SIM  ->  receiver field y(x).
      3. square-law detection gives an intensity image  p(x) = |y(x)|^2.
      4. a LINEAR readout  logit = w . p + b  gives the class score.

    The nonlinearity is entirely physical (multilayer scattering + square-law
    detection); the readout is linear, so any accuracy a linear model cannot
    reach on the raw input proves a genuine nonlinear feature transform.

    All passes are vectorised: a whole batch of B samples is processed with a
    handful of (N x N) @ (N x B) mat-muls instead of a Python per-sample loop.
    """

    def __init__(self, sim: StackedMetasurface, enc_gain=3.0, seed=0,
                 det_k=None):
        self.sim = sim
        N, ns = sim.N, sim.n_side
        rng = np.random.default_rng(1234 + seed)
        self.a_in = np.ones(N, dtype=complex)
        xc = sim.layers_pts[0][:, 0]; yc = sim.layers_pts[0][:, 1]
        self.ux = xc / (np.max(np.abs(xc)) + 1e-12)
        self.uy = yc / (np.max(np.abs(yc)) + 1e-12)
        self.enc_gain = enc_gain
        self.theta = 0.10 * rng.standard_normal((sim.L, N))   # phase weights
        self.w = 0.01 * rng.standard_normal(N)                # linear readout
        self.b = 0.0
        self._A0 = sim.W[0] @ self.a_in                       # source -> layer0
        # limited detector array: only a central det_k x det_k block is read
        # out (a physical photodetector patch).  det_k=None -> full array.
        if det_k is None:
            self.det_mask = np.ones(N)
        else:
            yy = np.arange(ns) - (ns - 1) / 2.0
            gx, gy = np.meshgrid(yy, yy, indexing="ij")
            self.det_mask = ((np.abs(gx.ravel()) < det_k / 2.0) &
                             (np.abs(gy.ravel()) < det_k / 2.0)).astype(float)
        self.n_det = int(self.det_mask.sum())

    def _encode_batch(self, X):
        # X: (B,2) -> ENC: (N,B)
        return self.enc_gain * (self.ux[:, None] * X[:, 0][None, :]
                                + self.uy[:, None] * X[:, 1][None, :])

    # ---- vectorised forward, returns logits and a cache ---------------------
    def _forward_batch(self, X):
        sim = self.sim
        B = X.shape[0]
        ENC = self._encode_batch(X)
        A = np.repeat(self._A0[:, None], B, axis=1)           # (N,B)
        ps, us = [], []
        for l in range(sim.L):
            th = self.theta[l][:, None] + (ENC if l == 0 else 0.0)
            p = np.exp(1j * th)                               # (N,B) or (N,1)
            u = p * A
            ps.append(p); us.append(u)
            A = (sim.W[l + 1] if l < sim.L - 1 else sim.W_out) @ u
        Y = A
        PI = np.abs(Y) ** 2                                    # (N,B)
        weff = self.w * self.det_mask                          # limited detectors
        logits = weff @ PI + self.b                            # (B,)
        return logits, {"Y": Y, "PI": PI, "ps": ps, "us": us}

    def score(self, x):
        return float(self._forward_batch(np.asarray(x)[None, :])[0][0])

    def predict(self, X):
        return np.sign(self._forward_batch(np.asarray(X))[0])

    def features(self, X):
        return self._forward_batch(np.asarray(X))[1]["PI"].T   # (B,N)

    # ---- vectorised gradient of 0.5*mean((logit-t)^2) -----------------------
    def _grad_batch(self, X, T):
        sim = self.sim
        B = X.shape[0]
        logits, c = self._forward_batch(X)
        Y, PI, ps, us = c["Y"], c["PI"], c["ps"], c["us"]
        dlogit = (logits - T)                                 # (B,)
        loss = 0.5 * np.mean(dlogit ** 2)
        weff = self.w * self.det_mask
        gw = (PI @ dlogit) / B * self.det_mask                # (N,) masked
        gb = np.mean(dlogit)
        Abar = (weff[:, None] * dlogit[None, :]) * Y          # cotangent at Y (N,B)
        gtheta = np.zeros((sim.L, sim.N))
        for l in range(sim.L - 1, -1, -1):
            Wl = sim.W_out if l == sim.L - 1 else sim.W[l + 1]
            U = Wl.conj().T @ Abar                            # (N,B)
            gtheta[l] = -2.0 * np.imag(np.conj(U) * us[l]).sum(axis=1) / B
            Abar = np.conj(ps[l]) * U
        return loss, gtheta, gw, gb, logits

    def train(self, X, T, epochs=400, lr=0.03, train_phase=True):
        mt = np.zeros_like(self.theta); vt = np.zeros_like(self.theta)
        mw = np.zeros_like(self.w); vw = np.zeros_like(self.w)
        mb = 0.0; vb = 0.0
        b1, b2, eps = 0.9, 0.999, 1e-8
        hist = {"loss": [], "acc": []}
        for ep in range(1, epochs + 1):
            loss, gth, gw, gb, logits = self._grad_batch(X, T)
            if train_phase:
                mt = b1*mt + (1-b1)*gth; vt = b2*vt + (1-b2)*gth**2
                self.theta -= lr * (mt/(1-b1**ep)) / (np.sqrt(vt/(1-b2**ep)) + eps)
            mw = b1*mw + (1-b1)*gw; vw = b2*vw + (1-b2)*gw**2
            self.w -= lr * (mw/(1-b1**ep)) / (np.sqrt(vw/(1-b2**ep)) + eps)
            mb = b1*mb + (1-b1)*gb; vb = b2*vb + (1-b2)*gb**2
            self.b -= lr * (mb/(1-b1**ep)) / (np.sqrt(vb/(1-b2**ep)) + eps)
            acc = np.mean(np.sign(logits) == np.sign(T))
            hist["loss"].append(float(loss)); hist["acc"].append(float(acc))
        return hist


# ============================================================================
# Gradient check -- correctness gate for the whole study
# ============================================================================
def gradient_check():
    sim = StackedMetasurface(n_side=6, n_layers=3)
    clf = SIMClassifier(sim)
    X = np.array([[0.6, -0.4], [-0.2, 0.9], [0.1, 0.3]])
    T = np.array([1.0, -1.0, 1.0])
    _, gth, gw, gb, _ = clf._grad_batch(X, T)
    h = 1e-6
    def loss_of():
        lo, _ = clf._forward_batch(X)
        return 0.5 * np.mean((lo - T) ** 2)
    # phase-screen gradients
    coords = [(l, i) for l in range(sim.L) for i in range(sim.N)]
    RNG.shuffle(coords)
    gnum = np.zeros_like(gth)
    for (l, i) in coords[:40]:
        base = clf.theta[l, i]
        clf.theta[l, i] = base + h; lp = loss_of()
        clf.theta[l, i] = base - h; lm = loss_of()
        clf.theta[l, i] = base
        gnum[l, i] = (lp - lm) / (2*h)
    m = gnum != 0
    rel_th = np.abs(gth[m]-gnum[m])/(np.abs(gnum[m])+1e-9)
    # readout weight gradients
    gwn = np.zeros_like(gw)
    for i in RNG.permutation(sim.N)[:20]:
        base = clf.w[i]
        clf.w[i] = base + h; lp = loss_of()
        clf.w[i] = base - h; lm = loss_of()
        clf.w[i] = base
        gwn[i] = (lp - lm)/(2*h)
    mw = gwn != 0
    rel_w = np.abs(gw[mw]-gwn[mw])/(np.abs(gwn[mw])+1e-9)
    rel = np.concatenate([rel_th, rel_w])
    return float(np.max(rel)), float(np.mean(rel))


# ============================================================================
# STUDY A -- physical model & phase<->weight mapping
# ============================================================================
def study_A(results):
    sim = StackedMetasurface(n_side=8, n_layers=5)
    th0 = np.zeros((sim.L, sim.N))
    G = sim.transfer_matrix(th0)
    # reconfigurability: change phases -> different linear operator
    th1 = RNG.uniform(0, 2 * np.pi, (sim.L, sim.N))
    G1 = sim.transfer_matrix(th1)
    results["A"] = {
        "lambda_mm": LAMBDA * 1e3, "f0_GHz": F0 / 1e9, "k0": K0,
        "n_layers": sim.L, "atoms_per_layer": sim.N, "n_side": sim.n_side,
        "pitch_mm": sim.pitch * 1e3, "layer_gap_mm": sim.layer_gap * 1e3,
        "operator_norm_flat": float(np.linalg.norm(G, 2)),
        "operator_norm_rand": float(np.linalg.norm(G1, 2)),
    }
    return sim, G, G1


def plot_A(sim, G, G1):
    fig = plt.figure(figsize=(15.5, 8.2))
    fig.suptitle("Objective 1 - A : SIM-based EM-PNN Physical Model & Phase↔Weight Mapping",
                 fontsize=14, fontweight="bold")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.32,
                           height_ratios=[1.05, 1.0])

    # side view of the stack
    ax = fig.add_subplot(gs[0, 0])
    cols = plt.cm.viridis(np.linspace(0.15, 0.85, sim.L))
    for l in range(sim.L):
        z = sim.z_layers[l] * 1e3
        xs = sim.layers_pts[l][:, 0] * 1e3
        ax.scatter(np.full_like(xs, z), xs, s=8, color=cols[l], zorder=3)
        ax.axvline(z, color=cols[l], alpha=0.25, lw=8)
        ax.text(z, sim.layers_pts[l][:, 0].max() * 1e3 + 4,
                f"L{l+1}", ha="center", color=cols[l], fontsize=9)
    zr = sim.out_pts[0, 2] * 1e3
    ax.scatter(np.full(sim.n_side, zr),
               np.unique(sim.out_pts[:, 0]) * 1e3, marker="s", s=14,
               color="#f5c451", zorder=3)
    ax.text(zr, sim.out_pts[:, 0].max() * 1e3 + 4, "Rx", ha="center",
            color="#f5c451", fontsize=9)
    ax.annotate("incident\nwave x", xy=(0, 0), xytext=(-8, 0),
                color="w", fontsize=8, va="center",
                arrowprops=dict(arrowstyle="->", color="w"))
    ax.set_xlabel("z  [mm]  (propagation)"); ax.set_ylabel("x  [mm]  (aperture)")
    ax.set_title(f"SIM stack: {sim.L} layers × {sim.N} atoms")

    # Rayleigh-Sommerfeld propagation matrix |W|
    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(np.abs(sim.W[1]), cmap="viridis", aspect="equal")
    ax.set_title("|W|  inter-layer propagation\n(Rayleigh–Sommerfeld, ref [3])")
    ax.set_xlabel("source atom"); ax.set_ylabel("destination atom")
    plt.colorbar(im, ax=ax, fraction=0.046)

    # neural-network analogy text
    ax = fig.add_subplot(gs[0, 2]); ax.axis("off")
    rows = [
        ("SIM component", "Neural-network role", "#4da3ff", "#5fd35f"),
        ("meta-atom m, layer l", "neuron (m, l)", "w", "w"),
        ("phase  θ_{l,m}", "trainable weight w_{l,m}", "#ff8c69", "#ff8c69"),
        ("Φ_l = diag(e^{jθ_l})", "weight screen (diagonal)", "w", "w"),
        ("W_l  propagation", "fixed dense connection", "w", "w"),
        ("y = G(θ) x", "linear forward pass", "w", "w"),
        ("θ <- θ - η ∇L", "gradient training", "#f5c451", "#f5c451"),
    ]
    y = 0.95
    for a_, b_, ca, cb in rows:
        fw = "bold" if y > 0.9 else "normal"
        ax.text(0.02, y, a_, color=ca, fontsize=10, fontweight=fw,
                transform=ax.transAxes)
        ax.text(0.52, y, b_, color=cb, fontsize=10, fontweight=fw,
                transform=ax.transAxes)
        y -= 0.135
    ax.set_title("Phase ↔ Weight equivalence")

    # realised operator G(theta) for flat config
    ax = fig.add_subplot(gs[1, 0])
    im = ax.imshow(np.abs(G), cmap="magma", aspect="equal")
    ax.set_title("|G(θ₀)|  end-to-end operator\n(flat phases)")
    ax.set_xlabel("input port"); ax.set_ylabel("output port")
    plt.colorbar(im, ax=ax, fraction=0.046)

    # realised operator for a random config -> reconfigurability
    ax = fig.add_subplot(gs[1, 1])
    im = ax.imshow(np.abs(G1), cmap="magma", aspect="equal")
    ax.set_title("|G(θ_rand)|  reconfigured operator\n(same hardware, new weights)")
    ax.set_xlabel("input port"); ax.set_ylabel("output port")
    plt.colorbar(im, ax=ax, fraction=0.046)

    # linearity-in-x check (fixed theta => exactly linear)
    ax = fig.add_subplot(gs[1, 2])
    th = RNG.uniform(0, 2 * np.pi, (sim.L, sim.N))
    x1 = RNG.standard_normal(sim.N) + 1j * RNG.standard_normal(sim.N)
    x2 = RNG.standard_normal(sim.N) + 1j * RNG.standard_normal(sim.N)
    a, b = 0.7 + 0.3j, -1.1 + 0.4j
    lhs = sim.forward(a * x1 + b * x2, th)
    rhs = a * sim.forward(x1, th) + b * sim.forward(x2, th)
    err = np.linalg.norm(lhs - rhs) / np.linalg.norm(lhs)
    ax.scatter(rhs.real, lhs.real, s=10, color="#4da3ff", label="Re")
    ax.scatter(rhs.imag, lhs.imag, s=10, color="#ff8c69", label="Im")
    lim = np.abs(np.concatenate([rhs.real, rhs.imag])).max() * 1.1
    ax.plot([-lim, lim], [-lim, lim], "--", color="w", lw=1)
    ax.set_xlabel("a·f(x₁)+b·f(x₂)"); ax.set_ylabel("f(a x₁ + b x₂)")
    ax.set_title(f"Fixed θ ⇒ linear in x\n(superposition error = {err:.1e})")
    ax.legend(fontsize=8, facecolor="#1a1d24")
    fig.savefig("obj1_fig1_model.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return err


# ============================================================================
# STUDY B -- structural nonlinearity from mutual coupling  (refs [4],[5])
# ============================================================================
# The single reflective SIM layer is a multiport network of tunable loads.
# Without coupling (C=0) the reflected FIELD is a single-bounce map,
#   a = Gamma b_inc,   linear in the phasors  v_n = exp(j*theta_n).
# With coupling the response is  a = (I - Gamma C)^-1 Gamma b_inc, whose Neumann
# series  sum_k (Gamma C)^k  produces higher-order phasor products
# (double, triple ... bounces)  ->  a genuinely NONLINEAR function of the
# configuration theta.  We quantify the nonlinearity as the fraction of the
# response energy that NO single-bounce (linear-in-phasor) model can reproduce.

def _coupled_probe_field(TH, C, b, probe):
    return np.array([multiport_response(th, C, b)[0][probe] for th in TH])

def _residual_nmse(target, F):
    w, *_ = np.linalg.lstsq(F, target, rcond=None)
    r = target - F @ w
    return float(np.linalg.norm(r)**2 / (np.linalg.norm(target - target.mean())**2 + 1e-18)), w

def study_B(results):
    n_side = 6
    pts = layer_coordinates(n_side, LAMBDA / 2.0, 0.0)
    N = pts.shape[0]
    probe = N // 2
    b_inc = np.ones(N, dtype=complex)
    rho_op = 0.55
    C = inplane_coupling_matrix(pts, rho_target=rho_op)
    rhoC = float(np.max(np.abs(np.linalg.eigvals(C))))

    # ---- map-level nonlinearity over the FULL configuration space -----------
    M = 2200
    TH = RNG.uniform(0, 2 * np.pi, (M, N))
    tgt = _coupled_probe_field(TH, C, b_inc, probe)
    V = np.exp(1j * TH)
    F1 = np.column_stack([np.ones(M), V])                    # single-bounce basis
    nmse1_op, w1 = _residual_nmse(tgt, F1)
    pred1 = F1 @ w1

    # ---- residual vs coupling strength + double-bounce mechanism proof ------
    rhos = np.linspace(0.0, 0.9, 13)
    pairs = [(a, c) for a in range(N) for c in range(a + 1, N)]
    nmse1_arr, nmse2_arr = [], []
    for rt in rhos:
        Cr = (inplane_coupling_matrix(pts, rho_target=rt) if rt > 1e-6
              else np.zeros((N, N), complex))
        t = _coupled_probe_field(TH, Cr, b_inc, probe)
        n1, _ = _residual_nmse(t, F1)
        P2 = np.column_stack([np.exp(1j * (TH[:, a] + TH[:, c])) for a, c in pairs])
        F2 = np.column_stack([F1, P2])                       # + double-bounce
        n2, _ = _residual_nmse(t, F2)
        nmse1_arr.append(n1); nmse2_arr.append(n2)
    nmse1_arr = np.array(nmse1_arr); nmse2_arr = np.array(nmse2_arr)

    # ---- illustrative 1-D sweep along a random direction of ALL atoms -------
    tsw = np.linspace(0, 2 * np.pi, 400)
    d_dir = RNG.uniform(0, 2 * np.pi, N)
    base = RNG.uniform(0, 2 * np.pi, N)
    P_c, P_nc = [], []
    for t in tsw:
        theta = base + t * d_dir / (2 * np.pi) * 6.0
        a, a_lin = multiport_response(theta, C, b_inc)
        P_c.append(np.abs(a[probe])**2)      # coupled: varies
        P_nc.append(np.abs(a_lin[probe])**2) # single-bounce: phase-independent power
    P_c = np.array(P_c); P_nc = np.array(P_nc)

    # ---- 2-D landscape over two control phases (coupled vs no coupling) -----
    g = np.linspace(0, 2 * np.pi, 90)
    Zc = np.zeros((g.size, g.size)); Zl = np.zeros_like(Zc)
    b2 = RNG.uniform(0, 2 * np.pi, N)
    for i, t1 in enumerate(g):
        for j, t2 in enumerate(g):
            theta = b2.copy(); theta[0] = t1; theta[1] = t2
            a, a_lin = multiport_response(theta, C, b_inc)
            # total received power over all ports (a meaningful readout)
            Zc[i, j] = np.sum(np.abs(a)**2)
            Zl[i, j] = np.sum(np.abs(a_lin)**2)

    results["B"] = {
        "n_atoms": N, "spectral_radius_C": rhoC, "rho_operating": rho_op,
        "single_bounce_residual_pct": 100 * nmse1_op,
        "double_bounce_residual_pct": 100 * float(nmse2_arr[
            int(np.argmin(np.abs(rhos - rho_op)))]),
        "residual_at_rho09_pct": 100 * float(nmse1_arr[-1]),
        "residual_at_C0_pct": 100 * float(nmse1_arr[0]),
    }
    return dict(tgt=tgt, pred1=pred1, nmse1_op=nmse1_op, rhoC=rhoC,
                rhos=rhos, nmse1=nmse1_arr, nmse2=nmse2_arr, rho_op=rho_op,
                tsw=tsw, P_c=P_c, P_nc=P_nc, g=g, Zc=Zc, Zl=Zl)


def plot_B(d):
    fig = plt.figure(figsize=(15.5, 8.6))
    fig.suptitle("Objective 1 - B : Structural Nonlinearity from Multiport Mutual Coupling  "
                 "( a = (I − ΓC)⁻¹ Γ b,   S_total = S_iso(I − C S_iso)⁻¹,  refs [4],[5])",
                 fontsize=13, fontweight="bold")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.33)

    deg = np.degrees(d["tsw"])
    # 1-D sweep: coupled power varies, single-bounce power is phase-independent
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(deg, d["P_c"], color="#ff6b6b", lw=2.2, label="coupled multiport")
    ax.plot(deg, d["P_nc"], color="#7ee081", lw=2.2,
            label="single-bounce (C=0)")
    ax.set_xlim(0, 360)
    ax.set_xlabel("sweep along a random phase direction [°]")
    ax.set_ylabel("detector power |a|²")
    ax.set_title("Tuning phases modulates the output\nONLY through coupling")
    ax.legend(fontsize=8, facecolor="#1a1d24", loc="best")

    # headline: residual vs coupling strength (1st vs +2nd order)
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(d["rhos"], 100 * d["nmse1"], "-o", color="#ff8c69", ms=4,
            label="unexplained by single-bounce")
    ax.plot(d["rhos"], 100 * d["nmse2"], "-s", color="#4da3ff", ms=4,
            label="unexplained by +double-bounce")
    ax.axvline(d["rho_op"], color="#f5c451", ls="--", lw=1,
               label=f"operating ρ={d['rho_op']}")
    ax.set_xlabel("coupling spectral radius ρ(C)")
    ax.set_ylabel("residual NMSE [%]")
    ax.set_title("Nonlinearity = energy no LINEAR\nmodel can reproduce")
    ax.legend(fontsize=7.5, facecolor="#1a1d24", loc="upper left")

    # scatter: best single-bounce prediction vs actual coupled field
    ax = fig.add_subplot(gs[0, 2])
    ax.scatter(d["pred1"].real, d["tgt"].real, s=5, alpha=0.35,
               color="#4da3ff", label="Re")
    ax.scatter(d["pred1"].imag, d["tgt"].imag, s=5, alpha=0.35,
               color="#ff8c69", label="Im")
    lim = np.abs(np.concatenate([d["tgt"].real, d["tgt"].imag])).max() * 1.1
    ax.plot([-lim, lim], [-lim, lim], "--", color="w", lw=1)
    ax.set_xlabel("best single-bounce prediction")
    ax.set_ylabel("actual coupled field")
    ax.set_title(f"Off-diagonal spread = nonlinearity\n(residual {100*d['nmse1_op']:.0f}% at ρ={d['rho_op']})")
    ax.legend(fontsize=8, facecolor="#1a1d24")

    # 2-D landscape coupled
    ax = fig.add_subplot(gs[1, 0])
    im = ax.imshow(d["Zc"], origin="lower", extent=[0, 360, 0, 360],
                   cmap="inferno", aspect="auto")
    ax.set_xlabel("θ₁ [°]"); ax.set_ylabel("θ₂ [°]")
    ax.set_title("Coupled total power P(θ₁,θ₂)\nrich, non-separable")
    plt.colorbar(im, ax=ax, fraction=0.046)

    # 2-D landscape no coupling
    ax = fig.add_subplot(gs[1, 1])
    im = ax.imshow(d["Zl"], origin="lower", extent=[0, 360, 0, 360],
                   cmap="inferno", aspect="auto")
    ax.set_xlabel("θ₁ [°]"); ax.set_ylabel("θ₂ [°]")
    ax.set_title("No-coupling total power\n(flat: energy-conserving)")
    plt.colorbar(im, ax=ax, fraction=0.046)

    # summary text
    ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
    txt = (
        f"KEY RESULT\n"
        f"  spectral radius ρ(C) = {d['rhoC']:.2f}   (<1 ⇒\n"
        f"     Neumann series converges)\n\n"
        f"  single-bounce residual = {100*d['nmse1_op']:.0f}%\n"
        f"     of the response energy CANNOT be\n"
        f"     written as any linear-in-phasor\n"
        f"     (cascade) model  →  structural\n"
        f"     nonlinearity.\n\n"
        f"MECHANISM (proof)\n"
        f"  • C = 0  →  residual = 0%  (exactly\n"
        f"     linear, single bounce).\n"
        f"  • Adding double-bounce features\n"
        f"     e^(j(t_a+t_b)) collapses the residual\n"
        f"     →  the nonlinearity is created by\n"
        f"     MULTIPLE REFLECTIONS in (I−ΓC)⁻¹.\n\n"
        f"  A physically LINEAR medium computes a\n"
        f"  NONLINEAR function of its configuration."
    )
    ax.text(0.0, 0.99, txt, va="top", ha="left", fontsize=9,
            family="monospace", color="#e6e6e6", transform=ax.transAxes)
    fig.savefig("obj1_fig2_nonlinearity.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# STUDY C -- nonlinear expressivity via training
# ============================================================================
def make_dataset(n=400):
    """Two interleaved spirals -- a strongly non-linear task.  A single
    square-law feature (r^2) is NOT enough to separate them, so this task
    genuinely exercises the depth of the SIM feature map (unlike concentric
    rings, which any quadratic detector solves)."""
    X, T = [], []
    m = n // 2
    for k in range(2):                          # two arms, labels +/-1
        lbl = 1.0 if k == 0 else -1.0
        t = np.sqrt(RNG.uniform(0.04, 1.0, m)) * 2.6 * np.pi   # radius param
        r = 0.18 + 0.42 * t / (2.6 * np.pi) * 3.0
        ang = t + k * np.pi
        xx = r * np.cos(ang) + 0.045 * RNG.standard_normal(m)
        yy = r * np.sin(ang) + 0.045 * RNG.standard_normal(m)
        for a_, b_ in zip(xx, yy):
            X.append([a_, b_]); T.append(lbl)
    idx = RNG.permutation(len(X))
    return np.array(X)[idx], np.array(T)[idx]


def linear_baseline(X, T):
    """Best linear classifier (least squares on raw features) accuracy."""
    A = np.column_stack([np.ones(len(X)), X])
    w, *_ = np.linalg.lstsq(A, T, rcond=None)
    pred = np.sign(A @ w)
    return float(np.mean(pred == np.sign(T))), w


def study_C(results):
    Xtr, Ttr = make_dataset(400)
    Xte, Tte = make_dataset(300)
    sim = StackedMetasurface(n_side=8, n_layers=5)

    # realistic compact receiver: only a central 2x2 detector patch is read out
    DET_K = 2
    # (i) fully trained SIM-PNN (physical feature map + linear readout)
    clf = SIMClassifier(sim, enc_gain=3.0, seed=1, det_k=DET_K)
    hist = clf.train(Xtr, Ttr, epochs=800, lr=0.03, train_phase=True)

    # (ii) UNTRAINED SIM (random phases) + trained linear readout only
    clf_rand = SIMClassifier(sim, enc_gain=3.0, seed=99, det_k=DET_K)
    clf_rand.theta = RNG.uniform(-np.pi, np.pi, (sim.L, sim.N))
    hist_r = clf_rand.train(Xtr, Ttr, epochs=800, lr=0.03, train_phase=False)

    def acc(model, X, T):
        return float(np.mean(model.predict(X) == np.sign(T)))
    tr_acc, te_acc = acc(clf, Xtr, Ttr), acc(clf, Xte, Tte)
    rand_acc = acc(clf_rand, Xte, Tte)
    lin_acc, _ = linear_baseline(Xtr, Ttr)

    # decision surface of the trained model (vectorised over the grid)
    gv = np.linspace(-1.6, 1.6, 120)
    GX, GY = np.meshgrid(gv, gv)
    grid = np.column_stack([GX.ravel(), GY.ravel()])
    S = (clf._forward_batch(grid)[0]).reshape(GX.shape)

    results["C"] = {
        "task": "two interleaved spirals (strongly non-linear)",
        "readout": f"linear on {clf.n_det} central detectors of |y|^2 (square-law)",
        "detectors": clf.n_det,
        "train_samples": len(Xtr), "test_samples": len(Xte),
        "sim_train_acc": tr_acc, "sim_test_acc": te_acc,
        "sim_untrained_features_acc": rand_acc,
        "linear_baseline_acc": lin_acc,
        "final_loss": hist["loss"][-1],
        "trainable_phase_weights": int(sim.L * sim.N),
    }
    return dict(hist=hist, GX=GX, GY=GY, S=S, Xte=Xte, Tte=Tte,
                tr_acc=tr_acc, te_acc=te_acc, rand_acc=rand_acc,
                lin_acc=lin_acc, clf=clf)


def plot_C(d):
    fig = plt.figure(figsize=(15.5, 5.6))
    fig.suptitle("Objective 1 - C : Nonlinear Expressivity through the Physical Structure",
                 fontsize=13.5, fontweight="bold", y=1.0)
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.32, top=0.80)

    # training curves
    ax = fig.add_subplot(gs[0, 0])
    ep = np.arange(1, len(d["hist"]["loss"]) + 1)
    ax.plot(ep, d["hist"]["loss"], color="#4da3ff", lw=2)
    ax.set_xlabel("training epoch"); ax.set_ylabel("MSE loss", color="#4da3ff")
    ax.set_yscale("log")
    ax2 = ax.twinx(); ax2.grid(False)
    ax2.plot(ep, 100 * np.array(d["hist"]["acc"]), color="#7ee081", lw=2)
    ax2.set_ylabel("train accuracy [%]", color="#7ee081")
    ax.set_title("Gradient training converges\n(exact Wirtinger backprop)")

    # decision surface + test points
    ax = fig.add_subplot(gs[0, 1])
    im = ax.contourf(d["GX"], d["GY"], d["S"], levels=30, cmap="RdBu_r")
    ax.contour(d["GX"], d["GY"], d["S"], levels=[0], colors="k", linewidths=1.5)
    pos = d["Tte"] > 0
    ax.scatter(d["Xte"][pos, 0], d["Xte"][pos, 1], s=10, c="#ffd166",
               edgecolors="k", linewidths=0.3, label="class +1 (arm A)")
    ax.scatter(d["Xte"][~pos, 0], d["Xte"][~pos, 1], s=10, c="#06d6a0",
               edgecolors="k", linewidths=0.3, label="class −1 (arm B)")
    ax.set_xlabel("x₁"); ax.set_ylabel("x₂")
    ax.set_title("Learned spiral decision surface\nlogit(x) = w·|y(x)|² + b")
    ax.legend(fontsize=8, facecolor="#1a1d24", loc="upper right")
    plt.colorbar(im, ax=ax, fraction=0.046)

    # accuracy comparison
    ax = fig.add_subplot(gs[0, 2])
    names = ["Linear on\nraw input", "Random SIM\n+ linear\nreadout",
             "Trained\nSIM-PNN\n(train)", "Trained\nSIM-PNN\n(test)"]
    vals = [100 * d["lin_acc"], 100 * d["rand_acc"],
            100 * d["tr_acc"], 100 * d["te_acc"]]
    cols = ["#8899aa", "#c792ea", "#4da3ff", "#7ee081"]
    bars = ax.bar(names, vals, color=cols)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%",
                ha="center", color="w", fontsize=10, fontweight="bold")
    ax.axhline(50, color="#ff6b6b", ls=":", lw=1, label="chance")
    ax.set_ylim(0, 108); ax.set_ylabel("classification accuracy [%]")
    ax.set_title(f"Only the TRAINED physical\nnetwork solves it ({d['clf'].n_det} detectors)")
    ax.legend(fontsize=8, facecolor="#1a1d24", loc="lower left")
    fig.savefig("obj1_fig3_expressivity.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


# ============================================================================
def main():
    results = {"meta": {"objective": 1, "seed": 20260706,
                        "f0_GHz": F0 / 1e9, "lambda_mm": LAMBDA * 1e3}}

    print("=" * 68)
    print("OBJECTIVE 1  --  SIM-based EM-PNN")
    print("=" * 68)

    print("\n[gate] gradient check (backprop vs finite differences) ...")
    gmax, gmean = gradient_check()
    results["gradient_check"] = {"max_rel_err": gmax, "mean_rel_err": gmean}
    print(f"       max rel err = {gmax:.2e}   mean = {gmean:.2e}   "
          f"{'PASS' if gmax < 1e-4 else 'FAIL'}")

    print("\n[A] physical model & phase<->weight mapping ...")
    sim, G, G1 = study_A(results)
    lin_err = plot_A(sim, G, G1)
    results["A"]["superposition_error"] = float(lin_err)
    print(f"    lambda={results['A']['lambda_mm']:.2f} mm, "
          f"{sim.L} layers x {sim.N} atoms; "
          f"superposition error (fixed theta) = {lin_err:.1e}")

    print("\n[B] structural nonlinearity (multiport coupling) ...")
    dB = study_B(results)
    plot_B(dB)
    print(f"    spectral radius rho(C)      = {results['B']['spectral_radius_C']:.2f}")
    print(f"    C=0 single-bounce residual  = {results['B']['residual_at_C0_pct']:.1f}%  (exactly linear)")
    print(f"    single-bounce residual @op  = {results['B']['single_bounce_residual_pct']:.0f}%  (structural nonlinearity)")
    print(f"    +double-bounce residual @op = {results['B']['double_bounce_residual_pct']:.1f}%  (multiple-reflection origin)")

    print("\n[C] nonlinear expressivity via training ...")
    dC = study_C(results)
    plot_C(dC)
    print(f"    linear on raw input      = {100*results['C']['linear_baseline_acc']:.1f}%")
    print(f"    linear on random SIM feat= {100*results['C']['sim_untrained_features_acc']:.1f}%")
    print(f"    SIM-PNN train acc        = {100*results['C']['sim_train_acc']:.1f}%")
    print(f"    SIM-PNN test  acc        = {100*results['C']['sim_test_acc']:.1f}%")

    with open("obj1_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved: obj1_fig1_model.png, obj1_fig2_nonlinearity.png,")
    print("       obj1_fig3_expressivity.png, obj1_results.json")


if __name__ == "__main__":
    main()
