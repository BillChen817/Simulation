# Objective 1 — SIM-based EM-PNN: Model, Structural Nonlinearity & Expressivity

**Project:** *Electromagnetic information processing using physical neural networks*
**Author:** Zhaoyang Chen (K25071498) — Supervisor: Prof. Marco Di Renzo
**Operating point:** f₀ = 28 GHz (6G FR2), λ = 10.71 mm, k₀ = 586.8 rad/m

> **Objective 1 (from the proposal):** *Formulate an EM-PNN model in which the phase
> responses of the meta-atoms are directly associated with the network weights, so that
> nonlinear expressivity can be achieved through the physical structure.*

This objective is delivered in three studies, all fully reproducible with `python obj1_em_pnn.py`
(NumPy only, fixed seed `20260706`). Every claim is backed by a hard number, and the whole
pipeline is gated by an analytic-vs-numerical gradient check.

---

## Files

| File | Content |
|------|---------|
| `sim_core.py` | Physical layer: Rayleigh–Sommerfeld propagation, SIM cascade, multiport coupling |
| `obj1_em_pnn.py` | The three Objective-1 studies + figures + `obj1_results.json` |
| `obj1_fig1_model.png` | Study A — physical model & phase↔weight mapping |
| `obj1_fig2_nonlinearity.png` | Study B — structural nonlinearity from mutual coupling |
| `obj1_fig3_expressivity.png` | Study C — nonlinear expressivity via training |
| `obj1_results.json` | All numerical results |

---

## Study A — Physical model & the phase ↔ weight mapping

The SIM is modelled as a cascade of fixed free-space propagation matrices and programmable
diagonal phase screens:

```
y = W_out · Φ_L · W_L · … · Φ_1 · W_1 · x ,     Φ_l = diag(e^{jθ_l})
```

* **W_l** — inter-layer propagation, computed from the **Rayleigh–Sommerfeld** diffraction
  coefficient exactly as in An *et al.* (ref [3]):
  `w = (A cosχ / r)(1/(2πr) − j/λ) e^{jk r}`.
* **Φ_l** — the programmable meta-atom phases; these **are** the trainable weights.

**Geometry:** L = 5 layers × 8×8 = 64 atoms, pitch = λ/2 = 5.35 mm, inter-layer gap = λ.

**Key checks:**
* For a *fixed* configuration the SIM is exactly a linear operator `G(θ)` (its "weight matrix").
  A superposition test gives error **5.4 × 10⁻¹⁶** — i.e. the medium is *physically linear in x*,
  numerically exact to machine precision.
* Changing θ reconfigures `G(θ)` on the *same* hardware — the physical realisation of
  re-programming the network weights.

*(Figure `obj1_fig1_model.png`: stack geometry, |W| propagation matrix, phase↔weight table,
realised operators G(θ₀) vs G(θ_rand), and the superposition test.)*

---

## Study B — Structural nonlinearity from multiport mutual coupling  *(the novelty)*

A single reflective SIM layer is a **multiport network of tunable loads**. Following the
S-parameter multiport theory of Abrardo–Toccafondi–Di Renzo (ref [4]) and the structural-
nonlinearity idea of Wanjura–Marquardt (ref [5]), the self-consistent scattered field is

```
a = Γ(b_inc + C a)  ⟹  a = (I − Γ C)^{-1} Γ b_inc ,   Γ = diag(e^{jθ})
```

which is exactly the proposal's `S_total = S_iso (I − C S_iso)^{-1}` law. **C** is the in-plane
mutual-coupling matrix (free-space Green's function between atoms), scaled so the spectral
radius ρ(C) = **0.55 < 1**, guaranteeing the multiple-reflection (Neumann) series converges.

**How nonlinearity is measured (map level, not a single atom).**
Over random configurations θ we ask: *what fraction of the coupled response energy CANNOT be
reproduced by any model that is linear in the phasors `e^{jθ_n}` (the single-bounce / cascade
model)?* This residual NMSE is the structural-nonlinearity metric.

| Coupling | Single-bounce residual | + double-bounce residual |
|---|---|---|
| ρ(C) = 0 (no coupling) | **0.0 %** (exactly linear) | 0.0 % |
| ρ(C) = 0.55 (operating) | **12 %** | **0.9 %** |
| ρ(C) = 0.90 | ~32 % | ~8 % |

**Interpretation — this is the physics of the whole project:**
* With **C = 0** the response is exactly a single-bounce phase screen → strictly linear in the
  phasors (0 % residual). Tuning phases cannot even change the per-port reflected power.
* With coupling, `(I − ΓC)^{-1}` injects **multiple reflections**; the response becomes a
  genuinely **nonlinear** function of the configuration θ (12 % of the energy is unreachable by
  any linear model).
* Adding **double-bounce** features `e^{j(θ_a+θ_b)}` collapses the residual (12 % → 0.9 %),
  *proving the nonlinearity originates from multiple reflections* — not from any nonlinear
  material. A physically **linear** medium computes a **nonlinear** function of its configuration.

*(Figure `obj1_fig2_nonlinearity.png`.)*

---

## Study C — Nonlinear expressivity via training

We turn the SIM into a **nonlinear physical feature map** and prove it can learn a task no
linear model can solve:

1. The 2-D input (x₁,x₂) is written into the first metasurface layer as a **wavefront tilt**
   `θ₁ = base₁ + gain·(x₁·uₓ + x₂·u_y)` — the DOA-style *structural-nonlinearity mapping*
   (assumption (a) of the proposal / ref [5]).
2. The wave propagates through the trainable SIM → receiver field `y(x)`.
3. **Square-law detection** gives the intensity image `p(x) = |y(x)|²`.
4. A **linear** readout on a realistic **compact 2×2 (4-detector) patch** — `logit = w·p + b` —
   outputs the class score.

All nonlinearity is physical (multilayer scattering + square-law detection); the readout is
linear. The phases (and readout) are trained by **exact Wirtinger back-propagation**
(validated against finite differences: max relative error ≈ **2 × 10⁻⁶**), in a **vectorised**
batch pass (≈ 800 epochs in a few seconds).

**Task:** two **interleaved spirals** — a strongly non-linear boundary that a single square-law
feature cannot separate, so the task genuinely exercises the depth of the SIM feature map.

| Model | Accuracy |
|---|---|
| Best **linear** classifier on raw (x₁,x₂) | **62.5 %** (fails) |
| Linear readout on **random** SIM features (4 detectors) | **66.7 %** (fails) |
| **Trained SIM-PNN — train** | **100 %** |
| **Trained SIM-PNN — test** | **100 %** |

With only 4 detectors, neither a linear model on the raw input **nor an untrained SIM** can
separate the spirals — but **gradient-training the metasurface phases routes the discriminative
energy into those detectors** and reaches 100 %. The learned decision boundary traces both
spiral arms. This is the operational proof that **nonlinear expressivity is achieved through
the physical structure, and that the structure is trainable** (the trainability Objective 3
later exploits for DOA).

*(Secondary finding: with the **full** 64-detector array even a random SIM already reaches
100 % — the physical stack behaves as an expressive nonlinear **reservoir**. Restricting to a
compact detector patch is what makes training essential.)*

*(Figure `obj1_fig3_expressivity.png`: training convergence, learned ring decision surface,
accuracy comparison.)*

---

## Reference to the reading list

* **[3] An et al. (2024)** — Rayleigh–Sommerfeld SIM forward model, phase-as-weight mapping (Studies A, C).
* **[4] Abrardo, Toccafondi, Di Renzo (2024)** — S-parameter multiport `(I − C S_iso)^{-1}` coupling (Study B).
* **[5] Wanjura & Marquardt (2024)** — structural nonlinearity / input-encoded configuration (Studies B, C).

*No external references were required for Objective 1; all physics is taken from the reading
list above. Any additional sources used later will be flagged explicitly.*

## How to reproduce

```bash
python obj1_em_pnn.py      # ~a few minutes; writes 3 figures + obj1_results.json
```
