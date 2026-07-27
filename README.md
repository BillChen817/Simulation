# Electromagnetic Information Processing Using Physical Neural Networks — Simulation

A fully reproducible simulation study of **stacked intelligent metasurfaces (SIMs)** used as
**physical neural networks (PNNs)** for wave-domain electromagnetic information processing.
A programmable multilayer metasurface performs computation *as the wave propagates through it* —
the meta-atom phase responses **are** the network weights — enabling nonlinear feature maps,
optical-speed linear transforms (2D-DFT), and near-zero-power direction-of-arrival (DOA)
estimation.

- **Project:** *Electromagnetic information processing using physical neural networks*
- **Author:** Zhaoyang Chen (K25071498)
- **Supervisor:** Prof. Marco Di Renzo
- **Operating point:** f₀ = 28 GHz (6G FR2), λ = 10.71 mm, k₀ = 586.8 rad/m

All physics is implemented from first principles (Rayleigh–Sommerfeld diffraction, S-parameter
multiport theory) with NumPy/SciPy. Every study is seeded, and every gradient is validated
against finite differences before any result is produced.

---

## Repository structure

```
.
├── Obejctive 1/        # EM-PNN model, structural nonlinearity, expressivity
├── Objective 2/        # 2D-DFT realization & S-parameter multiport consistency
├── Objective 3/        # 2D-DOA estimation: accuracy, resolution, latency/energy
├── obj1_results.json   # top-level copies of the per-objective numerical results
├── obj2_results.json
└── obj3_results.json
```

> Note: the first folder is named `Obejctive 1` (kept exactly as in the original working
> directory). Each objective folder contains its own `sim_core.py` physical layer, the study
> script, the generated figures (`.png`), a per-objective results JSON, and a detailed
> `OBJECTIVE*_REPORT.md`.

---

## Objective 1 — EM-PNN model, structural nonlinearity & expressivity

*Formulate an EM-PNN in which meta-atom phase responses map directly to network weights, so that
nonlinear expressivity is achieved through the physical structure.*

- **Physical model (Study A).** The SIM is a cascade of fixed Rayleigh–Sommerfeld propagation
  matrices and programmable diagonal phase screens `Φ_l = diag(e^{jθ_l})`. For a fixed
  configuration the medium is exactly linear in the input (superposition error **5.4 × 10⁻¹⁶**),
  while changing θ reprograms the realised operator `G(θ)` — reconfiguring the weights on the
  same hardware.
- **Structural nonlinearity (Study B).** Multiport mutual coupling
  `a = (I − ΓC)⁻¹ Γ b_inc` injects multiple reflections. With coupling at the operating point
  (ρ(C) = 0.55), **12 %** of the response energy is unreachable by any model linear in the
  phasors; adding double-bounce terms collapses this to **0.9 %**, proving the nonlinearity
  originates from multiple reflections rather than any nonlinear material.
- **Expressivity (Study C).** Trained as a nonlinear physical feature map with square-law
  detection and a linear readout on a compact 2×2 detector patch, the SIM-PNN separates two
  interleaved spirals at **100 % train/test accuracy**, versus **62.5 %** for the best linear
  classifier and **66.7 %** for a random (untrained) SIM. Phases are trained by exact Wirtinger
  backpropagation (validated to ≈ 2 × 10⁻⁶).

Run: `python "Obejctive 1/obj1_em_pnn.py"`

---

## Objective 2 — 2D-DFT realization & S-parameter multiport consistency

*Evaluate the platform with S-parameter multiport network theory and demonstrate realization of
the two-dimensional Discrete Fourier Transform.*

- **2D-DFT (Study D).** An overcomplete SIM (4×4 = 16 I/O ports, 8×8 = 64 atoms/layer) is
  trained to match the unitary 2D-DFT. NMSE falls to **−293 dB** (float64 precision) beyond
  L ≈ 10 layers. Feeding each DFT plane-wave peaks on the correct angular bin — **100 %** of
  bins correct, mean sidelobe ≈ **−120 dB** — the exact front end reused in Objective 3.
- **Multiport consistency (Study E).** Writing the whole stack as one multiport network
  `G(θ) = G_ra (I − Γ G_aa)⁻¹ Γ G_as`, phases designed on the idealised (κ = 0) model
  **collapse** when the hardware actually has mutual coupling (DFT lost, e.g. −4.8 dB at
  κ = 0.1), but **re-optimising under the S-parameter multiport model fully restores** the DFT
  (down to −160 dB) even as the spectral radius approaches the stability limit.

Run: `python "Objective 2/obj2_dft.py"`

---

## Objective 3 — 2D-DOA estimation: accuracy, resolution & latency/energy

*Convert spatial wave information into angular-energy patterns for DOA estimation with
nanosecond latency and very low computational power.*

- **Precision (Study F).** On an 8×8 planar array, the wave-domain SIM-DFT estimator **reaches
  the Cramér–Rao Bound** for a single source across −10 to 30 dB SNR — as accurate as digital
  MUSIC/ESPRIT.
- **Resolution (Study G).** Honest trade-off: the passive DFT beamformer is beamwidth-limited
  (resolves at Δu ≈ 0.25), whereas MUSIC super-resolves down to Δu ≈ 0.06 at a large compute
  cost.
- **Latency & energy (Study H).** The SIM computes the transform at the speed of light:
  **≈ 0.39 ns** latency and **≈ 1 pJ** (passive) per estimate, versus microseconds–milliseconds
  and µJ–mJ for digital baselines — roughly **10⁵–10⁷× faster** and **6–9 orders of magnitude**
  lower energy.

Run: `python "Objective 3/doa_core.py"` (self-test), then `python "Objective 3/obj3_doa.py"`

---

## Reproducing the results

Each script is self-contained and writes its figures and a results JSON alongside itself.

```bash
# requires: python 3, numpy, scipy, matplotlib
python "Obejctive 1/obj1_em_pnn.py"     # Studies A, B, C
python "Objective 2/obj2_dft.py"        # Studies D, E
python "Objective 3/doa_core.py"        # estimator self-test
python "Objective 3/obj3_doa.py"        # Studies F, G, H
```

Runs are seeded for reproducibility, and analytic gradients are checked against finite
differences at startup, so a successful run reproduces the reported numbers exactly.

---

## Reading list

- **[3] An et al. (2024)** — Rayleigh–Sommerfeld SIM forward model; overcomplete SIM realizing
  the 2D-DFT / angular spectrum.
- **[4] Abrardo, Toccafondi & Di Renzo (2024)** — S-parameter multiport `(I − C·S)⁻¹` coupling
  model.
- **[5] Wanjura & Marquardt (2024)** — structural nonlinearity from multiple-reflection
  expressivity.
- **MUSIC / ESPRIT / CRB** — classical array-processing baselines (Schmidt 1986; Roy & Kailath
  1989; Stoica & Nehorai 1989), implemented from their textbook definitions.

See each `OBJECTIVE*_REPORT.md` for the full derivations, tables, and figure-by-figure
discussion.
