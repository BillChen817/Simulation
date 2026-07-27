# Objective 2 — 2D-DFT realization & S-parameter Multiport Consistency

**Project:** *Electromagnetic information processing using physical neural networks*
**Author:** Zhaoyang Chen (K25071498) — Supervisor: Prof. Marco Di Renzo
**Operating point:** f₀ = 28 GHz, λ = 10.71 mm

> **Objective 2 (from the proposal):** *Evaluate the wave-domain computing platform using
> S-parameter multiport network theory, and demonstrate its ability to realize two-dimensional
> Discrete Fourier Transform (2D-DFT) operations.*

Reproducible with `python obj2_dft.py` (NumPy + SciPy only, fixed seed). Both gradients
(cascade backprop and the multiport adjoint) are validated against finite differences before
any result is produced.

---

## Files

| File | Content |
|------|---------|
| `sim_core.py` | shared physical layer (copied from Objective 1) |
| `obj2_dft.py` | Studies D & E + figures + `obj2_results.json` |
| `obj2_fig1_dft.png` | Study D — SIM realizes the 2D-DFT |
| `obj2_fig2_multiport.png` | Study E — S-parameter multiport consistency |
| `obj2_results.json` | all numerical results |

---

## Why the earlier attempt failed, and the fix

The previous attempt tried to fit the 2D-DFT with a **square** phase-only SIM (as many I/O
ports as meta-atoms). A phase-only cascade of that size simply has too few degrees of freedom
to represent an arbitrary unitary, so it stalled at **≈ +0.6 dB / 107 % error** — no better
than outputting nothing.

The fix is the standard An-et-al. construction (ref [3]): an **overcomplete** SIM with only a
few I/O ports (4×4 = 16) but **many meta-atoms per layer** (8×8 = 64) and enough depth. The
extra spatial degrees of freedom let the phase-only stack synthesise the DFT to arbitrary
accuracy.

---

## Study D — the SIM realizes the 2D-DFT

The end-to-end transfer `G(θ) = T_out Φ_{L-1} T_{L-1} … Φ_0 T_0` (Rayleigh–Sommerfeld
propagation + programmable phases) is trained to match the unitary 2D-DFT matrix
`F = F₁ ⊗ F₁`. Metric: `NMSE = min_c ‖cG − F‖² / ‖F‖²`.

- **NMSE vs depth** (16-port / 64-atom SIM), best of 2 random inits per depth:

  | Layers L | 4 | 6 | 8 | 10 | 12 |
  |---|---|---|---|---|---|
  | 2D-DFT NMSE | −9.9 dB | −17.2 dB | −44.6 dB | **−293 dB** | **−293 dB** |

  Beyond L≈10 the overcomplete SIM realizes the DFT to **numerical (float64) precision** — the
  exact solution exists in the phase space and gradient descent (with best-iterate tracking)
  finds it. Compare with the old broken attempt: **+0.6 dB**.
- **Functional check (the key point for DOA):** feeding each DFT plane-wave (a wavefront of a
  given 2D spatial frequency) produces an output energy peak on the **correct angular bin** —
  **100 %** of bins correct, with mean sidelobe ≈ **−120 dB**. The angular-response matrix
  `|G·F⁻¹|` is a clean identity. This is precisely "converts an incident spatial wavefront into
  an angular-energy distribution," and it is the front end that Objective 3 (2D-DOA) will use.
- The realised `Re{G(θ)}` matches `Re{F}` (a unitary DFT has *constant magnitude*, so structure
  lives in the phase/real-part, which is why we compare real parts rather than magnitudes).

*(Figure `obj2_fig1_dft.png`.)*

---

## Study E — S-parameter multiport consistency (electromagnetic consistency)

The whole stack is written as **one multiport network** of tunable-load meta-atoms:

```
G(θ) = G_ra · (I − Γ(θ)·G_aa)⁻¹ · Γ(θ) · G_as ,     Γ(θ) = diag(e^{jθ})
G_aa = G_aa_fwd + κ · G_aa_extra
```

- `G_aa_fwd` is strictly forward (layer l → l+1), hence **nilpotent**: at **κ = 0** the inverse
  terminates and `G(θ)` reduces **exactly** to the unidirectional cascade of Study D (verified
  numerically to `2×10⁻¹⁷`).
- `κ` switches on the **backward reflections + intra-layer mutual coupling** — the multiple
  reflections that simplistic one-way models neglect. `(I − Γ·G_aa)⁻¹` is the proposal's
  `S_total = S_iso(I − C·S_iso)⁻¹` at the whole-structure level.

**Result — the proposal's central thesis, quantified:**

| coupling κ | ρ(Γ·G_aa) | naive design deployed on coupled HW | re-optimised under multiport model |
|---|---|---|---|
| 0.0 | 0.00 | −292 dB | −292 dB (identical — models coincide) |
| 0.1 | 0.36 | **−4.8 dB** (DFT lost) | **−160 dB** (restored) |
| 0.2 | 0.54 | **−1.5 dB** | **−159 dB** |
| 0.3 | 0.69 | −0.4 dB | −146 dB |
| 0.4 | 0.83 | −0.0 dB | −138 dB |
| 0.5 | 0.96 | −0.0 dB (fully destroyed) | −83 dB (still restored, near ρ=1) |

- Phases designed on the **idealised** (κ=0) model **collapse** when the same hardware actually
  has mutual coupling — the DFT is destroyed (the angular-response diagonal disappears).
- **Re-optimising under the S-parameter multiport model fully restores** the 2D-DFT, even as
  ρ(Γ·G_aa) approaches the stability limit ρ=1.

This is exactly the "electromagnetic consistency" argument of the proposal: designing *with*
S-parameter multiport theory keeps the wave-domain platform physically consistent and still
realizes the DFT, whereas the common unidirectional assumption is optimistic and breaks on real
coupled hardware.

*(Figure `obj2_fig2_multiport.png`.)*

---

## Reference to the reading list

* **[3] An et al. (2024)** — overcomplete SIM realizing the 2D-DFT / angular spectrum (Study D).
* **[4] Abrardo, Toccafondi, Di Renzo (2024)** — S-parameter multiport `(I − C·S)⁻¹` model (Study E).
* **[5] Wanjura & Marquardt (2024)** — structural nonlinearity / multiple-reflection expressivity (Study E).

*No external literature was needed for Objective 2; all physics comes from the reading list.*

## How to reproduce

```bash
python obj2_dft.py     # writes obj2_fig1_dft.png, obj2_fig2_multiport.png, obj2_results.json
```
