import Mathlib.Analysis.Matrix.Order
import Mathlib.Analysis.Matrix.PosDef

/-!
# Theorem 8.1: PSD Cone Preservation of Quantum CP-Map Belief Propagation (`PSD-GBP`)

This module formalizes the positive-semidefinite (PSD) cone closure guarantees of
matrix-geometric Plaquette Generalized Belief Propagation (`PSD-GBP`, Problem 8)
directly over Mathlib's `Matrix.PosSemidef` and `Matrix.PosDef`.

We prove:
1. **Kraus / Congruence CP-Map Preservation** (`cpMap_posSemidef`, `cpMap_adjoint_posSemidef`):
   for any finite family of Kraus operators `K_i` and PSD matrix `M`, the completely
   positive channel `Φ(M) = ∑_i K_i M K_iᴴ` (and its adjoint `∑_i K_iᴴ M K_i`) remains PSD.
2. **Positive Scaling, Normalization & Convex Combination Preservation**
   (`posSemidef_nonneg_linear_comb`, `posSemidef_convex_comb`, `posSemidef_div_pos`):
   damped updates `α M₁ + β M₂` (`α, β ≥ 0`) and positive rescalings `c⁻¹ • M` (`c > 0`,
   such as trace or Frobenius normalization) preserve the PSD cone.
3. **Non-Negativity of Born-Rule Local Contractions & RDM Eigenvalues**
   (`born_rule_trace_nonneg`, `born_rule_re_trace_nonneg`, `born_rule_quad_form_nonneg`,
   `rdm_eigenvalues_nonneg`):
   for any PSD belief `ρ` and PSD POVM effect `E`, `0 ≤ (ρ * E).trace` (in particular
   `0 ≤ (ρ * E).trace.re` and `(ρ * E).trace.im = 0`), every quadratic form `vᴴ ρ v` has
   non-negative real part, and every eigenvalue of `ρ` is non-negative.
-/

namespace PSDGeometricGBP

open scoped BigOperators Matrix ComplexOrder MatrixOrder

/-- **Theorem 8.1 (Part 1a: Kraus CP-Map Preservation over a Finset).**
If `M` is positive semidefinite and `K` is any family of complex matrices, then the
Kraus channel `∑ i ∈ s, K i * M * (K i)ᴴ` is positive semidefinite. -/
theorem cpMap_posSemidef_finset {ι m n : Type*} [Fintype n]
    (s : Finset ι) (K : ι → Matrix m n ℂ) {M : Matrix n n ℂ} (hM : M.PosSemidef) :
    (∑ i ∈ s, K i * M * (K i)ᴴ).PosSemidef :=
  Matrix.posSemidef_sum s fun i _ => hM.mul_mul_conjTranspose_same (K i)

/-- **Theorem 8.1 (Part 1b: Kraus CP-Map Preservation over a Fintype).** -/
theorem cpMap_posSemidef {ι m n : Type*} [Fintype ι] [Fintype n]
    (K : ι → Matrix m n ℂ) {M : Matrix n n ℂ} (hM : M.PosSemidef) :
    (∑ i : ι, K i * M * (K i)ᴴ).PosSemidef :=
  cpMap_posSemidef_finset Finset.univ K hM

/-- **Theorem 8.1 (Part 1c: Adjoint Kraus CP-Map Preservation).** -/
theorem cpMap_adjoint_posSemidef {ι m n : Type*} [Fintype ι] [Fintype m]
    (K : ι → Matrix m n ℂ) {M : Matrix m m ℂ} (hM : M.PosSemidef) :
    (∑ i : ι, (K i)ᴴ * M * K i).PosSemidef :=
  Matrix.posSemidef_sum Finset.univ fun i _ => hM.conjTranspose_mul_mul_same (K i)

/-- **Theorem 8.1 (Part 2a: Non-Negative Linear Combination Preservation).**
Any non-negative real linear combination `α • M₁ + β • M₂` of PSD matrices is PSD. -/
theorem posSemidef_nonneg_linear_comb {n : Type*}
    {M₁ M₂ : Matrix n n ℂ} (h₁ : M₁.PosSemidef) (h₂ : M₂.PosSemidef)
    {α β : ℝ} (hα : 0 ≤ α) (hβ : 0 ≤ β) :
    ((α : ℂ) • M₁ + (β : ℂ) • M₂).PosSemidef := by
  have hα' : (0 : ℂ) ≤ (α : ℂ) := by exact_mod_cast hα
  have hβ' : (0 : ℂ) ≤ (β : ℂ) := by exact_mod_cast hβ
  exact (h₁.smul hα').add (h₂.smul hβ')

/-- **Theorem 8.1 (Part 2b: Convex Combination / Damped Message Update Preservation).** -/
theorem posSemidef_convex_comb {n : Type*}
    {M₁ M₂ : Matrix n n ℂ} (h₁ : M₁.PosSemidef) (h₂ : M₂.PosSemidef)
    {η : ℝ} (hη0 : 0 ≤ η) (hη1 : η ≤ 1) :
    (((1 - η : ℝ) : ℂ) • M₁ + (η : ℂ) • M₂).PosSemidef :=
  posSemidef_nonneg_linear_comb h₁ h₂ (sub_nonneg.mpr hη1) hη0

/-- **Theorem 8.1 (Part 2c: Positive Normalization Preservation).**
Rescaling a PSD matrix by `c⁻¹` for any `c > 0` (e.g., Frobenius norm or trace
normalization) preserves PSD-ness. -/
theorem posSemidef_div_pos {n : Type*}
    {M : Matrix n n ℂ} (hM : M.PosSemidef) {c : ℝ} (hc : 0 < c) :
    ((c⁻¹ : ℝ) : ℂ) • M |>.PosSemidef := by
  have hc' : (0 : ℂ) ≤ ((c⁻¹ : ℝ) : ℂ) := by
    exact_mod_cast inv_nonneg.mpr (le_of_lt hc)
  exact hM.smul hc'

/-- **Theorem 8.1 (Part 3a: Non-Negativity of Born-Rule Local Contraction `Tr(ρ E)`).**
For any PSD belief matrix `ρ` and PSD POVM effect `E`, `0 ≤ Tr(ρ E)` in the complex
partial order (hence `Tr(ρ E)` is real and non-negative). -/
theorem born_rule_trace_nonneg {n : Type*} [Fintype n] [DecidableEq n]
    {ρ E : Matrix n n ℂ} (hρ : ρ.PosSemidef) (hE : E.PosSemidef) :
    0 ≤ (ρ * E).trace := by
  have hE0 : (0 : Matrix n n ℂ) ≤ E := Matrix.nonneg_iff_posSemidef.mpr hE
  set S : Matrix n n ℂ := CFC.sqrt E
  have hS_sq : S * S = E := CFC.sqrt_mul_sqrt_self E hE0
  have hS_sa : Sᴴ = S := (CFC.sqrt_nonneg (a := E)).isSelfAdjoint
  have hconj : (S * ρ * Sᴴ).PosSemidef := hρ.mul_mul_conjTranspose_same S
  have htr : (ρ * E).trace = (S * ρ * Sᴴ).trace := by
    calc
      (ρ * E).trace = (ρ * (S * S)).trace := by rw [hS_sq]
      _ = (S * ρ * S).trace := by rw [← Matrix.mul_assoc, Matrix.trace_mul_cycle]
      _ = (S * ρ * Sᴴ).trace := by rw [hS_sa]
  rw [htr]
  exact hconj.trace_nonneg

/-- **Theorem 8.1 (Part 3b: Real-Part Non-Negativity of Born-Rule Contraction).** -/
theorem born_rule_re_trace_nonneg {n : Type*} [Fintype n] [DecidableEq n]
    {ρ E : Matrix n n ℂ} (hρ : ρ.PosSemidef) (hE : E.PosSemidef) :
    0 ≤ (ρ * E).trace.re :=
  (Complex.le_def.mp (born_rule_trace_nonneg hρ hE)).1

/-- **Theorem 8.1 (Part 3c: Non-Negativity of Quadratic Form `vᴴ ρ v`).** -/
theorem born_rule_quad_form_nonneg {n : Type*} [Fintype n]
    {ρ : Matrix n n ℂ} (hρ : ρ.PosSemidef) (v : n → ℂ) :
    0 ≤ (star v ⬝ᵥ (ρ *ᵥ v)).re :=
  hρ.re_dotProduct_nonneg v

/-- **Theorem 8.1 (Part 3d: Non-Negativity of All RDM Eigenvalues).**
Every eigenvalue of a PSD reduced density matrix `ρ` is non-negative, ruling out
the unphysical negative eigenvalues observed in Scalar-GBP. -/
theorem rdm_eigenvalues_nonneg {n : Type*} [Fintype n] [DecidableEq n]
    {ρ : Matrix n n ℂ} (hρ : ρ.PosSemidef) (i : n) :
    0 ≤ hρ.isHermitian.eigenvalues i :=
  hρ.eigenvalues_nonneg i

end PSDGeometricGBP
