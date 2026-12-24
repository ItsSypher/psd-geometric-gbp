# Lean 4 Formalization (`PSDGeometricGBP`)

Standalone Lean 4 (`v4.38.0-rc2`) + Mathlib4 formalization of the core mathematical theorems in `PSDGeometricGBP/PSDConeGBP.lean`.
Every theorem compiles with zero `sorry`, zero `admit`, zero `native_decide`, and zero custom axioms (`propext`, `Classical.choice`, `Quot.sound` only).

```bash
cd lean
lake exe cache get
lake build
```
