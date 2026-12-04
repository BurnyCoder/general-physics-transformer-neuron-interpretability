# Run 2 Learnings: Scale-Cleanliness Law & Redundancy Confounder

1. **Exact Apple-to-Apple Scaling Across All 4 Checkpoints Took Only 7.5 Minutes**:
   - Running all four scales (`S`, `M`, `L`, `XL`) through the identical `run2_cross_scale_variant` pipeline on the exact same 9 held-out trajectories eliminated any evaluation-set drift and delivered clean monotonic curves ($\rho = +1.000$).
2. **Decomposing Goodfire's Scale Claim Into Two Distinct Effects**:
   - **Absolute functional sparsity** strongly improves with scale (`Top-10%` `3.365× -> 1.377×`, $\rho=+1.000$): larger physics transformers genuinely concentrate computation into a smaller fraction of firing neurons.
   - **Relative basis privilege (`Orth-Q / Native`)** actually decreases with scale (`9.34× -> 2.90×`) because higher-dimensional residual streams (`192 -> 1280`) also dilute random-rotation interference! Reporting both curves side-by-side prevents overclaiming and adds real theoretical depth to the paper.
