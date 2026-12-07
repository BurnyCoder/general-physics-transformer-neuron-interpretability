# Run 2 Learnings: Scale-Cleanliness Law, Redundancy Confounder, and Pearson vs. Spearman

> **Audit note (2026-12-06/07).** With n = 4, ρ = +1 has exact **one-sided** p = 1/24 = 0.0417; the 0.0833 in item 1 is the two-sided value. Four points do not establish a "law": within datasets the Top-10% trend is not monotone (RB ρ = +0.4, SF ρ = +0.2), and `S` ran in `float32` while the larger scales ran in `bfloat16`. Item 3's random-direction observation is now a generated post-hoc control (`AuditHThreeCRandSpearRho`). See [`../../reviews/independent-audit-2026-12-06.md`](../../reviews/independent-audit-2026-12-06.md).

1. **4-Dataset Apple-to-Apple Scaling Across `N_test=18` Trajectories**:
   - Refreshing all four official checkpoints (`S, M, L, XL`) on the exact same 18 held-out trajectories (with 0 TRL trajectories in Discovery/Validation) preserved the strict monotonic Top-10% scaling law (`3.439× -> 2.203× -> 1.690× -> 1.335×`, $\rho=+1.000$; $n=4$ exact directional floor $p=0.0833$).
2. **Decomposing Scale Cleanliness Into Two Opposing Effects**:
   - **Absolute native functional sparsity** improves monotonically across 100× parameter growth (`Top-10%` `3.44× -> 1.34×`; `Top-20%` `1.62× -> 0.965×`).
   - **Relative basis privilege (`Orth-Q / Native`)** narrows monotonically (`7.31× -> 5.63× -> 2.73× -> 2.56×`, $\rho=-1.000$) because wider hidden spaces (`768 -> 5120`) also dampen random-rotation distortion.
3. **Preregistered Spearman $|\rho|$ vs. Pearson $|r|$ Across Scale**:
   - Adding preregistered Spearman $|\rho|$ revealed that mean rank selectivity rises strictly monotonically with scale (`0.4475 -> 0.4567 -> 0.4622 -> 0.4676`) while Pearson $|r|$ stays flat (`0.389 -> 0.382`)—**yet random orthogonal directions rise in lockstep (`0.4737 -> 0.4840`) and exceed native neurons at every scale**, ruling out scale-driven linear/rank monosemanticity.
