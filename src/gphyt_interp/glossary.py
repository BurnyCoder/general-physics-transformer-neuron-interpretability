"""
Single-source-of-truth Layman & Expert jargon glossary for GPhyT neuron interpretability.

Global context:
    Defines plain-English (Layman) and technically precise (Expert) explanations—with
    primary literature citations—for every physics, fluid-mechanics, interpretability,
    and statistical jargon term referenced in `site/`, `README.md`, `docs/`, and
    `reports/paper.tex`. Deterministically exported by `scripts/generate_artifacts.py`
    into:
      1. `site/data/glossary.json` (interactive hover/tap tooltips & searchable panel),
      2. `docs/glossary.md` (complete Markdown reference linked from `README.md`),
      3. `reports/tables/tab_glossary.tex` (Appendix glossary table in `paper.pdf`),
    eliminating text duplication while ensuring consistent definitions everywhere.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


GLOSSARY_CATEGORIES: List[str] = [
    "Physics Quantities",
    "Simulations & Regimes",
    "Steering & Controls",
    "Model & Interpretability",
    "Statistics & Rigor",
]


GLOSSARY_ENTRIES: List[Dict[str, Any]] = [
    # =========================================================================
    # 1. Physics Quantities
    # =========================================================================
    {
        "key": "vel_y",
        "term": "Vertical Velocity (vel_y / u_y)",
        "short": "vel_y (u_y)",
        "category": "Physics Quantities",
        "layman": "How fast fluid is moving straight UP (positive, red) or straight DOWN (negative, blue)—like hot water rising and cool water sinking in a simmering pot.",
        "expert": "Normalized model-coordinate velocity component u_y along GPhyT spatial axis dim -1 (height 128 px; channel 4 of [p, ρ, T, u_x, u_y]).",
        "citation": "Wiesner et al. (2025), arXiv:2509.13805",
        "url": "https://arxiv.org/abs/2509.13805",
    },
    {
        "key": "vel_x",
        "term": "Horizontal Velocity (vel_x / u_x)",
        "short": "vel_x (u_x)",
        "category": "Physics Quantities",
        "layman": "How fast fluid is blowing sideways to the RIGHT (positive, red) or to the LEFT (negative, blue)—like a horizontal wind map inside the tank.",
        "expert": "Normalized model-coordinate velocity component u_x along GPhyT spatial axis dim -2 (width 256 px; channel 3 of [p, ρ, T, u_x, u_y]).",
        "citation": "Wiesner et al. (2025), arXiv:2509.13805",
        "url": "https://arxiv.org/abs/2509.13805",
    },
    {
        "key": "vorticity",
        "term": "Vorticity (ω)",
        "short": "Vorticity (ω)",
        "category": "Physics Quantities",
        "layman": "Local spinning or swirling motion. Imagine dropping a tiny pinwheel into the fluid: red (+ω) spins it counter-clockwise (↺), blue (−ω) spins it clockwise (↻), and white (0) flows straight without spinning.",
        "expert": "2D scalar curl of the velocity field, ω = ∂u_y/∂x − ∂u_x/∂y, computed via replicate-padded central differences on GPhyT's (256 × 128) normalized coordinate grid.",
        "citation": "Batchelor (1967), An Introduction to Fluid Dynamics",
        "url": "https://en.wikipedia.org/wiki/Vorticity",
    },
    {
        "key": "enstrophy",
        "term": "Enstrophy (½ω²)",
        "short": "Enstrophy",
        "category": "Physics Quantities",
        "layman": "Total swirling intensity regardless of spin direction—bright wherever fluid is spinning vigorously either clockwise or counter-clockwise.",
        "expert": "Local rotational energy density defined as ½ω² = ½(∂u_y/∂x − ∂u_x/∂y)², strictly nonnegative and sensitive to fine-scale shear sheets and vortex cores.",
        "citation": "Enstrophy (Fluid Dynamics)",
        "url": "https://en.wikipedia.org/wiki/Enstrophy",
    },
    {
        "key": "temporal_rate",
        "term": "Temporal Rate (‖Δ_t X‖ / Δt)",
        "short": "temporal_rate (Δt)",
        "category": "Physics Quantities",
        "layman": "How fast the simulation's clock ticks from one snapshot to the next—like a video playback speed knob (fast-forward vs. slow-motion). Brighter areas changed more since the previous frame.",
        "expert": "Pixelwise root-mean-square state increment ‖X_t − X_{t−1}‖_RMS = sqrt(mean((X_t − X_{t−1})²) + 1e-12) across all 5 channels; proxy for the model's inferred time-step size Δt.",
        "citation": "observables.py (compute_pixel_observables)",
        "url": "https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/blob/main/src/gphyt_interp/observables.py",
    },
    {
        "key": "kinetic_energy",
        "term": "Kinetic Energy (KE)",
        "short": "kinetic_energy",
        "category": "Physics Quantities",
        "layman": "How energetically the fluid is moving overall, combining both sideways and up/down speed—bright in fast rushing jets, dark in calm still water.",
        "expert": "Specific kinetic energy per unit mass in normalized coordinates, KE = ½(u_x² + u_y²).",
        "citation": "observables.py (compute_pixel_observables)",
        "url": "https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/blob/main/src/gphyt_interp/observables.py",
    },
    {
        "key": "abs_divergence",
        "term": "Divergence (∇·u / abs_divergence)",
        "short": "abs_divergence",
        "category": "Physics Quantities",
        "layman": "How strongly fluid is bunching together (squeezing/compressing) or spreading apart (expanding). In nearly incompressible liquids like water, this stays close to zero.",
        "expert": "Absolute velocity divergence |∂u_x/∂x + ∂u_y/∂y|; vanishes identically in incompressible Navier–Stokes flow and spikes across compressible shocks and acoustic waves.",
        "citation": "Divergence (Vector Calculus)",
        "url": "https://en.wikipedia.org/wiki/Divergence",
    },
    {
        "key": "buoyancy_flux",
        "term": "Buoyancy Flux (ρ·u_y)",
        "short": "buoyancy_flux",
        "category": "Physics Quantities",
        "layman": "How much warm/light fluid is actively rising upward—combining how buoyant a pocket of fluid is with how fast it moves up.",
        "expert": "Local vertical convective transport product ρ · u_y (channel 1 density/buoyancy multiplied by channel 4 vertical velocity).",
        "citation": "observables.py (compute_pixel_observables)",
        "url": "https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/blob/main/src/gphyt_interp/observables.py",
    },
    {
        "key": "grad_pressure",
        "term": "Pressure Gradient (|∇p|)",
        "short": "grad_pressure",
        "category": "Physics Quantities",
        "layman": "How steeply pressure changes from one spot to the next—steep 'pressure cliffs' act like strong invisible pushes accelerating the fluid.",
        "expert": "Euclidean spatial gradient magnitude of pressure, |∇p| = sqrt((∂p/∂x)² + (∂p/∂y)²), driving momentum acceleration in the Euler/Navier–Stokes equations.",
        "citation": "observables.py (compute_pixel_observables)",
        "url": "https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/blob/main/src/gphyt_interp/observables.py",
    },
    {
        "key": "shock_index",
        "term": "Shock Index",
        "short": "shock_index",
        "category": "Physics Quantities",
        "layman": "A spotlight for sharp supersonic shockwaves where rushing fluid piles up abruptly into a pressure wall.",
        "expert": "Composite compressive-front detector ReLU(−∇·u) · |∇p|, activating strictly where strong compression (∇·u < 0) coincides with steep pressure gradients.",
        "citation": "observables.py (compute_pixel_observables)",
        "url": "https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/blob/main/src/gphyt_interp/observables.py",
    },
    {
        "key": "q_criterion",
        "term": "Q-Criterion",
        "short": "Q-criterion",
        "category": "Physics Quantities",
        "layman": "A vortex detector that separates true spinning whirlpools (positive) from regions where fluid is merely being stretched like taffy (negative).",
        "expert": "Second invariant of the velocity gradient tensor, Q = ½(‖Ω‖_F² − ‖S‖_F²), identifying rotation-dominated vortex cores (Q > 0) vs. strain-dominated shear regions (Q < 0).",
        "citation": "Hunt et al. (1988), NASA CTR-S88",
        "url": "https://ntrs.nasa.gov/citations/19890015184",
    },
    {
        "key": "high_freq_energy",
        "term": "High-Frequency Energy (‖∇²X‖²)",
        "short": "high_freq_energy",
        "category": "Physics Quantities",
        "layman": "How crisp, jagged, or finely rippled the fluid texture is—high values mean sharp tiny eddies and fine details; low values mean blurry smooth flow.",
        "expert": "Discrete 5-point 2D Laplacian energy (∇²u_x)² + (∇²u_y)² + (∇²p)², serving as a local spatial proxy for high-wavenumber spectral energy.",
        "citation": "observables.py (compute_pixel_observables)",
        "url": "https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/blob/main/src/gphyt_interp/observables.py",
    },
    {
        "key": "boundary_conditions",
        "term": "Boundary Conditions (Wall BC vs. Periodic BC)",
        "short": "Wall BC / Periodic BC",
        "category": "Physics Quantities",
        "layman": "The rules at the edges of the tank: 'Wall BC' has solid floor/ceiling walls that block and damp flow hitting them, whereas 'Periodic BC' wraps around like Pac-Man so fluid exiting one edge re-enters the opposite edge without losing momentum.",
        "expert": "Domain-edge PDE constraints: impermeable no-penetration walls at top and bottom in Rayleigh–Bénard, where incompressibility forces ∫u_y dx = 0 at every height (so exact physics allows no net vertical-velocity offset), vs. a doubly periodic torus in Shear Flow, where the unforced equations conserve the domain mean of each velocity component exactly. In one uncontrolled window each, GPhyT-XL kept 58.2% of an L31 N213 impulse in RB (exact: 0%) and 117.0% in SF (exact: 100%; there the canonical vel_y channel is the streamwise velocity).",
        "citation": "Ohana et al. (2024), arXiv:2412.00568",
        "url": "https://arxiv.org/abs/2412.00568",
    },

    # =========================================================================
    # 2. Simulations & Regimes
    # =========================================================================
    {
        "key": "pde",
        "term": "PDE (Partial Differential Equation)",
        "short": "PDE",
        "category": "Simulations & Regimes",
        "layman": "The mathematical rulebook of nature (like the equations of fluid flow or heat spread) describing how a continuous field changes across space and time simultaneously.",
        "expert": "Differential equation coupling partial derivatives of multi-component physical fields (p, ρ, T, u) with respect to spatial coordinates (x, y) and time t (e.g., Navier–Stokes, compressible Euler).",
        "citation": "Wiesner et al. (2025), arXiv:2509.13805",
        "url": "https://arxiv.org/abs/2509.13805",
    },
    {
        "key": "the_well",
        "term": "The Well Benchmark",
        "short": "The Well",
        "category": "Simulations & Regimes",
        "layman": "A massive public library of high-accuracy physics simulation movies (convection tanks, swirling winds, shockwaves, exploding stars) used to train and test physics AIs.",
        "expert": "Polymathic AI's 15-TB open benchmark suite of numerical PDE simulations stored as standardized HDF5 trajectories with per-dataset `stats.yaml` normalization constants.",
        "citation": "Ohana et al. (2024), arXiv:2412.00568",
        "url": "https://arxiv.org/abs/2412.00568",
    },
    {
        "key": "rayleigh_benard",
        "term": "Rayleigh–Bénard Convection (RB)",
        "short": "rayleigh_benard",
        "category": "Simulations & Regimes",
        "layman": "A rectangular tank of fluid heated from the bottom and cooled at the top—creating familiar rising hot plumes and sinking cool currents, just like boiling water or storm clouds.",
        "expert": "In-distribution 2D Boussinesq thermal convection (Ra = 10^10, Pr ∈ {1, 10}) with periodic horizontal walls and solid top/bottom thermal boundaries; active channels (p, buoyancy→ρ, u_x, u_y).",
        "citation": "Ohana et al. (2024), arXiv:2412.00568",
        "url": "https://arxiv.org/abs/2412.00568",
    },
    {
        "key": "shear_flow",
        "term": "Kelvin–Helmholtz Shear Flow (SF)",
        "short": "shear_flow",
        "category": "Simulations & Regimes",
        "layman": "Two layers of fluid sliding past each other in opposite directions, curling up into rolling ocean-wave-like vortices and billows.",
        "expert": "In-distribution 2D incompressible periodic shear instability (Re = 10^4, Sc ∈ {0.1, 1.0}) with doubly-periodic boundary conditions; active channels (p, u_x, u_y).",
        "citation": "Ohana et al. (2024), arXiv:2412.00568",
        "url": "https://arxiv.org/abs/2412.00568",
    },
    {
        "key": "euler_multi_quadrants",
        "term": "Euler Multi-Quadrants OpenBC (u = m/ρ)",
        "short": "euler_multi_quadrants",
        "category": "Simulations & Regimes",
        "layman": "A high-speed compressible gas simulation where four regions at different pressures collide, launching sharp supersonic shockwaves across open edges.",
        "expert": "OOD-boundary 2D compressible Euler Riemann problem (γ = 1.13, open BC); The Well stores momentum m = ρu in `t1_fields/momentum`, so exact velocity is recovered via u = m / ρ before normalization.",
        "citation": "Ohana et al. (2024), arXiv:2412.00568",
        "url": "https://arxiv.org/abs/2412.00568",
    },
    {
        "key": "trl_ood",
        "term": "Out-of-Distribution (OOD) Dataset: Turbulent Radiative Layer (TRL)",
        "short": "OOD Dataset (TRL)",
        "category": "Simulations & Regimes",
        "layman": "An unseen 'final exam' physics domain—hot galactic wind tearing across a cold gas cloud in deep space—that GPhyT never trained on. We kept it out of neuron discovery to check whether a control dial carries over to new physics, although an early exploratory pilot did look at it.",
        "expert": "Out-of-distribution astrophysical radiative cooling mixing layer (`turbulent_radiative_layer_2D`, 9 trajectories), absent from GPhyT's training list and excluded from Discovery, Validation, PCA fitting and SAE training. It was screened in an exploratory pilot before Experiment 1A (commit ff9f653), so it is held out but not fully isolated.",
        "citation": "Ohana et al. (2024), arXiv:2412.00568",
        "url": "https://arxiv.org/abs/2412.00568",
    },
    {
        "key": "in_distribution",
        "term": "In-Distribution (ID) & Trajectory-Disjoint Splits",
        "short": "ID / Disjoint Splits",
        "category": "Simulations & Regimes",
        "layman": "Simulations from the same types of physics GPhyT trained on, split by whole separate movies (50% Discovery, 20% Validation, 30% Held-Out Test) so no frame from a test movie ever peeks into training or neuron selection.",
        "expert": "Deterministic trajectory-level partitioning (seed=42) eliminating temporal autocorrelation leakage between candidate discovery, shortlist freezing (Validation), and confirmatory hypothesis testing (Held-Out Test).",
        "citation": "Lones (2021), arXiv:2108.02497",
        "url": "https://arxiv.org/abs/2108.02497",
    },

    # =========================================================================
    # 3. Steering & Controls
    # =========================================================================
    {
        "key": "steering_scalar",
        "term": "Steering Scalar α (σ units)",
        "short": "Steering Scalar α",
        "category": "Steering & Controls",
        "layman": "How far you turn a neuron's control dial up (+) or down (−), measured in units of that neuron's normal variation (σ). α = 0 leaves the AI untouched; ±2σ is a gentle, calibrated nudge used for formal statistical proof; ±8σ is a stronger dial turn that makes fluid changes unmistakable to the naked eye.",
        "expert": "Additive post-GELU activation intervention a'_{L,n} = a_{L,n} + α·σ_{L,n} applied uniformly across spatiotemporal tokens (or inside a spatial patch mask), where σ_{L,n} is neuron n's Discovery standard deviation.",
        "citation": "Tigges et al. (2026), Goodfire",
        "url": "https://www.goodfire.com/research/neurons-as-an-interpretable-basis",
    },
    {
        "key": "dose_response",
        "term": "Dose-Response Curve",
        "short": "Dose-Response",
        "category": "Steering & Controls",
        "layman": "A graph checking whether turning the dial smoothly from negative to positive makes the physical quantity move smoothly and predictably in lockstep—just like checking that turning a volume knob steadily increases loudness.",
        "expert": "Sweep of mean target observable shift ΔΦ(α) across α ∈ [-3σ, +3σ] (audited test set) and extended [-12σ, +12σ] sweeps, evaluated for strict monotonicity (|ρ| ≥ 0.85, p < 0.01) against M=30–100 control noise bounds.",
        "citation": "steering.py (validate_steered_neuron)",
        "url": "https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/blob/main/src/gphyt_interp/steering.py",
    },
    {
        "key": "norm_matched_random_control",
        "term": "Norm-Matched Random Neuron Control",
        "short": "Norm-Matched Random Ctrl",
        "category": "Steering & Controls",
        "layman": "A fair 'placebo' test: we pick M=30 to 100 random neurons in the same layer and push each one with the EXACT same electrical strength into the network. If our candidate neuron truly controls physics, its effect must tower over all 100 random placebos.",
        "expert": "Null distribution formed by steering M random neurons c ≠ n in layer L with amplitude δ_c = (|α|σ_n ‖W_down[:, n]‖_2) / ‖W_down[:, c]‖_2, matching the exact L2 residual-stream perturbation norm.",
        "citation": "steering.py (validate_steered_neuron)",
        "url": "https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/blob/main/src/gphyt_interp/steering.py",
    },
    {
        "key": "random_direction_control",
        "term": "Norm-Matched Random Direction Control (z_rd)",
        "short": "Rand Dirs (z_rd)",
        "category": "Steering & Controls",
        "layman": "A second placebo test that pushes along a random blend of ALL 5,120 neurons in the layer at the exact same strength—testing whether a single native neuron is cleaner than an arbitrary random vector.",
        "expert": "M isotropic random unit vectors r ∈ S^{d_mlp - 1} scaled so ‖W_down r‖_2 matches the target neuron's residual write norm; tests whether single coordinate axes outperform generic directions in MLP space.",
        "citation": "steering.py (validate_steered_neuron)",
        "url": "https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/blob/main/src/gphyt_interp/steering.py",
    },
    {
        "key": "specificity_ratio",
        "term": "Target-to-Collateral Specificity Ratio",
        "short": "Specificity",
        "category": "Steering & Controls",
        "layman": "Measures whether turning a dial moves ONLY the physical quantity we asked for (like speed or clock rate) without scrambling unrelated properties like pressure or shockwaves. Higher means a cleaner, surgical knob.",
        "expert": "Ratio of pixelwise-RMS-normalized target shift |ΔΦ_target|/RMS_target to the mean RMS-normalized shift across all 10 other steering observables, required to exceed the 95th percentile of norm-matched controls (Criterion C3).",
        "citation": "steering.py (validate_steered_neuron)",
        "url": "https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/blob/main/src/gphyt_interp/steering.py",
    },
    {
        "key": "patch_locality",
        "term": "2×2 Patch Locality & 4×4 Halo",
        "short": "Patch Locality",
        "category": "Steering & Controls",
        "layman": "Instead of steering the whole tank, we nudge the neuron ONLY inside a small 2×2 patch right in the center of the tank and measure what percentage of the fluid change stays right inside that local neighborhood (the 4×4 halo) rather than leaking everywhere.",
        "expert": "Fraction of active-channel squared output difference ‖y_loc − y_base‖² contained within the 4×4 patch halo (12.5% area baseline -> spatial enrichment = locality / 0.125). Note: 100% 1-step locality at L31 is architecturally guaranteed by patchwise detokenization (marked †), whereas the L26 values (5 blocks deep) and step-3 retention are the informative locality measurements; the preregistered C4 pass is locality > 0.60, which L26 N886/N3787 do not meet.",
        "citation": "steering.py (validate_steered_neuron)",
        "url": "https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/blob/main/src/gphyt_interp/steering.py",
    },
    {
        "key": "step3_retention",
        "term": "Step-3 Autoregressive Retention",
        "short": "Step-3 Locality",
        "category": "Steering & Controls",
        "layman": "After giving the center patch a single one-time nudge on frame 1 and turning steering OFF, we watch how much of the disturbance stays physically localized 2 frames later (frame 3) as the fluid flows naturally.",
        "expert": "Fraction of squared active-channel difference inside the 4×4 center halo at rollout step t=3 following a step-1-only 2×2 localized intervention; decouples true physical propagation from final-layer patchwise detokenization.",
        "citation": "steering.py (validate_steered_neuron)",
        "url": "https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/blob/main/src/gphyt_interp/steering.py",
    },
    {
        "key": "direct_field_lens",
        "term": "Direct Field Lens",
        "short": "Direct Field Lens",
        "category": "Steering & Controls",
        "layman": "A direct 'X-ray' of what a single neuron writes straight onto a 16×16 pixel tile of the fluid output, showing which channels (for example vertical velocity) its push lands in.",
        "expert": "Linear projection of a neuron's down-projection weight column W_down[:, n] ∈ R^{d_model} through GPhyT's patchwise `LinearDetokenizer` into a (16 × 16 × 5) physical field derivative stamp.",
        "citation": "census.py (compute_direct_field_lens)",
        "url": "https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/blob/main/src/gphyt_interp/census.py",
    },
    {
        "key": "autoregressive_rollout",
        "term": "Autoregressive Rollout",
        "short": "Rollout (t=1..10)",
        "category": "Steering & Controls",
        "layman": "Playing the AI simulation forward movie-style: GPhyT predicts frame 1, feeds its own prediction back in to predict frame 2, then frame 3, and so on—testing whether steered physics stays smooth and realistic over time.",
        "expert": "Closed-loop multi-step prediction x^{(t+1)} = concat(x^{(t)}[1:], f_θ(x^{(t)})) over T = 10–15 steps, verified for numerical finiteness and bounded amplitude drift (max_abs_ratio ≤ 10× intact baseline).",
        "citation": "Wiesner et al. (2025), arXiv:2509.13805",
        "url": "https://arxiv.org/abs/2509.13805",
    },
    {
        "key": "counterfactual_patching",
        "term": "Counterfactual Activation Patching",
        "short": "Counterfactual Patching",
        "category": "Steering & Controls",
        "layman": "A 'brain transplant' test for a single neuron: we copy a neuron's natural firing pattern from a high-swirl (or fast-flow) snapshot and paste it into a calm snapshot to check whether that single neuron alone pushes the physics upward.",
        "expert": "Signed C5 causal sufficiency test: swaps neuron (L, n)'s activation from a high-Φ same-dataset donor window into a low-Φ recipient window and requires a significant positive shift toward the donor (z > 2.0, one-sided p_perm < 0.05).",
        "citation": "Vig et al. (2020) / Zhang & Nanda (2024)",
        "url": "https://arxiv.org/abs/2309.16042",
    },
    {
        "key": "mean_ablation",
        "term": "Mean Ablation (Zero vs. Mean)",
        "short": "Mean Ablation",
        "category": "Steering & Controls",
        "layman": "Silencing a neuron by freezing it at its normal average firing level instead of forcing it to zero—like muting a musician to neutral background level rather than pulling the plug, avoiding artificial shock artifacts.",
        "expert": "Causal necessity intervention clamping a_{L,n} <- μ_{L,n} (Discovery mean) on the top-50% highest-firing test windows and testing whether Φ moves in the predicted direction relative to 25 random neurons clamped to their own Discovery means.",
        "citation": "Tigges et al. (2026), Goodfire",
        "url": "https://www.goodfire.com/research/neurons-as-an-interpretable-basis",
    },
    {
        "key": "h6_criteria",
        "term": "H6 Verdict: Literal Preregistration vs. Amended (Post-Hoc) Criteria",
        "short": "H6 Verdict",
        "category": "Steering & Controls",
        "layman": "A 5-part checklist a neuron must pass to count as a verified physics 'control dial': (1) a smooth dose-response, (2) a much bigger effect than random neurons/directions of the same size, (3) specific effect + stable rollouts, (4) effect stays near a small steered patch, (5) silencing or transplanting it moves the physics the predicted way. The checklist written in advance (literal) is strict; the 2026-12-05 run used a looser version chosen after seeing results (amended). Under the literal checklist no candidate passed on the original data; a fresh-data replication re-tests the 7 headline neurons.",
        "expert": "Preregistered H6 (literal): C1 |ρ|≥0.85, p<0.01; C2 Holm p_adj<0.001 AND Cohen's d>1.5 vs M norm-matched random neurons AND random directions; C3 specificity > control p95 + finite, bounded 10-step rollouts; C4 >60% of 1-step delta energy in the 2×2 patch + halo; C5 mean-ablation shift in the predicted direction OR counterfactual patching p_adj<0.01. Amended (post hoc, 2026-12-05): C2 |z|>1.5 + raw p_perm<0.05 (+ Holm-t<0.001 if controls Gaussian, else > max control); C4 ≥60%; C5 raw p<0.05; 'broadcast' = C1+C2+C3+C5 with enrichment ≥2 (drops C4, not an H6 pass). See reports/preregistration-addendum-2026-12-06.md.",
        "citation": "reports/preregistration.md",
        "url": "https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/blob/main/reports/preregistration.md",
    },

    # =========================================================================
    # 4. Model & Interpretability
    # =========================================================================
    {
        "key": "gphyt",
        "term": "GPhyT (General Physics Transformer)",
        "short": "GPhyT-XL",
        "category": "Model & Interpretability",
        "layman": "A 796-million-parameter AI foundation model trained on many kinds of fluid and thermal physics movies. Show it 4 snapshots and it predicts the next frame without ever being explicitly programmed with physics equations.",
        "expert": "Axial spatiotemporal Vision-Transformer PDE foundation model (`gphyt-S/M/L/XL`; XL = 795.81M params, 32 pre-LN blocks, d_model=1280, d_mlp=5120, 163,840 native GELU neurons, 512 tubelet tokens of size 1×16×16).",
        "citation": "Wiesner et al. (2025), arXiv:2509.13805",
        "url": "https://arxiv.org/abs/2509.13805",
    },
    {
        "key": "mlp_neuron",
        "term": "Native MLP Neuron & GELU Activation",
        "short": "Native Neuron (GELU)",
        "category": "Model & Interpretability",
        "layman": "One built-in individual processing unit inside a layer of GPhyT (there are 5,120 per layer across 32 layers = 163,840 total). GELU is the smooth on/off curve that decides how strongly each neuron fires.",
        "expert": "Single scalar coordinate n ∈ {0,…,d_mlp−1} of the post-GELU hidden state a = GELU(W_up · LN(h_att) + b_up) inside each Transformer FFN block (`Linear -> GELU -> Linear`).",
        "citation": "Cammarata (2026), Goodfire: Already Clean",
        "url": "https://already-clean.goodfire.com/",
    },
    {
        "key": "bfloat16",
        "term": "bfloat16 Precision",
        "short": "bfloat16",
        "category": "Model & Interpretability",
        "layman": "A compact 16-bit number format for AI chips that cuts GPU memory in half—letting the huge 796M-parameter GPhyT-XL model fit easily in just 2.33 GB on a laptop RTX 5070 without losing numeric range.",
        "expert": "Brain Floating Point (1 sign, 8 exponent, 7 mantissa bits) preserving float32 dynamic range while halving activation/weight VRAM footprint (2.334 GB peak VRAM for GPhyT-XL).",
        "citation": "run0_vram_probe.json",
        "url": "https://en.wikipedia.org/wiki/Bfloat16_floating-point_format",
    },
    {
        "key": "residual_stream",
        "term": "Residual Stream & LayerNorm",
        "short": "Residual Stream",
        "category": "Model & Interpretability",
        "layman": "The main 'conveyor belt' of information running from layer 0 to layer 31 inside a Transformer; each attention and neuron layer reads from it, computes an update, and adds its result back onto the belt.",
        "expert": "Additive skip-connection pathway h^{(L)} = d_tok + Σ_{l≤L} d_att^{(l)} + Σ_{l<L} d_mlp^{(l)} normalized by pre-MLP LayerNorm (LN(x) = γ ⊙ P x / σ + β with centering projector P = I − (1/d)11^T).",
        "citation": "Elhage et al. (2021), Mathematical Framework for Transformer Circuits",
        "url": "https://transformer-circuits.pub/2021/framework/index.html",
    },
    {
        "key": "topk_sparsity",
        "term": "Top-K Sparsity & Weak-Band Ablation",
        "short": "Top-K Sparsity",
        "category": "Model & Interpretability",
        "layman": "Testing whether GPhyT really needs all 5,120 neurons firing at once: we keep ONLY the strongest K% (e.g., top 10% or 20%) of neurons per patch and silence the quiet 80–90% to see if the physics prediction still works.",
        "expert": "Per-token hard top-K retention on centered magnitude |a − μ_disc| (or central weak-percentile band silencing p25–p75…p1–p99), replacing ablated coordinates with Discovery means per Goodfire §2.",
        "citation": "Tigges et al. (2026), Goodfire",
        "url": "https://www.goodfire.com/research/neurons-as-an-interpretable-basis",
    },
    {
        "key": "privileged_basis",
        "term": "Privileged Basis",
        "short": "Privileged Basis",
        "category": "Model & Interpretability",
        "layman": "The question of whether the AI's own built-in neuron directions are special and physically meaningful—or whether rotating its hidden space to random tilted axes works just as well.",
        "expert": "Property where coordinate axes aligned with native MLP neurons exhibit lower sparsification error, higher kurtosis, or cleaner causal actuation than arbitrary Haar-random orthogonal rotations Q ∈ O(d_mlp).",
        "citation": "Elhage et al. (2022), Toy Models of Superposition",
        "url": "https://transformer-circuits.pub/2022/toy_model/index.html",
    },
    {
        "key": "orth_q",
        "term": "Random Orthogonal Basis Q (Haar O(d))",
        "short": "Random Orth Q",
        "category": "Model & Interpretability",
        "layman": "A geometry-preserving random rotation of the AI's hidden neuron space. Keeping the top 10% of coordinates AFTER a random rotation tests whether native neurons truly beat scrambled directions of equal size.",
        "expert": "Exact Haar-distributed orthogonal matrix Q ∈ O(d_mlp) sampled via sign-corrected QR decomposition (Mezzadri, 2007); top-K sparsification is applied in rotated space u = (a − μ)Q and mapped back via μ + u_topk Q^T (averaged over 3 seeds).",
        "citation": "Mezzadri (2007), arXiv:math-ph/0609050",
        "url": "https://arxiv.org/abs/math-ph/0609050",
    },
    {
        "key": "pca_basis",
        "term": "PCA Basis (Principal Component Analysis)",
        "short": "PCA Basis",
        "category": "Model & Interpretability",
        "layman": "A classic data-compression rotation that aligns axes with the biggest natural patterns of variation in the fluid data. Because PCA beats native neurons on passive compression here, smooth fluid fields live on shared multi-neuron directions.",
        "expert": "Orthonormal eigenbasis of the Discovery activation covariance matrix fit strictly on non-OOD Discovery tokens; outperforms native Top-K on both 1-step (0.995× vs 1.348×) and 10-step (1.225× vs 1.606×) rollouts.",
        "citation": "sparsity.py (fit_discovery_pca_basis)",
        "url": "https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/blob/main/src/gphyt_interp/sparsity.py",
    },
    {
        "key": "complement_ablation",
        "term": "Complement & Random-K Controls",
        "short": "Complement / Random-K",
        "category": "Model & Interpretability",
        "layman": "Two sanity-check baselines for sparsity: 'Random-K' keeps a random 10% of neurons instead of the strongest 10%, while 'Complement' deletes the top 10% and keeps the weak 90%—proving the strongest neurons carry the real compute.",
        "expert": "Sparsity baselines verifying magnitude ranking: Random-K retains a uniformly random K-subset per token (31.97× NMSE at K=10%), while Complement mean-ablates the top-K coordinates and retains the remaining 1−K fraction (4.70× at K=10%, 23.03× at K=20%).",
        "citation": "Tigges et al. (2026), Goodfire",
        "url": "https://www.goodfire.com/research/neurons-as-an-interpretable-basis",
    },
    {
        "key": "batchtopk_sae",
        "term": "BatchTopK Sparse Autoencoder (SAE)",
        "short": "BatchTopK SAE",
        "category": "Model & Interpretability",
        "layman": "A separate 'translator' neural network trained to unpack GPhyT's 5,120 neurons into 20,480 sparser dictionary concepts (4× wider), with only ~32 concepts active at a time. We benchmark it head-to-head against GPhyT's own raw neurons.",
        "expert": "4×-overcomplete dictionary model (20,480 latents) trained with BatchTopK (k=32/token) over 32,768 Discovery tokens (1,200 steps, 3 seeds × 3 depths = 12 SAEs) and gated at inference by one calibrated global threshold θ shared by all latents (Bussmann et al., 2024, §3.1; not a per-latent JumpReLU SAE). With ~3×10⁻⁵ of the token budget of reference SAEs and >90% dead latents, these SAEs are badly undertrained, so they are a weak baseline (see the audit review).",
        "citation": "Bussmann et al. (2024), arXiv:2412.06410",
        "url": "https://arxiv.org/abs/2412.06410",
    },
    {
        "key": "fvu_l0_dead",
        "term": "FVU, L0, Dead Latents, & Near-Copy Atoms",
        "short": "FVU / L0 / Near-Copies",
        "category": "Model & Interpretability",
        "layman": "Four health scores for an SAE translator: 'FVU' is how much information was lost (lower = better), 'L0' is how many features fire per patch, 'Dead Latents' are unused dictionary slots (over 90% here, a sign of undertraining), and 'Near-Copy Atoms' measures how many SAE features just copy a single native neuron. Exact values are in the SAE results table.",
        "expert": "Total-variance FVU = Σ‖x − x̂‖² / Σᵢ Var(xᵢ) (Fraction of Variance Unexplained relative to a per-feature-mean predictor; not a mean of per-feature FVUs); L0 = mean active latents per token; dead latents = atoms firing on 0 validation tokens; near-copy fraction = share of active atoms with max_n |cos(d_i, e_n)| > 0.80.",
        "citation": "Gao et al. (2024), arXiv:2406.04093",
        "url": "https://arxiv.org/abs/2406.04093",
    },
    {
        "key": "lasso_probe",
        "term": "L1 Lasso Sparse Linear Probe & R²",
        "short": "Lasso Probe (R²)",
        "category": "Model & Interpretability",
        "layman": "A simple linear decoder allowed to read a small team of ~44–76 neurons together instead of just 1 neuron. R² measures how much of the true physics it predicts (1.0 = perfect, 0.0 = no better than guessing the average).",
        "expert": "L1-regularized linear regression predicting each of 12 physical observables from layer post-GELU activations on Held-Out Test (unclipped R² = 1 − SS_res / SS_tot; reaches R² = 0.79–0.83 using 44–64 neurons where single neurons reach 0.15).",
        "citation": "Rosenfeld & Sonnewald (2026), arXiv:2606.11657",
        "url": "https://arxiv.org/abs/2606.11657",
    },
    {
        "key": "leiden_subcircuits",
        "term": "Leiden Subcircuits & Linearized-LN Attribution",
        "short": "Subcircuits / Modes",
        "category": "Model & Interpretability",
        "layman": "A map of which earlier layers feed into a given neuron, grouped into distinct operating 'modes' (clusters) using a graph-clustering algorithm called Leiden—checking if a neuron wears multiple hats or has clean dedicated readers.",
        "expert": "Exact direct residual-stream Taylor attribution through linearized pre-MLP LayerNorm (P = I − (1/d)11^T; the stored reconstruction error |Σ c_u + b − z| reaches 0.078, so the decomposition is approximate in the bfloat16 runs), followed by cosine k-NN Leiden community detection and unbiased `rand20` reader-Gini / tail-narrowing tests.",
        "citation": "Traag et al. (2019), arXiv:1810.08473",
        "url": "https://arxiv.org/abs/1810.08473",
    },
    {
        "key": "recovery_finetune",
        "term": "Recovery Fine-Tuning (R4.2) & Impulse vs. Sustained",
        "short": "Recovery FT / Impulse",
        "category": "Model & Interpretability",
        "layman": "Two follow-up physics tests: 'Recovery FT' briefly retrains a small GPhyT-S model with 90% of neurons switched off to see if it adapts (cutting 10-step rollout error 15.5×!). 'Impulse vs. Sustained' checks whether a single 1-frame kick persists naturally like real momentum vs. pushing continuously like a constant force.",
        "expert": "R4.2 executes 120 AdamW fine-tuning steps on GPhyT-S under live Top-10% per-token masking (`102.14× -> 6.57×` 10-step NMSE); impulse tests apply steering strictly at t=1 and compare step-10 retention across wall-BC RB vs. periodic-BC SF.",
        "citation": "experiments.py (run4_recovery_finetune)",
        "url": "https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/blob/main/src/gphyt_interp/experiments.py",
    },

    # =========================================================================
    # 5. Statistics & Rigor
    # =========================================================================
    {
        "key": "nmse_vrmse",
        "term": "NMSE & VRMSE (Normalized Physics Error)",
        "short": "NMSE / VRMSE",
        "category": "Statistics & Rigor",
        "layman": "Error scores comparing the AI's predicted fluid field to the true simulation, divided by the natural signal strength so different physics domains can be compared fairly. '1.35× NMSE' means 35% more error than the untouched model.",
        "expert": "Official GPhyT active-channel Normalized Mean Squared Error (MSE / (E[y²] + 1e-6)) and Variance-Normalized RMSE (sqrt(MSE / (Var(y) + 1e-6))); reported as ratios relative to intact unablated model error.",
        "citation": "Wiesner et al. (2025), arXiv:2509.13805",
        "url": "https://arxiv.org/abs/2509.13805",
    },
    {
        "key": "spearman_rho",
        "term": "Spearman Rank Correlation (ρ)",
        "short": "Dose ρ",
        "category": "Statistics & Rigor",
        "layman": "Measures whether two things always move in the same order from smallest to largest. ρ = +1.00 means every upward click of the steering dial strictly increases the quantity; ρ = −1.00 means every upward click strictly decreases it (an inverted dial).",
        "expert": "Non-parametric rank-order correlation coefficient ρ ∈ [-1, +1] invariant to monotonic nonlinear rescaling; used for both dose-response monotonicity (H6 C1) and cross-scale trend testing (H3c).",
        "citation": "Spearman's Rank Correlation",
        "url": "https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient",
    },
    {
        "key": "z_score",
        "term": "Effect Size z-score (z_rn, z_rd)",
        "short": "z-score",
        "category": "Statistics & Rigor",
        "layman": "How many standard deviations our steered neuron stands out from the crowd of random placebo neurons (`z_rn`) or random directions (`z_rd`). For example, z = +21.8 means the effect is nearly 22× bigger than the typical spread of random neurons!",
        "expert": "Standardized effect size (Δ_target − mean(Δ_ctrl)) / std(Δ_ctrl) computed at α = +2σ against M = 30–100 norm-matched controls; interpreted alongside exact non-parametric permutation p_perm whenever controls are non-Gaussian.",
        "citation": "stats.py (permutation_test_against_controls)",
        "url": "https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/blob/main/src/gphyt_interp/stats.py",
    },
    {
        "key": "p_perm",
        "term": "Exact Permutation p-value (p_perm)",
        "short": "p_perm",
        "category": "Statistics & Rigor",
        "layman": "A distribution-free chance test: if our neuron beats 100 out of 100 equally strong random neurons, p_perm = (0 + 1) / (100 + 1) = 0.0099—meaning less than a 1% chance of seeing this by luck, without assuming a bell curve!",
        "expert": "Phipson & Smyth (2010) exact Monte Carlo permutation p-value p = (1 + #{|c_i| ≥ |t|}) / (M + 1), which is strictly positive and valid even under severely heavy-tailed or skewed control distributions.",
        "citation": "Phipson & Smyth (2010), DOI:10.2202/1544-6115.1585",
        "url": "https://doi.org/10.2202/1544-6115.1585",
    },
    {
        "key": "shapiro_wilk",
        "term": "Shapiro–Wilk Normality Test (SW p)",
        "short": "Shapiro p",
        "category": "Statistics & Rigor",
        "layman": "Checks whether the random placebo controls actually follow a classic bell curve. When SW p is tiny (like 5.8e-14 on velocity layers), the controls are NOT bell-shaped—so we refuse to trust shortcut bell-curve math and rely strictly on beating all 100 controls.",
        "expert": "Shapiro–Wilk goodness-of-fit test for Gaussianity on the M control shifts; whenever p_SW < 0.05, criterion C2 disables parametric Student-t p-values and enforces strict non-parametric exceedance (`ratio_to_max_control > 1.0`).",
        "citation": "Shapiro & Wilk (1965), Biometrika",
        "url": "https://en.wikipedia.org/wiki/Shapiro%E2%80%93Wilk_test",
    },
    {
        "key": "holm_bonferroni",
        "term": "Holm–Bonferroni Correction (p_adj)",
        "short": "p_adj (Holm)",
        "category": "Statistics & Rigor",
        "layman": "A strict anti-fluke penalty when running many statistical tests at once—preventing us from getting fooled by lucky false positives just because we tested multiple thresholds or neurons.",
        "expert": "Sequentially rejective step-down multiple-testing correction controlling the Family-Wise Error Rate (FWER) strictly across families of hypothesis tests without assuming test independence.",
        "citation": "Holm (1979), Scandinavian Journal of Statistics",
        "url": "https://www.jstor.org/stable/4615733",
    },
    {
        "key": "bootstrap_ci",
        "term": "Trajectory-Clustered Bootstrap 95% CI",
        "short": "95% Traj CI",
        "category": "Statistics & Rigor",
        "layman": "The shaded uncertainty ribbon around our curves, computed by resampling whole separate simulation movies 10,000 times—so error bars stay honest instead of pretending adjacent movie frames are independent.",
        "expert": "Non-parametric cluster bootstrap (B = 10,000 resamples over unique trajectory keys `dataset:traj_id`) reporting empirical 2.5th–97.5th percentile confidence intervals.",
        "citation": "stats.py (paired_bootstrap_ci)",
        "url": "https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/blob/main/src/gphyt_interp/stats.py",
    },
    {
        "key": "mann_whitney_auroc",
        "term": "Mann–Whitney U, AUROC, & Reader Gini",
        "short": "MWU / AUROC / Gini",
        "category": "Statistics & Rigor",
        "layman": "Three fairness tests used to check if single neurons are readable: AUROC asks how well a simple threshold rule predicts when a neuron fires (0.5 = coin flip, 1.0 = perfect); Reader Gini checks if only a few upstream parts drive it; Mann–Whitney U compares independent native vs. random groups without bias.",
        "expert": "Unpaired rank-sum Mann–Whitney U test comparing independent `rand20` native vs. random-direction populations on held-out 2-observable detection rule AUROC and attribution-share Gini inequality; eliminating selection bias showed both are statistically null.",
        "citation": "subcircuits.py & eval_descriptions.py",
        "url": "https://en.wikipedia.org/wiki/Mann%E2%80%93Whitney_U_test",
    },
    {
        "key": "kurtosis",
        "term": "Excess Kurtosis & Lie-Exp SO(d) Rotation",
        "short": "Kurtosis / Lie Rotation",
        "category": "Statistics & Rigor",
        "layman": "Kurtosis measures 'spikiness'—how often a neuron stays quiet near zero and suddenly fires sharply for rare events (a normal bell curve has excess kurtosis 0; Layer-0 GPhyT neurons average 63!). Lie-Exp rotation tests if maximizing spikiness recovers native neurons (it didn't: 0% aligned).",
        "expert": "Fourth standardized cumulant E[(x−μ)^4]/σ^4 − 3; H2b optimizes an orthogonal rotation R = exp(A − A^T) ∈ SO(128) to maximize kurtosis and measures Hungarian cosine alignment against 1,000 null random orthogonal matrices.",
        "citation": "sparsity.py (run_cayley_rotational_recovery)",
        "url": "https://github.com/BurnyCoder/general-physics-transformer-neuron-interpretability/blob/main/src/gphyt_interp/sparsity.py",
    },
    {
        "key": "preregistration",
        "term": "Preregistration & Zero Data Leakage",
        "short": "Preregistered",
        "category": "Statistics & Rigor",
        "layman": "Writing down all hypotheses, scoring metrics, and pass/fail rules publicly BEFORE running any experiments—like calling your shot in pool before taking it so you cannot move the goalposts afterward.",
        "expert": "Six hypotheses (H1–H6), falsification thresholds, and split protocols locked in `reports/preregistration.md` prior to Run 0; all post-hoc explorations and audit fixes are logged transparently in Appendix C.",
        "citation": "Lipton & Steinhardt (2018), arXiv:1807.03341",
        "url": "https://arxiv.org/abs/1807.03341",
    },
]


def get_glossary_entries() -> List[Dict[str, Any]]:
    """Return a clean copy of all glossary entries in canonical category order."""
    return [dict(e) for e in GLOSSARY_ENTRIES]


def export_glossary_json(out_path: Path) -> Path:
    """Export strict RFC 8259 JSON bundle for interactive inline tooltips & searchable site glossary."""
    payload = {
        "categories": list(GLOSSARY_CATEGORIES),
        "n_terms": len(GLOSSARY_ENTRIES),
        "entries": get_glossary_entries(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(out_path)
    return out_path


def export_glossary_markdown(out_path: Path) -> Path:
    """Export the full categorized Layman & Expert glossary to `docs/glossary.md`."""
    lines: List[str] = [
        "# Glossary of Physics, Interpretability, & Statistical Terms (Layman & Expert)",
        "",
        "> Auto-generated deterministically from `src/gphyt_interp/glossary.py` via `scripts/generate_artifacts.py`.",
        "> Every jargon term mentioned across the [Interactive Steering Lab](https://burnycoder.github.io/general-physics-transformer-neuron-interpretability/), `README.md`, and `reports/paper.pdf` is explained below in **both plain English (no physics or ML background required)** and **precise technical terms with primary citations**.",
        "",
    ]
    for cat in GLOSSARY_CATEGORIES:
        cat_items = [e for e in GLOSSARY_ENTRIES if e["category"] == cat]
        if not cat_items:
            continue
        lines.append(f"## {cat} ({len(cat_items)} terms)")
        lines.append("")
        lines.append("| Term | Layman Explanation (Plain English) | Expert Definition & Source |")
        lines.append("| :--- | :--- | :--- |")
        for e in cat_items:
            cite = f" ([{e['citation']}]({e['url']}))" if e.get("url") else (f" ({e['citation']})" if e.get("citation") else "")
            term_s = str(e["term"]).replace("|", "\\|")
            lay_s = str(e["layman"]).replace("|", "\\|")
            exp_s = (str(e["expert"]) + cite).replace("|", "\\|")
            lines.append(f"| **{term_s}** | {lay_s} | {exp_s} |")
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(out_path)
    return out_path


def _tex_safe(text: str) -> str:
    """Convert Unicode symbols and LaTeX specials into clean pdflatex-safe text."""
    repl = [
        ("\\", "\\textbackslash{}"),
        ("&", "\\&"),
        ("%", "\\%"),
        ("$", "\\$"),
        ("#", "\\#"),
        ("_", "\\_"),
        ("{", "\\{"),
        ("}", "\\}"),
        ("~", "\\textasciitilde{}"),
        ("^", "\\textasciicircum{}"),
        ("—", "---"),
        ("–", "--"),
        ("−", "-"),
        ("×", "$\\times$"),
        ("·", "$\\cdot$"),
        ("±", "$\\pm$"),
        ("≤", "$\\le$"),
        ("≥", "$\\ge$"),
        ("≠", "$\\ne$"),
        ("∈", "$\\in$"),
        ("→", "$\\to$"),
        ("↔", "$\\leftrightarrow$"),
        ("↑", "up"),
        ("↓", "down"),
        ("↺", "CCW"),
        ("↻", "CW"),
        ("½", "1/2"),
        ("²", "$^2$"),
        ("α", "$\\alpha$"),
        ("β", "$\\beta$"),
        ("γ", "$\\gamma$"),
        ("δ", "$\\delta$"),
        ("Δ", "$\\Delta$"),
        ("θ", "$\\theta$"),
        ("μ", "$\\mu$"),
        ("ρ", "$\\rho$"),
        ("σ", "$\\sigma$"),
        ("Σ", "$\\Sigma$"),
        ("Φ", "$\\Phi$"),
        ("ω", "$\\omega$"),
        ("Ω", "$\\Omega$"),
        ("∂", "$\\partial$"),
        ("∇", "$\\nabla$"),
        ("∫", "$\\int$"),  # U+222B is not set up in pdflatex's utf8 inputenc
        ("‖", "$\\|$"),  # \| is a math-mode command; in text mode pdflatex raises "Missing $ inserted"
        ("x̂", "$\\hat{x}$"),  # x + U+0302 combining circumflex (pdflatex has no glyph for the combining mark)
        ("⁻⁵", "$^{-5}$"),  # superscript minus/five (U+207B, U+2075) are not set up in pdflatex's utf8 inputenc
        ("ᵢ", "$_i$"),  # subscript i (U+1D62), same reason
        ("⊙", "$\\odot$"),
        ("…", "\\ldots{}"),
        ("`", ""),
    ]
    out = text
    for old, new in repl:
        out = out.replace(old, new)
    return out


def export_glossary_latex(out_path: Path) -> Path:
    """Export a clean multi-page/compact LaTeX appendix glossary table (`reports/tables/tab_glossary.tex`)."""
    lines: List[str] = [
        "% Auto-generated by scripts/generate_artifacts.py from src/gphyt_interp/glossary.py — DO NOT HAND-EDIT",
        "\\begin{longtable}{@{}p{0.21\\linewidth}p{0.37\\linewidth}p{0.37\\linewidth}@{}}",
        "\\caption{\\textbf{Glossary of physics, interpretability, and statistical terms (Layman and Expert definitions).}}\\label{tab:glossary} \\\\",
        "\\toprule",
        "\\textbf{Term} & \\textbf{Plain-Language (Layman) Explanation} & \\textbf{Technical (Expert) Definition} \\\\",
        "\\midrule",
        "\\endfirsthead",
        "\\multicolumn{3}{@{}l@{}}{\\textit{Table~\\ref{tab:glossary} (continued)}} \\\\",
        "\\toprule",
        "\\textbf{Term} & \\textbf{Plain-Language (Layman) Explanation} & \\textbf{Technical (Expert) Definition} \\\\",
        "\\midrule",
        "\\endhead",
        "\\bottomrule",
        "\\endfoot",
    ]
    for cat in GLOSSARY_CATEGORIES:
        cat_items = [e for e in GLOSSARY_ENTRIES if e["category"] == cat]
        if not cat_items:
            continue
        lines.append(
            f"\\multicolumn{{3}}{{@{{}}l@{{}}}}{{\\textbf{{\\textit{{{_tex_safe(cat)}}}}}}} \\\\"
        )
        lines.append("\\midrule")
        for e in cat_items:
            t = _tex_safe(str(e["term"]))
            l_txt = _tex_safe(str(e["layman"]))
            e_txt = _tex_safe(str(e["expert"]))
            lines.append(f"\\textbf{{{t}}} & {l_txt} & {e_txt} \\\\[2pt]")
        lines.append("\\midrule")
    # Remove trailing midrule before end
    if lines[-1] == "\\midrule":
        lines.pop()
    lines.append("\\end{longtable}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    return out_path
