"""
Shared plain-English & expert metadata, featured steering roster, and exact 2D field extractors.

Global context:
    Acts as the single source of truth shared between:
      1. `steering_viz_data.py` (GPU multi-alpha sweep recorder & compact web pack exporter)
      2. `steering_plots.py` (redesigned publication cards, layman guide, and sweep GIFs)
      3. `steering_server.py` (optional local live-GPU FastAPI steering server)
      4. `site/steering_lab.js` (interactive GitHub Pages Steering Lab, via exported JSON)

    Centralizing plain-English physical metaphors, visual reading keys, tank geometry
    annotations, and exact observable extractors guarantees that static figures,
    the paper, and the interactive website stay 100% scientifically consistent
    with `gphyt_interp.observables.compute_pixel_observables`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from gphyt_interp.observables import compute_pixel_observables


# Default 13-point genuine GPhyT-XL steering ladder spanning both the preregistered
# audited operating regime ([-3, +3] sigma, with +/-2 sigma highlighted) and an
# extended visual-demonstration regime so users can interactively dial effects up/down.
DEFAULT_SWEEP_ALPHAS: Tuple[float, ...] = (
    -12.0,
    -8.0,
    -5.0,
    -3.0,
    -2.0,
    -1.0,
    0.0,
    1.0,
    2.0,
    3.0,
    5.0,
    8.0,
    12.0,
)

AUDITED_OPERATING_ALPHA: float = 2.0


# Ordered showcase roster of the 8 most scientifically interesting verified neurons
# spanning all four discovered causal control families in GPhyT-XL.
FEATURED_STEERING_NEURONS: Tuple[Dict[str, Any], ...] = (
    {
        "layer": 31,
        "neuron": 213,
        "observable": "vel_y",
        "nickname": "Up / Down Elevator Dial",
        "short_tag": "Output Vertical Flow",
        "category": "Velocity Actuator (Amended Post-Hoc H6 Pass; Literal: Fail)",
        "flagship": True,
        "summary_layman": (
            "Pushes fluid straight UP when turned positive (+) and straight DOWN when turned "
            "negative (−)."
        ),
        "summary_expert": (
            "Output-block amended post-hoc H6 pass (literal preregistration: fail on C2 only) (L31); "
            "1-step 100% patch locality is architecturally expected at L31, while step-3 retains 36.9% in the 4x4 halo."
        ),
    },
    {
        "layer": 26,
        "neuron": 3317,
        "observable": "vel_x",
        "nickname": "Deep Left / Right Wind Dial",
        "short_tag": "5-Layers-Deep Horizontal Flow",
        "category": "Deep Velocity Actuator (Amended Post-Hoc H6 Pass; Literal: Fail)",
        "flagship": True,
        "summary_layman": (
            "Sits 5 full layers deep inside the AI brain and still pushes fluid cleanly sideways: "
            "turning it UP pushes flow LEFT (←); turning it DOWN pushes flow RIGHT (→)."
        ),
        "summary_expert": (
            "Deep-interior amended post-hoc H6 pass (literal preregistration: fail on C2; C4 passes by a 0.0002 margin) 5 transformer blocks before output: "
            "60.0% 1-step and 28.7% step-3 locality, signed ablation z=+26.5, zero-shot OOD z=-8.95."
        ),
    },
    {
        "layer": 26,
        "neuron": 3787,
        "observable": "vorticity",
        "nickname": "Counter-Clockwise Swirl Dial",
        "short_tag": "5-Layers-Deep Spin (↺)",
        "category": "Deep Vorticity Actuator (Post-Hoc 'Broadcast' Category; Not an H6 Pass)",
        "flagship": True,
        "summary_layman": (
            "Acts like an invisible swirl spoon 5 layers deep: turning it UP biases fluid toward "
            "counter-clockwise spinning (↺); turning it DOWN biases it clockwise (↻)."
        ),
        "summary_expert": (
            "Deep Layer-26 vorticity actuator passing C1/C2/C3/C5 against Gaussian random controls "
            "(Shapiro-Wilk p=0.48), 36.1% 1-step locality, zero-shot OOD z=+11.97; forms an opposing pair with L26 N886."
        ),
    },
    {
        "layer": 9,
        "neuron": 4765,
        "observable": "temporal_rate",
        "nickname": "Simulation Clock Speed Dial",
        "short_tag": "23-Layers-Deep Playback Speed",
        "category": "Global Simulation-Clock Dial (C1/C2/C3/C5)",
        "flagship": True,
        "summary_layman": (
            "Controls how fast the whole simulation's clock ticks from frame to frame — like a "
            "video playback speed knob! Turning it UP speeds motion up (»); turning it DOWN slows it down («)."
        ),
        "summary_expert": (
            "Early Layer-9 global dt dial 23 blocks before output passing C1/C2/C3 and both C5 tests "
            "against Gaussian controls (Shapiro-Wilk p=0.84), specificity 13.23, uniform domain broadcast (12.2%), OOD z=+7.28."
        ),
    },
    {
        "layer": 26,
        "neuron": 886,
        "observable": "vorticity",
        "nickname": "Clockwise Swirl Twin Dial",
        "short_tag": "Opposing Spin Twin (↻)",
        "category": "Deep Vorticity Actuator (Post-Hoc 'Broadcast' Category; Not an H6 Pass)",
        "flagship": False,
        "summary_layman": (
            "The mirror-image partner of L26 N3787: turning it UP spins fluid CLOCKWISE (↻), "
            "and firing both twins together gives a pair additivity of 0.995 (descriptive; no null distribution)."
        ),
        "summary_expert": (
            "Opposing Layer-26 vorticity unit (z_rn=-14.62, Gaussian controls SW p=0.39, 51.2% 1-step / "
            "30.5% step-3 locality); combines with L26 N3787 at 0.995 pair additivity."
        ),
    },
    {
        "layer": 31,
        "neuron": 445,
        "observable": "vel_x",
        "nickname": "Output Left / Right Wind Dial",
        "short_tag": "Output Horizontal Flow",
        "category": "Velocity Actuator (Amended Post-Hoc H6 Pass; Literal: Fail)",
        "flagship": False,
        "summary_layman": (
            "An output-layer horizontal push dial orthogonal to L31 N213: turning it UP pushes "
            "fluid RIGHT (→), and the same push also appears on the held-out astrophysics (TRL) clouds."
        ),
        "summary_expert": (
            "Output-block amended post-hoc H6 pass (literal preregistration: fail) acting on u_x (z_rn=+13.75, z_rd=+10.03, step-3 locality "
            "15.4%, zero-shot OOD z=+14.58)."
        ),
    },
    {
        "layer": 9,
        "neuron": 1899,
        "observable": "temporal_rate",
        "nickname": "Twin Simulation Clock Dial",
        "short_tag": "Partner Playback-Speed Knob",
        "category": "Global Simulation-Clock Dial (C1/C2/C3/C5)",
        "flagship": False,
        "summary_layman": (
            "Partner clock neuron in Layer 9 that also dials simulation speed up (») or down («) "
            "across the entire tank and tracks physical time-stride size monotonically."
        ),
        "summary_expert": (
            "Partner Layer-9 dt unit (z_rn=+12.94, specificity 13.78, Gaussian controls SW p=0.97, "
            "OOD z=+6.35, 0.945 additivity with L9 N4765, monotonic analytical dt swing +1.089 -> -0.067)."
        ),
    },
    {
        "layer": 8,
        "neuron": 1368,
        "observable": "kinetic_energy",
        "nickname": "Flow Energy Brake Dial",
        "short_tag": "Early-Layer Speed/Energy Brake",
        "category": "Early Global Energy Dial (Monotonic Partial)",
        "flagship": False,
        "summary_layman": (
            "An early-layer energy brake: turning it UP calms down overall fluid motion energy; "
            "turning it DOWN boosts fluid speed and vigor across the tank."
        ),
        "summary_expert": (
            "Early Layer-8 kinetic-energy dial (rho=-1.00, z_rn=-6.30, global broadcast 15.7% locality); "
            "included as an honest partial/early-layer comparison alongside strict H6 passes."
        ),
    },
)


# Extra scenes exported for flagship neurons so users can compare in-distribution vs zero-shot OOD physics.
FLAGSHIP_EXTRA_SCENES: Tuple[str, ...] = (
    "shear_flow",
    "turbulent_radiative_layer_2D",
)


# Plain-English & expert visual reading guides for every tracked observable.
OBSERVABLE_GUIDES: Dict[str, Dict[str, Any]] = {
    "vel_y": {
        "layman_name": "Up / Down Flow Speed",
        "expert_name": "Vertical Velocity (u_y)",
        "symbol": "u_y",
        "formula": "u_y (channel 4, vertical y-axis)",
        "unit_label": "normalized vertical speed",
        "colormap": "RdBu_r",
        "signed": True,
        "overlay_style": "quiver_y",
        "pos_label": "Red (+): Fluid rising UP ↑",
        "zero_label": "White (0): No vertical motion",
        "neg_label": "Blue (−): Fluid sinking DOWN ↓",
        "how_to_read_layman": (
            "Think of water boiling in a tank heated from below. Red spots are plumes rising UP (↑); "
            "blue spots are currents sinking DOWN (↓). Watch the arrows and the 1D slice curve below: "
            "lifting the solid curve above the dashed line means fluid is moving faster UPWARD everywhere."
        ),
        "how_to_read_expert": (
            "Displays normalized model-coordinate vertical velocity u_y along the y-axis (dim -1, 128 px). "
            "Dashed contours trace alpha=0 iso-levels; delta quiver arrows show (u_steered - u_base) displacement."
        ),
        "steer_pos_effect": "pushes fluid UPWARD (↑) — red rising plumes brighten & 1D curve shifts UP",
        "steer_neg_effect": "pushes fluid DOWNWARD (↓) — blue sinking currents deepen & 1D curve shifts DOWN",
    },
    "vel_x": {
        "layman_name": "Left / Right Flow Speed",
        "expert_name": "Horizontal Velocity (u_x)",
        "symbol": "u_x",
        "formula": "u_x (channel 3, horizontal x-axis)",
        "unit_label": "normalized horizontal speed",
        "colormap": "RdBu_r",
        "signed": True,
        "overlay_style": "quiver_x",
        "pos_label": "Red (+): Fluid flowing RIGHT →",
        "zero_label": "White (0): No horizontal motion",
        "neg_label": "Blue (−): Fluid flowing LEFT ←",
        "how_to_read_layman": (
            "Read this like a wind map inside the tank. Red means fluid is moving RIGHT (→); blue means "
            "fluid is moving LEFT (←). Watch the horizontal push arrows and the overlapped 1D slice curve "
            "shift cleanly above or below the unsteered dashed baseline."
        ),
        "how_to_read_expert": (
            "Displays normalized model-coordinate horizontal velocity u_x along the x-axis (dim -2, 256 px). "
            "Signed difference maps and horizontal delta-quiver vectors isolate coherent directional forcing."
        ),
        "steer_pos_effect": "pushes fluid RIGHTWARD (→) — red rightward flow strengthens & 1D curve shifts UP",
        "steer_neg_effect": "pushes fluid LEFTWARD (←) — blue leftward flow strengthens & 1D curve shifts DOWN",
    },
    "vorticity": {
        "layman_name": "Local Spin / Swirl (Pinwheel Test)",
        "expert_name": "Vorticity (ω = ∂u_y/∂x − ∂u_x/∂y)",
        "symbol": "ω",
        "formula": "ω = ∂u_y/∂x − ∂u_x/∂y (central diff)",
        "unit_label": "normalized spin rate",
        "colormap": "RdBu_r",
        "signed": True,
        "overlay_style": "curl_swirl",
        "pos_label": "Red (+): Counter-clockwise spin ↺",
        "zero_label": "White (0): Flowing straight (no spin)",
        "neg_label": "Blue (−): Clockwise spin ↻",
        "how_to_read_layman": (
            "Imagine dropping tiny pinwheels into the fluid. Red regions spin a pinwheel COUNTER-CLOCKWISE (↺); "
            "blue regions spin it CLOCKWISE (↻). Because turbulent swirl has fine ripples, look at the "
            "overlapped 1D profile, histogram mean marker, and Δ map vs. Random Control to see the whole tank "
            "bias cleanly toward ↺ or ↻ spin."
        ),
        "how_to_read_expert": (
            "Displays finite-difference curl ω = ∂_x u_y − ∂_y u_x in standard (x-right, y-up) coordinates "
            "(positive ω = CCW curl ↺). Because turbulent ω is near zero-mean globally, mean shift + delta-curl "
            "vs. norm-matched random controls highlight coherent net circulation injection."
        ),
        "steer_pos_effect": "adds COUNTER-CLOCKWISE swirl (↺) — mean spin & histogram shift RIGHT (+ω)",
        "steer_neg_effect": "adds CLOCKWISE swirl (↻) — mean spin & histogram shift LEFT (−ω)",
    },
    "temporal_rate": {
        "layman_name": "Simulation Clock Speed (Frame-to-Frame Motion)",
        "expert_name": "Temporal Rate (‖X_t − X_{t−1}‖_RMS)",
        "symbol": "‖Δ_t X‖",
        "formula": "sqrt(mean((X_t − X_{t−1})²)) across 5 channels",
        "unit_label": "frame-to-frame change",
        "colormap": "inferno",
        "signed": False,
        "overlay_style": "motion_trail",
        "pos_label": "Bright Yellow: Fast motion between frames (»)",
        "zero_label": "Purple: Moderate evolution",
        "neg_label": "Black (0): Almost frozen / slow-motion («)",
        "how_to_read_layman": (
            "Measures how much each spot changed since the previous snapshot — like a video playback speed meter! "
            "Brighter yellow means plumes evolved FASTER in one step (fast-forward »); darker means slower "
            "(slow-motion «). Try Ghost Overlay or Motion Contours to watch steered plume edges jump further ahead "
            "or lag behind the unsteered plume."
        ),
        "how_to_read_expert": (
            "Displays pixelwise RMS state increment ‖X_t − X_{t−1}‖_RMS (exact observable targeted by L9 clock dials, "
            "NOT static speed |u|). Overlaid density/velocity contours at t−1 vs. t reveal physical phase advance/lag."
        ),
        "steer_pos_effect": "SPEEDS UP the simulation clock (») — frame-to-frame change brightens everywhere",
        "steer_neg_effect": "SLOWS DOWN the simulation clock («) — frame-to-frame change dims (slow-motion)",
    },
    "kinetic_energy": {
        "layman_name": "Flow Energy / Motion Strength",
        "expert_name": "Kinetic Energy (½(u_x² + u_y²))",
        "symbol": "KE",
        "formula": "0.5 * (u_x² + u_y²)",
        "unit_label": "normalized energy",
        "colormap": "magma",
        "signed": False,
        "overlay_style": "speed_arrows",
        "pos_label": "Bright Yellow: Fast, energetic jet (high energy)",
        "zero_label": "Magenta: Moderate flow",
        "neg_label": "Black (0): Calm / still water",
        "how_to_read_layman": (
            "Shows how energetically the fluid is moving regardless of direction (combining both horizontal and "
            "vertical speed). Bright yellow zones are fast rushing currents; dark zones are calm water."
        ),
        "how_to_read_expert": (
            "Displays specific kinetic energy ½(u_x² + u_y²) in normalized model coordinates. "
            "Notice L8 N1368 has negative slope (ρ = −1.00): positive α damps energy while negative α boosts it."
        ),
        "steer_pos_effect": "BOOSTS overall fluid energy — currents glow brighter & move faster",
        "steer_neg_effect": "BRAKES / CALMS overall fluid energy — currents dim & slow down",
    },
    "enstrophy": {
        "layman_name": "Total Swirling Intensity (Both ↺ and ↻)",
        "expert_name": "Enstrophy (½ω²)",
        "symbol": "½ω²",
        "formula": "0.5 * (∂u_y/∂x − ∂u_x/∂y)²",
        "unit_label": "squared spin intensity",
        "colormap": "magma",
        "signed": False,
        "overlay_style": "curl_swirl",
        "pos_label": "Bright Yellow: Intense spinning vortex",
        "zero_label": "Purple: Mild eddies",
        "neg_label": "Black (0): Smooth, non-swirling flow",
        "how_to_read_layman": (
            "Measures how strongly the fluid is swirling in EITHER direction (clockwise or counter-clockwise). "
            "Bright ribbons mark sharp spinning shear sheets and vortex cores."
        ),
        "how_to_read_expert": (
            "Displays local enstrophy ½ω² measuring rotational energy density independent of spin sign."
        ),
        "steer_pos_effect": "increases overall vortex & swirling intensity",
        "steer_neg_effect": "damps / smooths out swirling vortices",
    },
    "abs_divergence": {
        "layman_name": "Squeezing & Expanding Rate",
        "expert_name": "Abs Divergence (|∂u_x/∂x + ∂u_y/∂y|)",
        "symbol": "|∇·u|",
        "formula": "|∂u_x/∂x + ∂u_y/∂y|",
        "unit_label": "compression/expansion rate",
        "colormap": "viridis",
        "signed": False,
        "overlay_style": "speed_arrows",
        "pos_label": "Bright Yellow: Strong squeezing/expansion",
        "zero_label": "Teal: Mild divergence",
        "neg_label": "Dark Purple (0): Incompressible flow",
        "how_to_read_layman": (
            "Measures where fluid is locally bunching together (compressing) or spreading apart (expanding). "
            "In nearly incompressible water convection this stays tiny near zero."
        ),
        "how_to_read_expert": (
            "Displays |∇·u| magnitude in model coordinates; diagnostic for compressibility / mass-conservation violation."
        ),
        "steer_pos_effect": "increases local velocity divergence/convergence magnitude",
        "steer_neg_effect": "reduces local divergence magnitude",
    },
    "buoyancy_flux": {
        "layman_name": "Heat / Buoyancy Rising Power",
        "expert_name": "Buoyancy Flux (ρ · u_y)",
        "symbol": "ρ u_y",
        "formula": "density_or_buoyancy * u_y",
        "unit_label": "buoyancy transport",
        "colormap": "RdBu_r",
        "signed": True,
        "overlay_style": "quiver_y",
        "pos_label": "Red (+): Buoyant plume rising ↑",
        "zero_label": "White (0): Neutral transport",
        "neg_label": "Blue (−): Opposing buoyancy motion ↓",
        "how_to_read_layman": (
            "Combines how light/warm a pocket of fluid is with how fast it is rising — measuring how much "
            "heat energy is being carried upward."
        ),
        "how_to_read_expert": "Displays local vertical buoyancy transport product ρ · u_y.",
        "steer_pos_effect": "increases upward buoyancy transport",
        "steer_neg_effect": "decreases upward buoyancy transport",
    },
    "grad_pressure": {
        "layman_name": "Pressure Steepness (Push Force)",
        "expert_name": "Pressure Gradient Magnitude (|∇p|)",
        "symbol": "|∇p|",
        "formula": "sqrt((∂p/∂x)² + (∂p/∂y)²)",
        "unit_label": "pressure force slope",
        "colormap": "viridis",
        "signed": False,
        "overlay_style": "speed_arrows",
        "pos_label": "Bright Yellow: Steep pressure cliff",
        "zero_label": "Teal: Gentle slope",
        "neg_label": "Dark Purple (0): Flat uniform pressure",
        "how_to_read_layman": (
            "Shows where pressure changes sharply from one spot to the next — steep pressure cliffs push fluid rapidly."
        ),
        "how_to_read_expert": "Displays Euclidean pressure gradient norm |∇p|.",
        "steer_pos_effect": "steepens local pressure gradients",
        "steer_neg_effect": "flattens local pressure gradients",
    },
    "shock_index": {
        "layman_name": "Shockwave Sharpness",
        "expert_name": "Shock Index (ReLU(−∇·u) · |∇p|)",
        "symbol": "S_shock",
        "formula": "max(0, −∇·u) · |∇p|",
        "unit_label": "shock intensity",
        "colormap": "inferno",
        "signed": False,
        "overlay_style": "speed_arrows",
        "pos_label": "Bright Yellow: Sharp compressive shock front",
        "zero_label": "Purple: Weak compression",
        "neg_label": "Black (0): Smooth subsonic flow",
        "how_to_read_layman": (
            "Highlights sudden supersonic compression fronts where fluid piles up abruptly."
        ),
        "how_to_read_expert": "Displays compressive shock indicator ReLU(−∇·u)·|∇p|.",
        "steer_pos_effect": "sharpens compressive shock fronts",
        "steer_neg_effect": "softens compressive fronts",
    },
    "high_freq_energy": {
        "layman_name": "Fine-Scale Ripple / Roughness",
        "expert_name": "High-Frequency Laplacian Energy",
        "symbol": "‖∇²X‖²",
        "formula": "(∇²u_x)² + (∇²u_y)² + (∇²p)²",
        "unit_label": "fine-scale roughness",
        "colormap": "magma",
        "signed": False,
        "overlay_style": "speed_arrows",
        "pos_label": "Bright Yellow: Sharp fine-scale ripples",
        "zero_label": "Purple: Moderate detail",
        "neg_label": "Black (0): Smooth broad flow",
        "how_to_read_layman": (
            "Measures how sharp and finely textured the fluid edges are vs. how blurry and smooth they look."
        ),
        "how_to_read_expert": "Displays discrete 5-point Laplacian roughness energy across (u_x, u_y, p).",
        "steer_pos_effect": "sharpens fine-scale spatial texture",
        "steer_neg_effect": "smooths out fine-scale ripples",
    },
}


# Physical scene guides describing tank geometry, boundaries, and contour auxiliary channel.
DATASET_SCENE_GUIDES: Dict[str, Dict[str, Any]] = {
    "rayleigh_benard": {
        "layman_name": "Heated Tank Convection Plumes",
        "expert_name": "Rayleigh–Bénard Convection (In-Distribution, Wall BC)",
        "short_label": "Convection Plumes (ID)",
        "regime": "in_distribution",
        "x_label": "Tank Width (x) — periodic left/right",
        "y_label": "Tank Height (y)",
        "bottom_note": "Hot Bottom Wall (heat rises ↑)",
        "top_note": "Cold Top Wall (cool sinks ↓)",
        "structure_channel": 1,  # Active buoyancy/density channel shows crisp thermal plumes
        "structure_name": "Thermal Plume (density/buoyancy)",
        "description_layman": (
            "A rectangular fluid tank heated from the bottom and cooled at the top — just like a pot of "
            "simmering water or rising storm clouds."
        ),
    },
    "shear_flow": {
        "layman_name": "Swirling Shear Billows",
        "expert_name": "Kelvin–Helmholtz Shear Flow (In-Distribution, Periodic BC)",
        "short_label": "Shear Billows (ID)",
        "regime": "in_distribution",
        "x_label": "Channel Length (x) — periodic",
        "y_label": "Channel Height (y) — periodic",
        "bottom_note": "Periodic Boundary (wraps seamlessly)",
        "top_note": "Periodic Boundary (wraps seamlessly)",
        "structure_channel": 3,  # Channel 1 is inactive in shear_flow; vel_x shows crisp shear layers!
        "structure_name": "Shear Layer (horizontal velocity u_x)",
        "description_layman": (
            "Two layers of fluid sliding past each other in opposite directions, curling up into classic "
            "ocean-wave / cloud-like Kelvin–Helmholtz swirling billows."
        ),
    },
    "turbulent_radiative_layer_2D": {
        "layman_name": "Astrophysical Cooling Cloud (Physics GPhyT Never Trained On)",
        "expert_name": "Turbulent Radiative Mixing Layer (OOD: absent from GPhyT training; pilot-screened)",
        "short_label": "Astrophysics Cloud (Zero-Shot OOD)",
        "regime": "ood_physics",
        "x_label": "Streamwise Axis (x)",
        "y_label": "Mixing Layer Height (y)",
        "bottom_note": "Cold Dense Gas Cloud",
        "top_note": "Hot Galactic Wind",
        "structure_channel": 1,  # Active density shows crisp interstellar cloud boundary
        "structure_name": "Gas Cloud Boundary (density ρ)",
        "description_layman": (
            "Hot galactic wind blowing across a cold dense gas cloud in space. This neuron was NEVER "
            "shown astrophysics during discovery — proving the physical control dial transfers zero-shot!"
        ),
    },
}


def get_observable_guide(obs: str) -> Dict[str, Any]:
    """Return the reading guide dictionary for `obs`, falling back gracefully if unknown."""
    if obs in OBSERVABLE_GUIDES:
        return dict(OBSERVABLE_GUIDES[obs])
    return {
        "layman_name": obs.replace("_", " ").title(),
        "expert_name": obs,
        "symbol": obs,
        "formula": obs,
        "unit_label": "normalized units",
        "colormap": "magma",
        "signed": False,
        "overlay_style": "speed_arrows",
        "pos_label": "High value",
        "zero_label": "Medium",
        "neg_label": "Low value",
        "how_to_read_layman": f"Spatial heatmap of {obs.replace('_', ' ')} across the fluid domain.",
        "how_to_read_expert": f"Pixelwise observable '{obs}' computed in GPhyT model coordinates.",
        "steer_pos_effect": f"increases {obs.replace('_', ' ')}",
        "steer_neg_effect": f"decreases {obs.replace('_', ' ')}",
    }


def get_scene_guide(dataset_name: str) -> Dict[str, Any]:
    """Return the tank geometry & plain-English scene guide for `dataset_name`."""
    if dataset_name in DATASET_SCENE_GUIDES:
        return dict(DATASET_SCENE_GUIDES[dataset_name])
    return {
        "layman_name": dataset_name.replace("_", " ").title(),
        "expert_name": dataset_name,
        "short_label": dataset_name,
        "regime": "unknown",
        "x_label": "Domain x",
        "y_label": "Domain y",
        "bottom_note": "Bottom Edge",
        "top_note": "Top Edge",
        "structure_channel": 3,
        "structure_name": "Flow Field",
        "description_layman": f"2D fluid simulation from {dataset_name}.",
    }


def describe_neuron_polarity(obs: str, slope_sign: float) -> Dict[str, str]:
    """Return plain-English statements of what turning alpha UP (+) vs DOWN (−) does for this neuron."""
    guide = get_observable_guide(obs)
    if slope_sign >= 0:
        return {
            "polarity": "positive",
            "alpha_pos_text": f"Turning α UP (+) {guide['steer_pos_effect']}.",
            "alpha_neg_text": f"Turning α DOWN (−) {guide['steer_neg_effect']}.",
            "short_direction": f"+α increases {guide['layman_name']}",
        }
    return {
        "polarity": "negative",
        "alpha_pos_text": f"Turning α UP (+) {guide['steer_neg_effect']} (inverted knob).",
        "alpha_neg_text": f"Turning α DOWN (−) {guide['steer_pos_effect']} (inverted knob).",
        "short_direction": f"+α decreases {guide['layman_name']} (inverted dial)",
    }


def extract_observable_2d_field(
    frame: np.ndarray,
    obs: str,
    prev_frame: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute the exact 2D pixelwise map `(X, Y)` for `obs` matching `compute_pixel_observables`.

    Local explanation:
        Accepts a single 5-channel frame `(X, Y, 5)` (or rollout `(T, X, Y, 5)` with
        optional `prev_frame` of shape `(X, Y, 5)` or `(T, X, Y, 5)`), delegates directly
        to `gphyt_interp.observables.compute_pixel_observables`, and returns a NumPy
        `float32` array of shape `(X, Y)` or `(T, X, Y)`. In particular, for
        `temporal_rate` this computes the true frame-to-frame RMS change
        `||frame[t] - prev_frame[t]||_RMS` rather than falling back to static speed.
    """
    arr = np.asarray(frame, dtype=np.float32)
    is_single = arr.ndim == 3
    if is_single:
        # (1, 1, X, Y, 5)
        x_t = torch.from_numpy(arr[None, None, ...])
        prev_t = torch.from_numpy(np.asarray(prev_frame, dtype=np.float32)[None, None, ...]) if prev_frame is not None else None
        out = compute_pixel_observables(x_t, prev_frame=prev_t)[obs][0, 0].numpy()
        return out.astype(np.float32)

    if arr.ndim != 4:
        raise ValueError(f"Expected frame shape (X, Y, 5) or (T, X, Y, 5); got {arr.shape}")

    # Multi-step rollout `(T, X, Y, 5)`: when `prev_frame` is supplied as the last
    # input frame `(X, Y, 5)`, compute step-by-step exact `prev` so `temporal_rate` at t=0
    # compares frame 0 against `prev_frame`, and frame t>=1 against frame t-1!
    t_len = arr.shape[0]
    if obs == "temporal_rate" and prev_frame is not None:
        p_arr = np.asarray(prev_frame, dtype=np.float32)
        if p_arr.ndim == 3:
            seq = np.concatenate([p_arr[None, ...], arr], axis=0)  # (T+1, X, Y, 5)
            diffs = seq[1:] - seq[:-1]
            tr = np.sqrt(np.mean(diffs**2, axis=-1) + 1e-12)
            return tr.astype(np.float32)
        if p_arr.ndim == 4 and p_arr.shape == arr.shape:
            diffs = arr - p_arr
            return np.sqrt(np.mean(diffs**2, axis=-1) + 1e-12).astype(np.float32)

    x_t = torch.from_numpy(arr[None, ...])  # (1, T, X, Y, 5)
    out = compute_pixel_observables(x_t)[obs][0].numpy()
    assert out.shape[0] == t_len
    return out.astype(np.float32)


def extract_structure_2d_field(frame: np.ndarray, dataset_name: str) -> np.ndarray:
    """Extract the auxiliary physical structure field `(..., X, Y)` for plume/billow contour overlays."""
    guide = get_scene_guide(dataset_name)
    ch = int(guide["structure_channel"])
    arr = np.asarray(frame, dtype=np.float32)
    return arr[..., ch].astype(np.float32)


def get_featured_neuron_entry(layer: int, neuron: int, obs: str) -> Optional[Dict[str, Any]]:
    """Look up curated plain-English card metadata for a featured neuron if present."""
    for entry in FEATURED_STEERING_NEURONS:
        if entry["layer"] == layer and entry["neuron"] == neuron and entry["observable"] == obs:
            return dict(entry)
    return None


def make_pack_id(layer: int, neuron: int, obs: str, dataset: str) -> str:
    """Canonical filesystem- and URL-safe identifier for an interactive steering pack."""
    return f"L{int(layer)}_N{int(neuron)}_{obs}_{dataset}"


def list_planned_sweep_jobs(
    include_extra_scenes: bool = True,
    primary_dataset: str = "rayleigh_benard",
) -> List[Dict[str, Any]]:
    """Build the ordered list of `(neuron, dataset)` multi-alpha sweep jobs."""
    jobs: List[Dict[str, Any]] = []
    for entry in FEATURED_STEERING_NEURONS:
        jobs.append({**entry, "dataset": primary_dataset})
        if include_extra_scenes and entry.get("flagship", False):
            for extra_ds in FLAGSHIP_EXTRA_SCENES:
                jobs.append({**entry, "dataset": extra_ds})
    return jobs
