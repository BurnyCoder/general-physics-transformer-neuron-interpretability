import { initGlossary, jt, refreshOpenPopover } from "./glossary.js";
import { InteractiveSteeringLab } from "./steering_lab.js";

const EXPLAINERS = {
  layman: {
    title: "Plain-English Guide: How to Read Steered Physics Neurons",
    html: `Think of ${jt("gphyt", "GPhyT")} as a giant digital wind tunnel made of 32 stacked layers of ${jt("mlp_neuron", "neurons")}. Earlier AI research argued you had to build an extra translator (${jt("batchtopk_sae", "a Sparse Autoencoder")}) to make sense of hidden neurons. Here we test Goodfire's 'Already Clean' idea directly on fluid physics. Reading smooth fields is spread across teams of neurons (${jt("pca_basis", "PCA")} and ${jt("lasso_probe", "Lasso probes")} beat single units). Single built-in neurons can push ${jt("vel_y", "up/down flow")}, ${jt("vel_x", "sideways wind")}, ${jt("vorticity", "swirl")} and ${jt("temporal_rate", "simulation clock speed")}, also on the held-out ${jt("trl_ood", "astrophysics data")}. But under the rules we wrote down in advance, <b>none of the 21 tested neurons passes</b> all five checks, and an independent audit found that the first write-up loosened those rules after seeing results. On fresh simulations, the 7 headline neurons again beat random neurons, but only the 2 final-layer neurons also stay local, where locality holds automatically; see the scoreboard below.`
  },
  expert: {
    title: "Technical Methodology Summary",
    html: `We instrument ${jt("gphyt", "GPhyT")}'s dense pre-LN ${jt("mlp_neuron", "GELU MLPs")} (Linear(d,4d) → GELU → Linear(4d,d)) across 512 spatiotemporal tubelet tokens (4×16×8 patches) over 4 ${jt("the_well", "Well")} ${jt("pde", "PDE")} datasets (${jt("rayleigh_benard", "rayleigh_benard")}, ${jt("shear_flow", "shear_flow")}, ${jt("euler_multi_quadrants", "euler_multi_quadrants_openBC")}, plus the held-out OOD dataset ${jt("trl_ood", "turbulent_radiative_layer_2D")}, which GPhyT never trained on but which an exploratory pilot screened before Experiment 1A). All discovery statistics, candidate rankings, ${jt("leiden_subcircuits", "Leiden subcircuits")}, and ${jt("batchtopk_sae", "BatchTopK SAEs")} are fit strictly on ${jt("in_distribution", "trajectory-disjoint splits")} and evaluated on Held-Out Test &amp; OOD trajectories using official ${jt("nmse_vrmse", "NMSE/VRMSE")}, ${jt("bootstrap_ci", "trajectory-clustered bootstrap 95% CIs")}, ${jt("mann_whitney_auroc", "unpaired Mann-Whitney U tests")}, ${jt("holm_bonferroni", "Holm-Bonferroni correction")}, M=30–100 ${jt("norm_matched_random_control", "norm-matched random controls")} with ${jt("shapiro_wilk", "Shapiro-Wilk normality checks")}, and ${jt("leiden_subcircuits", "linearized-LayerNorm Taylor attribution")}.`
  }
};

let expertMode = false;
let labInstance = null;

function setupToggle() {
  const bLay = document.getElementById("btn-layman");
  const bExp = document.getElementById("btn-expert");
  const title = document.getElementById("explainer-title");
  const body = document.getElementById("explainer-body");
  bLay.onclick = () => {
    expertMode = false;
    bLay.classList.add("active");
    bExp.classList.remove("active");
    title.textContent = EXPLAINERS.layman.title;
    body.innerHTML = EXPLAINERS.layman.html;
    if (labInstance) labInstance.renderAll();
    refreshOpenPopover();
  };
  bExp.onclick = () => {
    expertMode = true;
    bExp.classList.add("active");
    bLay.classList.remove("active");
    title.textContent = EXPLAINERS.expert.title;
    body.innerHTML = EXPLAINERS.expert.html;
    if (labInstance) labInstance.renderAll();
    refreshOpenPopover();
  };
  // Initialize explainer body with interactive jargon tooltips immediately.
  title.textContent = EXPLAINERS.layman.title;
  body.innerHTML = EXPLAINERS.layman.html;
}

async function init() {
  setupToggle();
  await initGlossary(() => expertMode, document.getElementById("glossary-root"));

  let data = null;
  try {
    const resp = await fetch("data/atlas_summary.json");
    if (resp.ok) data = await resp.json();
  } catch (err) {
    console.error("Failed to load or parse data/atlas_summary.json:", err);
  }

  const kpiGrid = document.getElementById("kpi-grid");
  if (!data || !data.probe) {
    kpiGrid.innerHTML = `<div class="kpi"><div class="label">Status</div><div class="val">Awaiting Run Results</div></div>`;
    return;
  }

  const v = data.main_variant;
  const p = data.probe.probes[v] || {};
  const nPass = data.steering ? data.steering.n_passing_all_h6 : "Pending";
  const nBcast = data.steering ? (data.steering.n_passing_h6_broadcast || 0) : 0;
  const nShort = data.steering ? data.steering.n_shortlisted : "—";
  const top10 = data.sparsity ? data.sparsity.step1.topk_sweep.find(r => Math.abs(r.k_fraction - 0.10) < 1e-6) : null;

  // Audit 2026-12-06: show the literal preregistered H6 count first; the amended counts used post-hoc criteria.
  const nLiteral = data.audit && data.audit.h6 ? data.audit.h6.n_literal_pass : "—";
  const kpis = [
    [`Locked Main Model`, `${jt("gphyt", `GPhyT-${v}`)} (${jt("bfloat16", data.probe.locked_main_dtype)})`],
    [`Parameters / Peak VRAM`, `${((p.num_params || 0) / 1e6).toFixed(1)}M · ${p.peak_overall_gb || p.grad_gb || "—"} GB`],
    [`${jt("h6_criteria", "H6")} Passes: Literal · Amended (post hoc)`, `${nLiteral} / ${nShort} · ${nPass} + ${nBcast} bcast`],
    [`${jt("topk_sparsity", "Top-10%")} Native vs ${jt("orth_q", "Orth-Q")} ${jt("nmse_vrmse", "NMSE")}`, top10 ? `${top10.native_ratio.toFixed(2)}x vs ${top10.orth_q_ratio.toFixed(2)}x` : "Pending Exp 1B"]
  ];
  kpiGrid.innerHTML = kpis.map(([l, val]) => `<div class="kpi"><div class="label">${l}</div><div class="val">${val}</div></div>`).join("");

  // Verdict scoreboard (generated rows; text is escaped because it comes from a data file).
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const sbBody = document.querySelector("#scoreboard-table tbody");
  if (sbBody) {
    sbBody.innerHTML = (data.scoreboard_rows || []).map(r =>
      `<tr><td><b>${esc(r.hypothesis)}</b></td><td>${esc(r.rule)}</td><td>${esc(r.literal)}</td><td>${esc(r.published)}</td><td>${esc(r.evidence)}</td></tr>`
    ).join("") || `<tr><td colspan="5">Scoreboard unavailable (run <code>--phase audit_reanalysis</code>, then <code>scripts/generate_artifacts.py</code>).</td></tr>`;
  }

  // Mount the Interactive Physics Neuron Steering Lab!
  const labRoot = document.getElementById("interactive-steering-lab");
  if (labRoot) {
    labInstance = new InteractiveSteeringLab(
      labRoot,
      data.interactive_steering_packs || [],
      () => expertMode
    );
    await labInstance.init();
  }

  if (data.steering) {
    const neurons = data.steering.verified_neurons || [];
    const obsSet = [...new Set(neurons.map(n => n.target_observable))].sort();
    const sel = document.getElementById("obs-filter");
    obsSet.forEach(o => {
      const opt = document.createElement("option");
      opt.value = o;
      opt.textContent = o;
      sel.appendChild(opt);
    });
    const chk = document.getElementById("only-passing");

    const renderSteering = () => {
      const fObs = sel.value;
      const onlyP = chk.checked;
      const filtered = neurons
        .filter(r => (fObs === "ALL" || r.target_observable === fObs) && (!onlyP || r.criteria.passes_all_h6))
        .sort((a, b) => (Number(b.criteria.passes_all_h6) - Number(a.criteria.passes_all_h6)) || (Math.abs(b.vs_random_neurons.z_score) - Math.abs(a.vs_random_neurons.z_score)));

      const tbody = document.querySelector("#steering-table tbody");
      tbody.innerHTML = filtered.map(r => {
        const oodZ = r.ood_transfer ? r.ood_transfer.vs_random_neurons.z_score.toFixed(2) : "—";
        const mCtrl = r.vs_random_neurons.m || 30;
        const pPerm = r.vs_random_neurons.p_value;
        const shP = r.vs_random_neurons.shapiro_p;
        const shStr = (shP != null && !Number.isNaN(shP)) ? ` (SW ${shP.toExponential(1)})` : "";
        const trivMark = (r.is_final_layer_trivial_locality || r.layer === 31) ? "†" : "";
        // Audit 2026-12-06: amended post-hoc criteria only; 0/21 candidates pass the literal preregistered H6.
        const verdict = r.criteria.passes_all_h6 ? "Amended post-hoc pass · literal: FAIL" : (r.criteria.passes_h6_broadcast ? "Post-hoc 'broadcast' (not an H6 pass) · literal: FAIL" : "Partial · literal: FAIL");
        return `<tr>
          <td><b>L${r.layer} N${r.neuron}</b></td>
          <td>${jt(r.target_observable, `<code>${r.target_observable}</code>`)}</td>
          <td>${r.monotonicity_spearman_rho.toFixed(2)}</td>
          <td>${r.operating_target_shift.toExponential(2)}</td>
          <td>${r.vs_random_neurons.z_score.toFixed(2)} (M=${mCtrl})</td>
          <td>${pPerm.toFixed(4)}${shStr}</td>
          <td>${r.vs_random_directions.z_score.toFixed(2)}</td>
          <td>${(100 * r.localized_patch_energy_frac).toFixed(1)}%${trivMark}</td>
          <td><b>${oodZ}</b></td>
          <td class="${(r.criteria.passes_all_h6 || r.criteria.passes_h6_broadcast) ? "pass" : "partial"}">${jt("h6_criteria", verdict)}</td>
        </tr>`;
      }).join("");

      const media = (data.steering_media || []).filter(m => fObs === "ALL" || m.observable === fObs);
      const cards = document.getElementById("steering-cards");
      cards.innerHTML = media.slice(0, 10).map(m => `<div class="steer-card">
        <h3>${m.nickname ? `${m.nickname} · ` : ""}Layer ${m.layer}, Neuron ${m.neuron} → ${jt(m.observable, `<code>${m.observable}</code>`)} (${jt(m.dataset, m.dataset)})</h3>
        <img src="media/${m.png}" alt="Steering card L${m.layer} N${m.neuron}" loading="lazy" />
        <img src="media/${m.gif}" alt="Dial sweep animation L${m.layer} N${m.neuron}" loading="lazy" />
      </div>`).join("");
    };
    sel.onchange = renderSteering;
    chk.onchange = renderSteering;
    renderSteering();
  }

  if (data.sparsity) {
    const tbody = document.querySelector("#sparsity-table tbody");
    tbody.innerHTML = data.sparsity.step1.topk_sweep.map(r => `<tr>
      <td>${(r.k_fraction * 100).toFixed(0)}%</td>
      <td>${r.ablated_pct.toFixed(1)}%</td>
      <td><b>${r.native_ratio.toFixed(3)}x</b></td>
      <td>${r.orth_q_ratio.toFixed(3)}x</td>
      <td>${r.pca_ratio != null ? r.pca_ratio.toFixed(3) + "x" : "—"}</td>
      <td>${r.random_k_ratio.toFixed(3)}x</td>
      <td>${r.complement_ratio.toFixed(2)}x</td>
      <td>${(r.stat_orth_minus_native.p_adj_holm ?? r.stat_orth_minus_native.p_value).toExponential(2)}</td>
    </tr>`).join("");

    const figBox = document.getElementById("clean-figures");
    const imgs = ["fig_steering_summary.png", "fig1_sparsity_privileged_basis.png", "fig2_census_depth.png", "fig3_subcircuits_recovery.png"];
    figBox.innerHTML = imgs.map(name => `<img src="media/${name}" alt="${name}" onerror="this.style.display='none'" />`).join("");
  }

  const p2Grid = document.getElementById("scale-sae-summary");
  const p2Cards = [];
  if (data.scale_runs && data.scale_runs.S && data.scale_runs.XL) {
    const s10 = data.scale_runs.S.sparsity.topk_sweep.find(r => Math.abs(r.k_fraction - 0.10) < 1e-6).native_ratio;
    const xl10 = data.scale_runs.XL.sparsity.topk_sweep.find(r => Math.abs(r.k_fraction - 0.10) < 1e-6).native_ratio;
    p2Cards.push([`Scale Trend S→XL, n = 4 (${jt("topk_sparsity", "Top-10%")})`, `${s10.toFixed(2)}x → ${xl10.toFixed(2)}x`]);
  }
  if (data.sae_probes && data.sae_probes.sae && data.sae_probes.sae.L27) {
    const sr = data.sae_probes.sae.L27.seed_runs[0];
    const ncPct = (100 * (sr.audit.near_copy_atom_frac_gt_08 || 0)).toFixed(1);
    const deadPct = (100 * (sr.train.dead_latent_frac || 0)).toFixed(1);
    const h2h = sr.head_to_head || {};
    const natM = h2h.native_sparsity_matched_selectivity_mean ?? h2h.native_selectivity_mean ?? 0;
    const saeS = h2h.sae_selectivity_mean ?? 0;
    p2Cards.push([`${jt("batchtopk_sae", "BatchTopK SAEs")} (L27)`, `${ncPct}% ${jt("fvu_l0_dead", "near-copies")} · ${jt("fvu_l0_dead", "FVU")}=${sr.train.val_fvu.toFixed(3)} · ${deadPct}% ${jt("fvu_l0_dead", "dead")}`]);
    p2Cards.push([`Held-Out Matched-${jt("fvu_l0_dead", "L0")} Selectivity`, `Nat(match) ${natM.toFixed(3)} vs SAE ${saeS.toFixed(3)}`]);
  }
  if (data.recovery_ft) {
    const ftGain = data.recovery_ft.pre_ft_top10_rollout10_ratio / Math.max(data.recovery_ft.post_ft_top10_rollout10_ratio, 1e-6);
    p2Cards.push([`${jt("recovery_finetune", "R4.2 Top-10% Rollout FT")} (S)`, `${data.recovery_ft.pre_ft_top10_rollout10_ratio.toFixed(1)}x → ${data.recovery_ft.post_ft_top10_rollout10_ratio.toFixed(2)}x (${ftGain.toFixed(1)}× gain)`]);
  }
  if (p2Grid && p2Cards.length) {
    p2Grid.innerHTML = p2Cards.map(([l, val]) => `<div class="kpi"><div class="label">${l}</div><div class="val">${val}</div></div>`).join("");
  }
  const p2Figs = document.getElementById("phase2-figures");
  if (p2Figs) {
    p2Figs.innerHTML = ["fig4_cross_scale.png", "fig5_sae_and_probes.png", "fig6_ablations_and_recovery.png"]
      .map(name => `<img src="media/${name}" alt="${name}" onerror="this.style.display='none'" />`).join("");
  }
}

init();
