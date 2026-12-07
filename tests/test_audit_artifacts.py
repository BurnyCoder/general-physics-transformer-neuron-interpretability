"""Tests for LaTeX-safety of generated audit artifacts (macros, scoreboard, glossary table).

Global context:
    The paper `\\input`s files that `scripts/generate_artifacts.py` writes. A bad escape there breaks pdflatex
    or prints wrong numbers (for example a bare '2.67e-05' inside $...$ renders as '2.67e - 05').
"""

from gphyt_interp.audit_artifacts import (_m, _p, _pt, _sci_tex, clean_rerun_lines, controls_lines, inject_generated_blocks, sae_health_lines,
                                          sci_macro_value)
from gphyt_interp.glossary import _tex_safe, get_glossary_entries


def test_inject_generated_blocks_replaces_only_marked_region(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- BEGIN GENERATED:scoreboard -->\nold | table\n<!-- END GENERATED:scoreboard -->\noutro\n", encoding="utf-8")
    assert inject_generated_blocks(readme, {"scoreboard": ["| a | b |", "| 1 | 2 |"], "missing": ["ignored"]})
    assert readme.read_text(encoding="utf-8") == (
        "intro\n<!-- BEGIN GENERATED:scoreboard -->\n| a | b |\n| 1 | 2 |\n<!-- END GENERATED:scoreboard -->\noutro\n")
    assert not inject_generated_blocks(readme, {"scoreboard": ["| a | b |", "| 1 | 2 |"]})  # idempotent
    empty = tmp_path / "EMPTY.md"  # freshly added markers with nothing between them
    empty.write_text("<!-- BEGIN GENERATED:replication -->\n<!-- END GENERATED:replication -->\n", encoding="utf-8")
    assert inject_generated_blocks(empty, {"replication": ["pending"]})
    assert empty.read_text(encoding="utf-8") == "<!-- BEGIN GENERATED:replication -->\npending\n<!-- END GENERATED:replication -->\n"


def test_latex_p_values_use_times_ten_notation():
    # Small p-values become \ensuremath{a\times10^{-n}}, which is valid both in text mode and inside $...$.
    assert _pt(2.67e-05) == r"\ensuremath{2.67\times10^{-5}}"
    assert _pt(0.0417) == _p(0.0417) == "0.042"
    assert _sci_tex("p = 9.99e-04") == r"p = \ensuremath{9.99\times10^{-4}}"


def test_whole_value_e_notation_macros_are_rewritten():
    # Older generators write raw 'a.bce-0n' values; the macro writer converts only values that are entirely e-notation.
    assert sci_macro_value(_m("SparsityHolmP", "2.67e-05")) == _m("SparsityHolmP", _pt(2.67e-05))
    assert sci_macro_value(_m("X", "0.004")) == _m("X", "0.004")
    assert sci_macro_value(_m("Y", "p = 2.67e-05")) == _m("Y", "p = 2.67e-05")  # mixed text is left to _sci_tex callers


def test_glossary_latex_has_no_unsupported_characters():
    # pdflatex's utf8 inputenc has no mapping for combining marks or super/subscript digits, and \| is math-only.
    allowed_non_ascii = set("é§†")
    for entry in get_glossary_entries():
        for key in ("term", "layman", "expert"):
            text = _tex_safe(str(entry.get(key, "")))
            assert not {c for c in text if ord(c) > 127} - allowed_non_ascii, (entry["term"], key)
            assert "\\|" not in text.replace("$\\|$", ""), (entry["term"], key)


def test_sae_health_lines_reuse_macro_values_and_degrade_gracefully() -> None:
    names = ("AuditSAETokens", "AuditSAEDeadMin", "AuditSAEDeadMax", "AuditSAEAliveMin", "AuditSAEAliveMax", "AuditSAEReplRecMin",
             "AuditSAEReplRecMax", "AuditSAEDensityRatioMin", "AuditSAEDensityRatioMax", "AuditSAEGradWins", "AuditSAEPairs",
             "AuditSAEGradSignP", "AuditSAECorrWins", "AuditSAECorrNatSpec", "AuditSAECorrSAESpec")
    macros = [_m(n, f"v{i}") for i, n in enumerate(names)]
    text = "\n".join(sae_health_lines(macros))
    assert "v1–v2%" in text and "v9/v10" in text and "inconclusive" in text  # dead-latent range, gradient wins
    assert sae_health_lines(macros[:3])[0].startswith("*SAE audit numbers unavailable")


def test_controls_lines_form_a_table_from_macro_values_and_degrade_gracefully() -> None:
    """The README post-hoc controls table must reuse the paper's Ctrl*/FTSeeds* macro values verbatim."""
    names = [f"CtrlImp{d}{k}" for d in ("RB", "SF") for k in ("Ret", "RetLo", "RetHi", "CtrlMed", "Pct", "NWin", "NTraj", "EffRatio")]
    names += ["CtrlImpNControls", "CtrlRBOffImpOne", "CtrlRBOffImpTen", "CtrlRBOffBaseTen"]
    names += [f"CtrlPair{w}{k}" for w in ("Clock", "Vort") for k in ("Ratio", "Lo", "Hi", "NullMed", "NNull", "EffRatio")]
    macros = [_m(n, f"x{i}") for i, n in enumerate(names)]
    rows = controls_lines(macros)
    assert rows[0].startswith("| Control") and all(r.count("|") >= 6 for r in rows)  # header + one row per control
    assert any("x0 (95% CI x1–x2)" in r for r in rows)  # RB retention with its CI, copied from the macros
    assert not any("seeds" in r for r in rows)  # no fine-tune row without FTSeeds macros
    with_ft = controls_lines(macros + [_m("FTSeedsN", 3), _m("FTSeedsList", "42, 43"), _m("FTSeedsPostTenMean", "6.3"),
                                       _m("FTSeedsPostTenSd", "0.3"), _m("FTSeedsPreTenMean", "102.1")])
    assert "6.3 ± 0.3" in with_ft[-1]
    assert controls_lines(macros[:3])[0].startswith("*Post-hoc controls not run yet")


def test_clean_rerun_lines_reuse_macro_values_and_degrade_gracefully() -> None:
    """README clean re-run bullets must copy the paper's Clean* macro values and say H1 stays falsified."""
    names = ["CleanOneSameTraj", "CleanOneIntactRel", "CleanOneMaxRelExPCA", "CleanTenMaxRelExPCA", "CleanOneNatNewTwenty",
             "CleanHOneDevPooled", "CleanHOneDevMedian", "CleanHOneDevMedianLo", "CleanHOneDevMedianHi", "CleanHOneDevIDMedian",
             "CleanHOneDevIDNGtTwo", "CleanHOneDevIDN", "CleanHOneDevIDMin", "CleanHOneDevTRLMedian", "CleanHOneAllIDMedian"]
    macros = [_m(n, f"y{i}") for i, n in enumerate(names)]
    text = "\n".join(clean_rerun_lines(macros))
    assert "median y9× with y10/y11 ID trajectories" in text and "stays falsified" in text
    assert "round-trip floor" not in text  # no floor bullet until the floor macros exist
    assert clean_rerun_lines(macros[:2])[0].startswith("*Clean re-run not compared yet")
