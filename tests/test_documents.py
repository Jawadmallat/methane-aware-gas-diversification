"""The paper and slides must only use numbers that match the code and its outputs."""

import re

import pytest

import config
import reporting
import scenario_analysis
import scenarios

DOCUMENTS = [config.REPO_ROOT / "paper/main.tex", config.REPO_ROOT / "slides/slides.tex"]


def defined_macros(path) -> dict[str, str]:
    """Return macro name -> value from a generated numbers.tex."""
    pattern = re.compile(r"\\newcommand\{\\(\w+)\}\{(.*)\}")
    return {m.group(1): m.group(2) for m in pattern.finditer(path.read_text())}


@pytest.mark.parametrize("document", DOCUMENTS, ids=lambda p: p.parent.name)
def test_every_number_macro_used_is_defined(document):
    defined = defined_macros(document.parent / "numbers.tex")
    used = set(re.findall(r"\\([A-Z][A-Za-z]+)", document.read_text()))
    latex_commands = {"LaTeX", "TeX", "Large"}
    missing = {m for m in used - latex_commands if m not in defined}
    assert not missing, f"undefined number macros: {sorted(missing)}"


@pytest.mark.parametrize("folder", ["paper", "slides"])
def test_numbers_file_matches_current_outputs(folder):
    written = defined_macros(config.REPO_ROOT / folder / "numbers.tex")
    assert written == reporting.collect()


def test_assumptions_stated_in_the_paper_match_the_code():
    text = (config.REPO_ROOT / "paper/main.tex").read_text()
    assert f"{scenarios.DEMAND_FACTOR[2030]:.0%}".replace("%", r"\%") in text
    assert f"{scenarios.DEMAND_FACTOR[2035]:.0%}".replace("%", r"\%") in text
    assert f"{scenario_analysis.SHARE_CAP:.0%}".replace("%", r"\%") in text
    assert f"$\\kappa$ = {scenarios.SCENARIOS[2].capture_share}" in text
    assert f"instead of {scenarios.SCENARIOS[1].capture_share}" in text
    assert f"GWP100 = {config.GWP100_CH4}" in text and f"GWP20 = {config.GWP20_CH4}" in text
    assert f"{scenarios.MR_LOSS_RATE_CAP}" in text
    assert f"{100 * (1 - scenarios.PLEDGE_FACTOR):.0f}" + r"\%" in text
