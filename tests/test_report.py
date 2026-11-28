"""The research report: figures exist, numbers match the engine's output, references are listed."""

import json
import re
from pathlib import Path

import pytest

from risk_engine.config import PROJECT_ROOT

REPORT = PROJECT_ROOT / "reports" / "research_report.md"
RESULTS = PROJECT_ROOT / "reports" / "key_results.json"


@pytest.fixture(scope="module")
def text() -> str:
    return REPORT.read_text()


@pytest.fixture(scope="module")
def results() -> dict:
    return json.loads(RESULTS.read_text())


def test_every_linked_image_exists(text):
    links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    assert len(links) >= 8
    for link in links:
        assert (REPORT.parent / link).is_file(), link


def test_stress_pnl_in_report_matches_engine(text, results):
    for s in results["stress"]:
        usd = f"{abs(round(s['pnl_usd'])):,}"
        assert usd in text, f"{s['name']}: {usd} not in report"


def test_backtest_counts_in_report_match_engine(text, results):
    rows = {(r["model"], round(r["alpha"], 3)): r for r in results["backtest"]["summary"]}
    for model, label in (("Historical", "Historical"), ("Gaussian (zero mean)", "Gaussian"),
                         ("Student-t (zero mean)", "Student-$t$")):
        for alpha, pct in ((0.95, "95%"), (0.99, "99%")):
            r = rows[(model, alpha)]
            line = f"| {label} | {pct} | {r['expected']:.1f} | {r['observed']} |"
            assert line in text, line


def test_headline_risk_numbers_match_engine(text, results):
    window = {(r["method"], round(r["confidence"], 3)): r for r in results["var_es_window"]}
    assert f"${window[('Historical', 0.99)]['var_usd']:,.0f}" in text
    assert f"${window[('Historical', 0.975)]['es_usd']:,.0f}" in text
    assert f"{100 * results['portfolio']['max_drawdown']:.1f}%" in text
    assert f"{100 * results['portfolio']['ann_volatility']:.1f}%" in text


def test_references_section(text):
    refs = text.split("## References", 1)[1].split("## Appendix", 1)[0]
    entries = [line for line in refs.splitlines() if line.startswith("* ")]
    assert len(entries) >= 10
    for author in ("Acerbi", "Artzner", "Christoffersen", "Kupiec", "McNeil", "Tasche", "Brown", "Welch"):
        assert any(author in e for e in entries), author


def test_report_states_it_is_not_a_regulatory_model(text):
    assert "not** a regulatory capital" in text or "not a regulatory capital" in text
