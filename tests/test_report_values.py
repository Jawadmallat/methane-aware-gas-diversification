"""Offline checks on report values: each value appears in its quote and cites a PDF page.

The online check (quote found on the cited page) is verify_report_values.py.
"""

import verify_report_values as vr


def test_every_value_appears_in_its_quote():
    missing = {row.id: vr.value_in_quote(row) for row in vr.report_values().itertuples()}
    assert {key: value for key, value in missing.items() if value} == {}


def test_every_value_cites_a_pdf_page_and_a_known_source():
    sources = set(vr.pd.read_csv(vr.REFERENCE / "sources.csv")["source_id"])
    for row in vr.report_values().itertuples():
        assert vr.cited_pages(row.location), row.id
        assert row.source_id in sources, row.id


def test_number_normalisation_handles_spaced_thousands_and_percentages():
    assert vr.normalise("56 100  54 300") == "56100 54300"
    assert "58%" in vr.number_forms(0.58, "fraction")
