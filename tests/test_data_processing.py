"""Reconciliation and parsing checks for the processed tables."""

import pytest

import config
import data_processing as dp

WRAPPED_ROWS = """Supplementary Table 4. National methane emissions
                                    13000 (10000-
        United States    8100                        2100    2600 (2100-3100)   88
                                          15000)
           Norway          14          160 (9-590)      3           2 (1-3)      0.1
Supplementary Table 5. Something else
"""


def test_eu_partner_types_reconcile_to_reported_total():
    raw = dp.read_jsonstat(config.DATA_RAW / "eurostat/nrg_ti_gas_eu27.json")
    reported = raw.query(
        "partner == 'TOTAL' and siec == 'G3000' and unit == 'MIO_M3' and time == '2024'"
    )["value"].item()
    assert dp.eu_import_reconciliation(2024).sum() == pytest.approx(reported / 1000, abs=0.01)


def test_eu_named_origin_shares_2024():
    shares = dp.eu_supplier_shares(2024)
    assert shares["bcm"].sum() == pytest.approx(251.59, abs=0.01)
    assert shares["share"].sum() == pytest.approx(1.0)
    norway = shares.query("iso3 == 'NOR' and mode == 'pipeline'")["bcm"].item()
    assert norway == pytest.approx(79.645, abs=0.001)


def test_us_import_parts_match_eia_total():
    parts = dp.us_imports().groupby("year")["bcm"].sum()
    total = dp.us_import_total()
    for year in range(2015, 2026):
        assert parts[year] == pytest.approx(total[year], rel=1e-3)


def test_parse_shen_reassembles_wrapped_row():
    table = dp.parse_shen_table(WRAPPED_ROWS).set_index("shen_name")
    us = table.loc["United States"]
    assert (us.oilgas_reported_kt, us.oilgas_satellite_kt) == (8100, 13000)
    assert (us.oilgas_satellite_lo_kt, us.oilgas_satellite_hi_kt) == (10000, 15000)
    assert table.loc["Norway", "averaging_kernel"] == pytest.approx(0.1)


def test_shen_table_from_pdf_has_known_rows():
    table = dp.shen2023().set_index("iso3")
    assert len(table) > 80
    assert table.loc["RUS", "oilgas_satellite_kt"] == 9400
    assert table.loc["DZA", "oilgas_reported_kt"] == 1100


def test_gas_energy_share_is_a_fraction():
    share = dp.gas_energy_share(2024).dropna()
    assert share.between(0, 1).all()


def test_partner_classification():
    assert dp.classify_partner("NL") == "intra_eu"
    assert dp.classify_partner("NSP") == "unspecified"
    assert dp.classify_partner("TR") == "transit"
    assert dp.classify_partner("NO") == "origin"


def test_overseas_suppliers_have_no_pipeline_mode():
    shares = dp.eu_supplier_shares(2024)
    pipeline = set(shares.loc[shares["mode"].eq("pipeline"), "iso3"])
    assert pipeline <= dp.PIPELINE_ORIGINS
    assert shares.query("iso3 == 'USA'")["mode"].tolist() == ["lng"]
