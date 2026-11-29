"""Checks on the hand-downloaded data: IEA and EI derived tables and GEM capacity."""

import pandas as pd
import pytest

import data_processing as dp
import levers

SATELLITE = "Satellite-detected large emitters;Satellite - upstream;Satellite - upstream"
IEA_METHANE = f"""Region;Unit;Year;Hydrocarbon;Sector;Production source;Reason;Value
Norway;Thousand tonnes;2025;Gas;Offshore;Offshore gas;Vented;6.0
Norway;Thousand tonnes;2025;Gas;Downstream;Downstream gas;Fugitive;1.0
Norway;Thousand tonnes;2025;Oil;Offshore;Offshore oil;Vented;2.0
Norway;Thousand tonnes;2025;{SATELLITE};Vented;4.0
World;Thousand tonnes;2025;Gas;Offshore;Offshore gas;Vented;100.0
"""

IEA_ABATEMENT = """region,country,source,segment,type,abatement,savings (kt),cost (USD/MBtu)
Europe,Norway,Offshore gas,Upstream,Gas,Annual LDAR,2.0,-1.0
Europe,Norway,Offshore gas,Upstream,Gas,Improve flaring,1.0,3.0
Europe,Norway,Offshore gas,Upstream,Gas,Improve flaring,0.5,-0.5
Europe,Norway,Satellite - upstream,Upstream,Gas,Other,2.0,-2.0
Other,Other,Downstream oil,Downstream,Oil,Biannual LDAR,0.01,-4.83
Other,Other,Downstream oil,Downstream,Oil,Biannual LDAR,0.01,-4.83
"""


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_iea_methane_splits_fuel_segment_and_keeps_satellite_apart(tmp_path):
    table = dp.derive_iea_methane(write(tmp_path, "m.csv", IEA_METHANE)).set_index("iso3")
    assert list(table.index) == ["NOR"]  # regions and aggregates are dropped
    row = table.loc["NOR"]
    assert row["gas_upstream_kt"] == 6.0
    assert row["gas_downstream_kt"] == 1.0
    assert row["oil_upstream_kt"] == 2.0
    assert row["satellite_upstream_kt"] == 4.0


def test_iea_methane_rejects_other_units(tmp_path):
    text = IEA_METHANE.replace("Thousand tonnes", "Tonnes", 1)
    with pytest.raises(ValueError):
        dp.derive_iea_methane(write(tmp_path, "m.csv", text))


def test_iea_gas_attribution_allocates_satellite_by_gas_share(tmp_path, monkeypatch):
    derived = dp.derive_iea_methane(write(tmp_path, "m.csv", IEA_METHANE))
    monkeypatch.setattr(dp, "_derived", lambda name: derived.copy())
    row = dp.iea_methane().set_index("iso3").loc["NOR"]
    assert row["gas_share_upstream"] == pytest.approx(0.75)
    assert row["ch4_kt"] == pytest.approx(6.0 + 0.75 * 4.0)
    assert row["upstream_total_kt"] == pytest.approx(12.0)


def test_iea_abatement_sums_cost_steps_and_flags_no_net_cost(tmp_path):
    table = dp.derive_iea_abatement(write(tmp_path, "a.csv", IEA_ABATEMENT))
    gas = table[table["fuel"].eq("gas")].iloc[0]
    assert gas["total_kt"] == pytest.approx(3.5)  # repeated measure rows are summed
    assert gas["no_net_cost_kt"] == pytest.approx(2.5)  # cost <= 0 only
    assert set(table["fuel"]) == {"gas", "satellite"}  # the 'Other' aggregate is dropped


def test_no_net_cost_share_uses_gas_attributed_emissions(tmp_path, monkeypatch):
    methane = dp.derive_iea_methane(write(tmp_path, "m.csv", IEA_METHANE))
    abatement = dp.derive_iea_abatement(write(tmp_path, "a.csv", IEA_ABATEMENT))
    tables = {"iea_methane_2025.csv": methane, "iea_abatement_2025.csv": abatement}
    monkeypatch.setattr(dp, "_derived", lambda name: tables[name].copy())
    row = levers.no_net_cost_abatement().set_index("iso3").loc["NOR"]
    # (2.5 gas + 0.75 x 2.0 satellite) / (6.0 + 0.75 x 4.0)
    assert row["share"] == pytest.approx(4.0 / 9.0)


def test_lng_capacity_counts_construction_by_planned_start(monkeypatch):
    units = pd.DataFrame(
        {
            "iso3": ["USA"] * 4,
            "FacilityType": ["export", "export", "export", "import"],
            "Status": ["operating", "construction", "construction", "construction"],
            "CapacityinMtpa": [10.0, 4.0, 6.0, 99.0],
            "LatestPlannedStartYear": [2010, 2028, 2033, 2027],
        }
    )
    monkeypatch.setattr(dp, "ggit_lng_terminals", lambda: units)
    by_2030 = dp.lng_export_capacity(2030).set_index("iso3").loc["USA"]
    assert by_2030["operating"] == 10.0
    assert by_2030["construction"] == 4.0
    assert dp.lng_export_capacity().set_index("iso3").loc["USA", "construction"] == 10.0


def test_ei_lng_exports_reads_value_columns_not_growth_columns(tmp_path):
    rows = [
        ["Natural gas: LNG exports", None, None, None, None],
        ["Billion cubic metres", 2024, 2025, 2025, "2015-25"],
        ["Qatar", 107.0, 111.0, 0.03, 0.01],
        ["United Arab Emirates", 8.6, 7.0, -0.2, 0.0],
        ["Total LNG exports", 545.0, 578.5, 0.06, 0.03],
    ]
    path = tmp_path / "ei.xlsx"
    pd.DataFrame(rows).to_excel(path, sheet_name="Gas - LNG exports bcm", header=False, index=False)
    table = dp.derive_ei_lng_exports(path).set_index(["iso3", "year"])["bcm"]
    assert table[("QAT", 2025)] == 111.0
    assert table[("WLD", 2024)] == 545.0
