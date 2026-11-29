"""Checks on the download helpers that do not need network access."""

import pandas as pd
import pytest

import config
import data_download

EIA_SAMPLE = (
    "﻿FIPSCODE,GEOGRAPHY,PRODUCT,ACTIVITY,UNIT,UNIT_DESCRIPTION,FREQUENCY,DATE,"
    "DATAVALUE_UNROUNDED,SOURCE_NAME,NOTE\n"
    "NO,Norway,dry natural gas,production,BCM,x,A,01-Jan-2025,126.8,EIA,\n"
    "NO,Norway,dry natural gas,production,BCF,x,A,01-Jan-2025,4478,EIA,\n"
    "NO,Norway,coal,production,MT,x,A,01-Jan-2025,1,EIA,\n"
).encode()


def test_eia_filter_keeps_only_requested_product_and_unit():
    kept = data_download.filter_eia_international(EIA_SAMPLE, {"dry natural gas": ["BCM"]})
    assert len(kept) == 1
    assert kept["DATAVALUE_UNROUNDED"].iloc[0] == 126.8


def test_eia_filter_rejects_empty_result():
    with pytest.raises(ValueError):
        data_download.filter_eia_international(EIA_SAMPLE, {"crude oil": ["MBPD"]})


def test_manual_import_copies_files_and_reports_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_RAW", tmp_path / "raw")
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    (downloads / "Global-Oil-and-Gas-Extraction-Tracker-March-2026.xlsx").write_bytes(b"x")
    rows, missing = data_download.import_manual_files(downloads)
    assert [row["dataset"] for row in rows] == ["gem_goget"]
    assert (tmp_path / "raw/manual/Global-Oil-and-Gas-Extraction-Tracker-March-2026.xlsx").exists()
    assert len(missing) == len(data_download.MANUAL_FILES) - 1


def test_manual_import_searches_subfolders_and_keeps_restricted_files_apart(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_RAW", tmp_path / "raw")
    downloads = tmp_path / "downloads"
    (downloads / "gem-download-gas").mkdir(parents=True)
    (downloads / "gem-download-gas" / "GEM-GGIT-LNG-Terminals-2026-10.xlsx").write_bytes(b"x")
    (downloads / "3_avg_gas_prices.csv").write_bytes(b"x")
    rows, _ = data_download.import_manual_files(downloads)
    assert {row["dataset"] for row in rows} == {"gem_ggit_lng", "iea_gas_prices"}
    assert (tmp_path / "raw/manual/GEM-GGIT-LNG-Terminals-2026-10.xlsx").exists()
    assert (tmp_path / "raw/restricted/3_avg_gas_prices.csv").exists()
    assert not (tmp_path / "raw/manual/3_avg_gas_prices.csv").exists()


def test_manifest_lists_every_stored_file():
    manifest = pd.read_csv(config.DATA_RAW / "manifest.csv")
    stored = manifest[~manifest["file"].str.startswith("restricted/")]
    for relative in stored["file"]:
        assert (config.DATA_RAW / relative).exists(), relative
    assert manifest["sha256"].str.len().eq(64).all()


def test_restricted_files_are_not_tracked():
    ignore = (config.REPO_ROOT / ".gitignore").read_text()
    assert "data/raw/restricted/" in ignore
