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


def test_manifest_lists_every_stored_file():
    manifest = pd.read_csv(config.DATA_RAW / "manifest.csv")
    for relative in manifest["file"]:
        assert (config.DATA_RAW / relative).exists(), relative
    assert manifest["sha256"].str.len().eq(64).all()
