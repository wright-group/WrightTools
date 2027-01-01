#! /usr/bin/env python3
"""Tests for Cary CSV imports."""

import WrightTools as wt
from WrightTools import datasets

import pathlib

here = pathlib.Path(__file__).parent.resolve()


def test_CuPCtS_H2O_vis():
    """Read a single absorbance scan."""
    p = datasets.Cary.CuPCtS_H2O_vis
    col = wt.collection.from_Cary(p)
    data = col.sample1
    assert col.natural_name == "cary"
    assert data.axis_names == ("wavelength",)
    assert data.units == ("nm",)
    assert data.shape == (141,)
    col.close()


def test_saved_metadata(tmp_path):
    """Keep the measurement time distinct from the method timestamp in wt5."""
    with wt.collection.from_Cary(datasets.Cary.CuPCtS_H2O_vis) as col:
        path = col.save(tmp_path / "sample.wt5")

    with wt.open(path) as saved:
        data = saved.sample1
        assert data.attrs["Instrument"] == "Cary 50"
        assert data.attrs["Instrument Version"] == "3.00"
        assert data.attrs["Scan Software Version"] == "3.00(182)"
        assert data.attrs["Collection Time"] == "1/15/2014 4:59:54 PM"
        assert data.created.human == "2014-01-15 16:59:54"
        assert data.attrs["Date/Time stamp"] == "1/15/2014 4:57:08 PM"
        assert data.attrs["Beam Mode"] == "Dual Beam"
        assert "UVVIS SAT Changed" not in data.attrs


def test_partial_metadata(tmp_path):
    """Match a lone footer to the right scan, even with an unknown time format."""
    path = tmp_path / "partial.csv"
    path.write_text(
        "first,,second,,\n"
        "Wavelength (nm),Abs,Wavelength (nm),Abs,\n"
        "500,1,500,2,\n"
        "501,3,501,4,\n"
        "\n"
        "second,\n"
        "second\n"
        "Collection Time: unknown\n"
        "Parameter List :\n"
        "Instrument     Cary 50\n"
        "source         other\n"
        "Method Log     :\n"
        "Method Name    : scan: 2\n",
        encoding="iso-8859-1",
    )
    with wt.collection.from_Cary(path) as col:
        assert "Instrument" not in col.first.attrs
        assert col.second.attrs["Instrument"] == "Cary 50"
        assert col.second.attrs["Collection Time"] == "unknown"
        assert col.second.attrs["Method Name"] == "scan: 2"
        assert col.second.source == str(path)


def test_filters():
    """Read each filter with its own measurement parameters."""
    p = datasets.Cary.filters
    col = wt.collection.from_Cary(p)
    assert len(col) == 11
    for d, sh in zip(col.values(), (121, 196, 301, 301, 301, 301, 301, 301, 301, 401, 101)):
        assert d.axis_names == ("wavelength",)
        assert d.channels[0].natural_name in ("abs", "%t")
        assert d.shape == (sh,)
    assert col[0].attrs["Y Mode"] == "Abs"
    assert col[1].attrs["Y Mode"] == "%T"
    assert col[1].attrs["Start (nm)"] == "650.0"
    assert col[10].attrs["Collection Time"] == "5/10/2018 5:26:59 PM"
    col.close()


def test_duplicate_name():
    """Consume a footer only once when two scans have the same name."""
    p = here.parent / "data" / "test_data" / "duplicate_name.csv"
    col = wt.collection.from_Cary(p)
    assert len(col) == 2
    assert col.item_names == ("sample1_000", "sample1_001")
    assert col.sample1_000.attrs["Instrument"] == "Cary 50"
    assert "Instrument" not in col.sample1_001.attrs
    col.close()


def test_repeated_sections(tmp_path):
    """Keep separate metadata for identically named scans, in file order."""
    path = tmp_path / "repeated.csv"
    path.write_text(
        "sample,,sample,,\n"
        "Wavelength (nm),Abs,Wavelength (nm),Abs,\n"
        "500,1,500,2,\n"
        "501,3,501,4,\n"
        "\n"
        "sample,\nsample\nOperator Name  : A\n"
        "\n"
        "sample,\nsample\nOperator Name  : B\n",
        encoding="iso-8859-1",
    )
    with wt.collection.from_Cary(path) as col:
        assert col.sample_000.attrs["Operator Name"] == "A"
        assert col.sample_001.attrs["Operator Name"] == "B"


if __name__ == "__main__":
    test_CuPCtS_H2O_vis()
    test_filters()
    test_duplicate_name()
