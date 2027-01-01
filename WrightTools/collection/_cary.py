"""Cary."""

# --- import --------------------------------------------------------------------------------------


import os
import pathlib
import re
from collections import deque
from datetime import datetime

import numpy as np

from .. import exceptions as wt_exceptions
from ..kit import TimeStamp
from ._collection import Collection
from numpy.lib.npyio import DataSource

# --- define --------------------------------------------------------------------------------------


__all__ = ["from_Cary"]


# --- from function -------------------------------------------------------------------------------


def _read_metadata(lines, names):
    """Match Cary footer sections to scans, including repeated sample names."""
    scans = {name.strip(): deque() for name in names}
    attrs = None
    for line in lines:
        line = line.strip()
        if line.endswith(",") and line[:-1] in scans:
            attrs = {}
            scans[line[:-1]].append(attrs)
            parameters = False
        elif attrs is None or not line or "\x00" in line:
            continue
        elif line == "Method Modifications:":
            # Changes to the method are history, not the settings for this scan.
            attrs = None
        elif line.startswith("Parameter List"):
            parameters = True
        elif line.startswith("Method Log"):
            parameters = False
        elif parameters:
            # Cary uses capitalized labels padded to the value column.
            # Do not import arbitrary lowercase fields such as "source".
            match = re.fullmatch(r"([A-Z].*?)\s{2,}(.+)", line)
            if match:
                attrs[match[1]] = match[2]
        else:
            key, sep, value = line.partition(":")
            key = key.strip()
            if sep and key in (
                "Collection Time",
                "Operator Name",
                "Scan Software Version",
                "Method Name",
                "Date/Time stamp",
            ):
                attrs[key] = value.strip()
    return scans


def from_Cary(filepath, name=None, parent=None, verbose=True):
    """Create a collection object from a Cary UV VIS absorbance file.

    We hope to support as many Cary instruments and datasets as possible.
    This function has been tested with data collected on a Cary50 UV/VIS spectrometer.
    If any alternate instruments are found not to work as expected, please
    submit a bug report on our `issue tracker`__.

    __ github.com/wright-group/WrightTools/issues

    Each scan's instrument settings, software version and timestamps are stored
    as strings in its ``attrs`` under the original Cary field names. For example,
    ``data.attrs["Instrument"]`` gives the instrument model when available.
    A ``Collection Time`` in month/day/year and 12-hour clock format also sets
    ``data.created``, assuming local time. Missing or unrecognized timestamps
    leave the default creation time unchanged.

    .. plot::

        >>> import WrightTools as wt
        >>> from WrightTools import datasets
        >>> p = datasets.Cary.CuPCtS_H2O_vis
        >>> data = wt.collection.from_Cary(p)[0]
        >>> wt.artists.quick1D(data)

    Parameters
    ----------
    filepath : path-like
        Path to Cary output file (.csv).
    parent : WrightTools.Collection
        A collection object in which to place a collection of Data objects.
    verbose : boolean (optional)
        Toggle talkback. Default is True.

    Returns
    -------
    data
        New data object.
    """
    # check filepath
    filestr = os.fspath(filepath)
    filepath = pathlib.Path(filepath)

    if ".csv" not in filepath.suffixes:
        wt_exceptions.WrongFileTypeWarning.warn(filepath, "csv")
    if name is None:
        name = "cary"
    # import array
    lines = []
    ds = DataSource(None)
    with ds.open(filestr, "rt", encoding="iso-8859-1") as f:
        header = f.readline().split(",")
        columns = f.readline()
        while True:
            line = f.readline()
            if line == "\n" or line == "" or line == "\r\n":
                break
            else:
                # Note, it is necessary to call this twice, as a single call will
                # result in something like ',,,,' > ',nan,,nan,'.
                line = line.replace(",,", ",nan,")
                line = line.replace(",,", ",nan,")
                # Ensure that the first column has nan, if necessary
                if line[0] == ",":
                    line = "nan" + line
                clean = line[:-2]  # lines end with ',/n'
                lines.append(np.fromstring(clean, sep=","))
        metadata = _read_metadata(f, header[:-1:2])
    lines = [line for line in lines if len(line) > 0]
    columns = columns.split(",")
    arr = np.array(lines).T
    duplicate = len(header) // 2 == len(set(header) - {""})
    # chew through all scans
    datas = Collection(name=name, parent=parent, edit_local=parent is not None)
    units_dict = {"°c": "deg_C", "°f": "deg_F"}
    for i in range(0, len(header) - 1, 2):
        r = re.compile(r"[ \t\(\)]+")
        spl = r.split(columns[i])
        ax = spl[0].lower() if len(spl) > 0 else None
        units = spl[1].lower() if len(spl) > 1 else None
        units = units_dict.get(units, units)
        if duplicate:
            name = "{}_{:03d}".format(header[i], i // 2)
        else:
            name = header[i]
        dat = datas.create_data(name, kind="Cary", source=filestr)
        scans = metadata[header[i].strip()]
        if scans:
            attrs = scans.popleft()
            if "Collection Time" in attrs:
                try:
                    collected = datetime.strptime(attrs["Collection Time"], "%m/%d/%Y %I:%M:%S %p")
                    attrs["created"] = TimeStamp(collected.timestamp()).RFC3339
                except (ValueError, OverflowError, OSError):
                    # Keep the original text even when the date format is unfamiliar.
                    pass
            dat.attrs.update(attrs)
        dat.create_variable(ax, arr[i][~np.isnan(arr[i])], units=units)
        dat.create_channel(
            columns[i + 1].lower(), arr[i + 1][~np.isnan(arr[i + 1])], label=columns[i + 1].lower()
        )
        dat.transform(ax)
    # finish
    if verbose:
        print("{0} data objects successfully created from Cary file:".format(len(datas)))
        for i, data in enumerate(datas):
            print("  {0}: {1}".format(i, data))
    return datas
