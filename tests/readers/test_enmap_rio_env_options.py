"""Unit tests: EnMAP passes ``rio_env_options`` to every ``RasterioReader`` it opens.

No real files or network: ``RasterioReader`` and ``read_xml`` are patched.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone
from unittest import mock

import numpy as np
import pytest

from georeader.readers import enmap

RIO_OPTS = {
    "AZURE_STORAGE_ACCOUNT": "myaccount",
    "AZURE_STORAGE_SAS_TOKEN": "sv=dummy",
}
SCENE = "az://container/ENMAP01-____L1B-DT0000_20240101T000000Z"
# (by_folder, xml, expected SWIR, expected VNIR, expected QL_QUALITY_CLOUD path)
LAYOUTS = [
    (
        False,
        f"{SCENE}-METADATA.XML",
        f"{SCENE}-SPECTRAL_IMAGE_SWIR.TIF",
        f"{SCENE}-SPECTRAL_IMAGE_VNIR.TIF",
        f"{SCENE}-QL_QUALITY_CLOUD.TIF",
    ),
    (
        True,
        "az://container/scene/metadata/scene.xml",
        "az://container/scene/swir/scene.tif",
        "az://container/scene/vnir/scene.tif",
        "az://container/scene/ql/cloud/scene.tif",
    ),
]


def _fake_read_xml(fh):
    wl = {"vnir": np.array([420.0, 1000.0]), "swir": np.array([900.0, 2450.0])}
    fwhm = {"vnir": np.array([6.5, 6.5]), "swir": np.array([10.0, 10.0])}
    gain = {"vnir": np.ones(2), "swir": np.ones(2)}
    offs = {"vnir": np.zeros(2), "swir": np.zeros(2)}
    t = datetime(2024, 1, 1, tzinfo=timezone.utc)
    return wl, fwhm, 0.0, 30.0, 150.0, 100.0, 5.0, gain, offs, t, t, None, None


@pytest.fixture
def patched():
    fs = mock.MagicMock()
    fs.exists.return_value = True
    fs.open.side_effect = lambda *a, **k: io.BytesIO(b"<xml/>")
    with mock.patch.object(enmap, "RasterioReader") as rr, mock.patch.object(
        enmap, "read_xml", side_effect=_fake_read_xml
    ):
        yield rr, fs


def _kwargs_by_path(rr):
    return {c.args[0]: c.kwargs for c in rr.call_args_list}


@pytest.mark.parametrize("by_folder,xml,swir,vnir,_ql", LAYOUTS)
def test_swir_vnir_receive_rio_env_options(patched, by_folder, xml, swir, vnir, _ql):
    rr, fs = patched
    img = enmap.EnMAP(xml, by_folder=by_folder, fs=fs, rio_env_options=RIO_OPTS)

    assert img.rio_env_options == RIO_OPTS
    calls = _kwargs_by_path(rr)
    assert set(calls) == {swir, vnir}
    for path in (swir, vnir):
        assert calls[path]["rio_env_options"] == RIO_OPTS


@pytest.mark.parametrize("by_folder,xml,_swir,_vnir,ql", LAYOUTS)
def test_load_product_receives_rio_env_options(patched, by_folder, xml, _swir, _vnir, ql):
    rr, fs = patched
    img = enmap.EnMAP(xml, by_folder=by_folder, fs=fs, rio_env_options=RIO_OPTS)
    rr.reset_mock()

    img.load_product("QL_QUALITY_CLOUD")

    rr.assert_called_once()
    assert rr.call_args.args[0] == ql
    assert rr.call_args.kwargs["rio_env_options"] == RIO_OPTS


def test_none_keeps_default(patched):
    rr, fs = patched
    img = enmap.EnMAP(LAYOUTS[0][1], fs=fs)
    img.load_product("QL_QUALITY_CLOUD")

    assert img.rio_env_options is None
    assert rr.call_count == 3
    # None is forwarded, so RasterioReader falls back to RIO_ENV_OPTIONS_DEFAULT.
    for c in rr.call_args_list:
        assert c.kwargs["rio_env_options"] is None
