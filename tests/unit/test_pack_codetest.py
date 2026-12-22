from __future__ import annotations

import h5py
import numpy as np
import pandas as pd
import pytest
from pack_codetest import pack

from lynx_ecg.data.sources.code15 import Code15Loader

pytestmark = pytest.mark.unit


def test_pack_reorders_limb_leads_and_preserves_labels(tmp_path):
    rng = np.random.default_rng(0)
    di, dii = rng.standard_normal((2, 4096)), rng.standard_normal((2, 4096))
    avr, avl, avf = -(di + dii) / 2, di - dii / 2, dii - di / 2
    prec = [rng.standard_normal((2, 4096)) for _ in range(6)]
    stored = np.stack([di, dii, dii - di, avl, avf, avr, *prec], axis=2)

    rel = tmp_path / "release"
    (rel / "annotations").mkdir(parents=True)
    with h5py.File(rel / "ecg_tracings.hdf5", "w") as h5:
        h5.create_dataset("tracings", data=stored)
    pd.DataFrame(
        {"1dAVb": [1, 0], "RBBB": [0, 1], "LBBB": [0, 0], "SB": [0, 0], "AF": [1, 0], "ST": [0, 1]}
    ).to_csv(rel / "annotations" / "gold_standard.csv", index=False)
    pd.DataFrame({"age": [50, 60], "sex": ["M", "F"]}).to_csv(rel / "attributes.csv", index=False)

    out = tmp_path / "codetest_raw.hdf5"
    pack(rel, out)
    samples = list(Code15Loader(out, "codetest", 400))
    canonical = np.stack([di, dii, dii - di, avr, avl, avf, *prec], axis=1)
    for s, exp in zip(samples, canonical, strict=True):
        np.testing.assert_allclose(s.signal, exp, rtol=1e-6, atol=1e-6)
    with h5py.File(out, "r") as h5:
        names = [str(n) for n in h5.attrs["label_names"]]
        assert [str(n) for n in h5.attrs["lead_names"]][3:6] == ["AVR", "AVL", "AVF"]
        assert h5["labels"][:, names.index("AF")].tolist() == [1, 0]
        assert h5["labels"][:, names.index("ST")].tolist() == [0, 1]
        assert h5["is_male"][()].tolist() == [1, 0]
