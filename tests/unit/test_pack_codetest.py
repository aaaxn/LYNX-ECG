import h5py
import numpy as np
import pandas as pd
import pytest
from pack_codetest import pack

from dataset.loaders.code15 import Code15Loader

pytestmark = pytest.mark.unit


def _write_release(release, tracings):
    (release / "annotations").mkdir(parents=True)
    with h5py.File(release / "ecg_tracings.hdf5", "w") as h5:
        h5.create_dataset("tracings", data=tracings)
    n = len(tracings)
    pd.DataFrame({name: [0] * n for name in ["1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"]}).to_csv(
        release / "annotations" / "gold_standard.csv", index=False
    )
    pd.DataFrame({"age": [50] * n, "sex": ["M"] * n}).to_csv(
        release / "attributes.csv", index=False
    )


def test_pack_writes_limb_leads_in_canonical_order(tmp_path):
    rng = np.random.default_rng(0)
    di = rng.standard_normal((2, 4096))
    dii = rng.standard_normal((2, 4096))
    avr, avl, avf = -(di + dii) / 2, di - dii / 2, dii - di / 2
    precordial = [rng.standard_normal((2, 4096)) for _ in range(6)]
    # The public release stores DI, DII, DIII, AVL, AVF, AVR, V1..V6 (its README).
    stored = np.stack([di, dii, dii - di, avl, avf, avr, *precordial], axis=2)
    release = tmp_path / "release"
    _write_release(release, stored)
    output = tmp_path / "codetest_raw.hdf5"

    pack(release, output)

    samples = list(Code15Loader(output, dataset_source="codetest", sampling_rate=400))
    canonical = np.stack([di, dii, dii - di, avr, avl, avf, *precordial], axis=1)
    for sample, expected in zip(samples, canonical, strict=True):
        np.testing.assert_allclose(sample.signal, expected, rtol=1e-6, atol=1e-6)
    with h5py.File(output, "r") as h5:
        assert [str(name) for name in h5.attrs["lead_names"]][3:6] == ["AVR", "AVL", "AVF"]


def test_pack_keeps_each_label_under_its_own_name(tmp_path):
    release = tmp_path / "release"
    (release / "annotations").mkdir(parents=True)
    with h5py.File(release / "ecg_tracings.hdf5", "w") as h5:
        h5.create_dataset("tracings", data=np.zeros((3, 4096, 12)))
    gold = pd.DataFrame(
        {
            "1dAVb": [1, 0, 0],
            "RBBB": [0, 1, 0],
            "LBBB": [0, 0, 0],
            "SB": [0, 0, 0],
            "AF": [1, 1, 0],
            "ST": [0, 0, 1],
        }
    )
    gold.to_csv(release / "annotations" / "gold_standard.csv", index=False)
    pd.DataFrame({"age": [50, 60, 70], "sex": ["M", "F", "M"]}).to_csv(
        release / "attributes.csv", index=False
    )

    pack(release, tmp_path / "codetest_raw.hdf5")

    with h5py.File(tmp_path / "codetest_raw.hdf5", "r") as h5:
        names = [str(name) for name in h5.attrs["label_names"]]
        labels = h5["labels"][()]
        assert labels[:, names.index("AF")].tolist() == [1, 1, 0]
        assert labels[:, names.index("ST")].tolist() == [0, 0, 1]
        assert h5["exam_id"][()].tolist() == [0, 1, 2]
        assert h5["is_male"][()].tolist() == [1, 0, 1]
