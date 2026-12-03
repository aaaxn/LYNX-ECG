import json

import pytest
from rhythm_lead_summary import load, variant_keys, verdicts_with

pytestmark = pytest.mark.unit

INTERVENTIONS = {
    "intact": [],
    "template": [],
    "template_rr": [],
    "shuffled_0": [],
    "shuffled_1": [],
    "rr_regularized": [],
    "rr_irregularized_0": [],
    "rr_irregularized_1": [],
}


def test_template_family_excludes_template_rr():
    assert variant_keys(INTERVENTIONS, "template") == ["template"]
    assert variant_keys(INTERVENTIONS, "template_rr") == ["template_rr"]


def test_random_families_keep_every_draw():
    assert variant_keys(INTERVENTIONS, "shuffled") == ["shuffled_0", "shuffled_1"]
    assert variant_keys(INTERVENTIONS, "rr_regularized") == ["rr_regularized"]
    assert variant_keys(INTERVENTIONS, "rr_irregularized") == [
        "rr_irregularized_0",
        "rr_irregularized_1",
    ]


def _report(seed: int, thresholds: list[float] | None, blocks: list[bool]) -> dict:
    report = {
        "seed": seed,
        "class_order": ["SB", "AF"],
        "exams": [
            {"exam_id": str(i), **({"interventions": {}} if has else {})}
            for i, has in enumerate(blocks)
        ],
    }
    if thresholds is not None:
        report["decision_thresholds"] = thresholds
    return report


def test_load_rejects_a_report_without_checkpoint_thresholds(tmp_path):
    paths = []
    for seed, thresholds in ((1, [0.02, 0.1]), (2, None)):
        path = tmp_path / f"s{seed}.json"
        path.write_text(json.dumps(_report(seed, thresholds, [True])))
        paths.append(path)

    with pytest.raises(SystemExit, match="decision_thresholds"):
        load(paths)


def test_each_verdict_carries_the_thresholds_of_its_own_seed():
    reports = [
        _report(1, [0.02, 0.1], [True, False, True]),
        _report(2, [0.3, 0.4], [False, True, True]),
    ]

    verdicts, thresholds = verdicts_with(reports, "interventions")

    assert [e["exam_id"] for e in verdicts] == ["0", "2", "1", "2"]
    assert thresholds.tolist() == [[0.02, 0.1], [0.02, 0.1], [0.3, 0.4], [0.3, 0.4]]
