"""Display labels shared by the regional and target-control figure packages.

Both packages render the same three region definitions and the same three ECG
regions, and they are read side by side: the target-control report is presented
as an extension of the regional one. Spelling a method "Legacy fixed" on one
page and "Fixed legacy" on the next reads as two different methods, so the
labels live here once rather than in each figure module.

Machine-facing ordering
(:data:`explain.common_support.PROMINENCE_SUPPORT_METHOD_ORDER`,
:data:`explain.ecg_taxonomy.REGION_ORDER`) and the expected-region map
(:data:`explain.ecg_taxonomy.EXPECTED_REGION`) stay with the definitions they
describe; only shared human-facing labels and semantic colors belong here.
"""

from __future__ import annotations

from explain.common_support import RegionDefinitionMethod

METHOD_LABELS: dict[RegionDefinitionMethod, str] = {
    RegionDefinitionMethod.FIXED_LEGACY: "Legacy fixed",
    RegionDefinitionMethod.FIXED_STANDARDIZED: "Standardized fixed",
    RegionDefinitionMethod.PROMINENCE: "Prominence",
}

REGION_LABELS: dict[str, str] = {"pr": "PR", "qrs": "QRS", "t": "T"}

REGION_COLORS: dict[str, str] = {
    "pr": "#0072B2",
    "qrs": "#D55E00",
    "t": "#009E73",
}
