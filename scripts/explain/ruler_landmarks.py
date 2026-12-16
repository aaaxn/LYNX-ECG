"""Median-beat ruler landmarks of every exam of a raw 12-lead HDF5, for the ``ruler``
block of explain_audit.py (``--ruler-csv``).

The ruler measures one median beat per exam from the signal alone. No model output and
no label enters this file.

Rhythm: NeuroKit2 R peaks (method "neurokit") on each of the 8 recorded leads. The rhythm
lead is the lead whose heart rate (60 / mean RR) is nearest to the median of the 8.

Intervals: one median beat per lead (beats whose QRS correlates >= 0.9 with the median
QRS), interpolated to 1 kHz. Spatial velocity v(t) = sqrt(sum over the 8 recorded leads of
(dx/dt)^2). QRS onset and offset: walking away from the velocity peak, the first run of
QRS_RUN ms below QRS_ON (QRS_OFF) times the peak. P onset: in the window before the QRS,
the largest deflection from the window's straight baseline is the P wave; from the
velocity peak of its upslope, walking back, the first run of P_RUN ms below P_FRAC times
that peak. These four thresholds were tuned on the odd records of LUDB and tested on the
even records.

P offset is an extension of this ruler with no LUDB check: the P-onset rule walked the
other way, from the velocity peak of the P downslope (between the P apex and the end of
the window), forward to the first run of P_RUN ms below P_FRAC times that peak.

Output, one row per exam (``exam_id`` is the row of the raw file): heart rate, R-R
irregularity, QRS and PR (ms), the number of beats in the median beat, the V1 terminal
force, the landmarks p_on, p_off, q_on and q_off in ms from the median beat's R peak, the
P amplitude, the rhythm lead's R peaks in seconds of the record (``peaks_s``), and the
quality flags: ``quality_qrs`` (at least 5 beats in the median beat, heart-rate spread
across leads at most 5 bpm, rr_nmad below 0.07, a QRS) and ``quality_pr`` (also a PR, a P
amplitude of at least 0.05 mV and a P offset).
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import h5py
import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt

LEADS = ("DI", "DII", "DIII", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
RECORDED = [0, 1, 6, 7, 8, 9, 10, 11]
V1 = 6
QRS_ON, QRS_OFF, QRS_RUN = 0.04, 0.08, 6
P_FRAC, P_RUN = 0.4, 20


def clean(sig: np.ndarray, fs: float) -> np.ndarray:
    """Zero-phase 0.5-40 Hz band-pass of [12, T] mV; NaN samples become 0."""
    sos = butter(3, [0.5, 40.0], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, np.nan_to_num(np.asarray(sig, dtype=np.float64)), axis=1)


def rpeaks(x: np.ndarray, fs: float) -> np.ndarray:
    if np.std(x) < 1e-3:
        return np.empty(0, dtype=int)
    try:
        _, info = nk.ecg_peaks(x, sampling_rate=round(fs), method="neurokit")
    except (ValueError, IndexError, ZeroDivisionError):
        return np.empty(0, dtype=int)
    return np.asarray(info["ECG_R_Peaks"], dtype=int)


def rhythm(x12: np.ndarray, fs: float) -> dict:
    """Heart rate (60 / mean RR) and RR irregularity from the R peaks."""
    peaks = {i: rpeaks(x12[i], fs) for i in RECORDED}
    hr = {i: 60.0 * fs / np.diff(p).mean() for i, p in peaks.items() if len(p) >= 3}
    if not hr:
        return {
            "hr": np.nan,
            "hr_leads": 0,
            "hr_spread": np.nan,
            "lead": -1,
            "peaks": np.empty(0, dtype=int),
            "n_beats": 0,
            "rr_cv": np.nan,
            "rr_nrmssd": np.nan,
            "rr_nmad": np.nan,
        }
    med = float(np.median(list(hr.values())))
    lead = min(hr, key=lambda i: (abs(hr[i] - med), i != 1))
    p = peaks[lead]
    rr = np.diff(p) / fs
    d = np.diff(rr)
    return {
        "hr": float(hr[lead]),
        "hr_leads": len(hr),
        "hr_spread": float(np.ptp(list(hr.values()))),
        "lead": lead,
        "peaks": p,
        "n_beats": len(p),
        "rr_cv": float(rr.std() / rr.mean()),
        "rr_nrmssd": float(np.sqrt(np.mean(d**2)) / rr.mean()),
        "rr_nmad": float(np.median(np.abs(d)) / np.median(rr)),
    }


def median_beat(
    x12: np.ndarray, fs: float, peaks: np.ndarray
) -> tuple[np.ndarray, int, float, int] | None:
    """Median beat [12, L] at 1 kHz, the R index in it (ms), the median RR (s), the number of beats used."""
    rr_med = float(np.median(np.diff(peaks))) / fs
    pre, post = round(min(0.50, 0.70 * rr_med) * fs), round(min(0.50, 0.65 * rr_med) * fs)
    ok = [p for p in peaks if p - pre >= 0 and p + post < x12.shape[1]]
    if len(ok) < 3:
        return None
    beats = np.stack([x12[:, p - pre : p + post] for p in ok])
    w = round(0.1 * fs)
    q = beats[:, RECORDED, pre - w : pre + w].reshape(len(ok), -1)
    med = np.median(q, axis=0)
    if np.std(med) == 0:
        return None
    sel = np.array([np.std(b) > 0 and np.corrcoef(b, med)[0, 1] >= 0.9 for b in q])
    if sel.sum() < 3:
        sel = np.ones(len(ok), dtype=bool)
    t = np.median(beats[sel], axis=0)
    told = np.arange(t.shape[1]) / fs * 1000.0
    return (
        CubicSpline(told, t, axis=1)(np.arange(0.0, told[-1], 1.0)),
        round(pre / fs * 1000),
        rr_med,
        int(sel.sum()),
    )


def run_below(v: np.ndarray, start: int, step: int, thr: float, w: int) -> int | None:
    """Walk from start in direction step; the index nearest to start of the first run of w samples below thr."""
    i, run = start, 0
    while 0 <= i < len(v):
        run = run + 1 if v[i] < thr else 0
        if run >= w:
            return i - step * (w - 1)
        i += step
    return None


def qrs_bounds(tm: np.ndarray, c: int) -> tuple[int, int] | None:
    v = uniform_filter1d(np.sqrt((np.gradient(tm[RECORDED], axis=1) ** 2).sum(0)), 9)
    lo = max(0, c - 60)
    pk = lo + int(np.argmax(v[lo : c + 60]))
    on, off = (
        run_below(v, pk, -1, QRS_ON * v[pk], QRS_RUN),
        run_below(v, pk, +1, QRS_OFF * v[pk], QRS_RUN),
    )
    return None if on is None or off is None else (on, off)


def p_onset(tm: np.ndarray, on: int, rr_med: float) -> int | None:
    span = int(min(420, (rr_med - 0.44 * np.sqrt(rr_med)) * 1000, on - 5))
    a, b = on - span, on - 30
    if b - a < 60:
        return None
    seg = tm[RECORDED, a:b]
    ramp = np.linspace(0, 1, seg.shape[1])
    det = seg - (
        seg[:, :10].mean(1, keepdims=True) * (1 - ramp) + seg[:, -10:].mean(1, keepdims=True) * ramp
    )
    tp = int(np.argmax(uniform_filter1d(np.sqrt((det**2).sum(0)), 21)))
    if tp < 5:
        return None
    v = np.sqrt((np.gradient(uniform_filter1d(tm[RECORDED], 21, axis=1), axis=1) ** 2).sum(0))
    tu = a + int(np.argmax(v[a : a + tp + 1]))
    k = run_below(v, tu, -1, P_FRAC * v[tu], P_RUN)
    return k if k is not None and k > a else None


def intervals(x12: np.ndarray, fs: float, r: dict) -> dict:
    """QRS duration and PR (P onset to QRS onset) in ms, and the V1 terminal force in mV.

    v1_term is the mean of V1 over the last 40 ms of the QRS minus V1 at the QRS onset: positive for
    the terminal R' of RBBB, negative for the terminal S of LBBB and of a normal QRS.
    """
    out = {
        "qrs": np.nan,
        "pr": np.nan,
        "v1_term": np.nan,
        "tmpl": None,
        "q_on": -1,
        "q_off": -1,
        "p_on": -1,
        "c": -1,
        "tmpl_beats": 0,
    }
    mb = median_beat(x12, fs, r["peaks"]) if r["n_beats"] >= 4 else None
    if mb is None:
        return out
    tm, c, rr_med, nb = mb
    out |= {"tmpl": tm, "c": c, "tmpl_beats": nb}
    qb = qrs_bounds(tm, c)
    if qb is None:
        return out
    on, off = qb
    out |= {
        "qrs": float(off - on),
        "q_on": on,
        "q_off": off,
        "v1_term": float(
            tm[V1, max(on, off - 40) : off + 1].mean() - tm[V1, max(0, on - 10) : on + 1].mean()
        ),
    }
    p = p_onset(tm, on, rr_med)
    if p is not None:
        out |= {"pr": float(on - p), "p_on": p}
    return out


def measure(sig12: np.ndarray, fs: float) -> dict:
    x = clean(sig12, fs)
    r = rhythm(x, fs)
    return r | intervals(x, fs, r) | {"x": x, "fs": fs}


def p_offset(tm: np.ndarray, p_on: int, on: int, rr_med: float) -> int | None:
    span = int(min(420, (rr_med - 0.44 * np.sqrt(rr_med)) * 1000, on - 5))
    a, b = on - span, on - 30
    seg = tm[RECORDED, a:b]
    ramp = np.linspace(0, 1, seg.shape[1])
    det = seg - (
        seg[:, :10].mean(1, keepdims=True) * (1 - ramp) + seg[:, -10:].mean(1, keepdims=True) * ramp
    )
    tp = a + int(np.argmax(uniform_filter1d(np.sqrt((det**2).sum(0)), 21)))
    if tp >= b - 1:
        return None
    v = np.sqrt((np.gradient(uniform_filter1d(tm[RECORDED], 21, axis=1), axis=1) ** 2).sum(0))
    td = tp + int(np.argmax(v[tp:b]))
    k = run_below(v, td, +1, P_FRAC * v[td], P_RUN)
    return k if k is not None and p_on < k < on else None


def exam_row(raw: Path, e: int) -> dict:
    with h5py.File(raw, "r") as f:
        x = np.asarray(f["tracings"][e], dtype=np.float64)
        fs = float(f.attrs["sampling_rate"])
    rows = np.flatnonzero(np.abs(x).sum(1) > 0)
    x = x[rows[0] : rows[-1] + 1].T
    m = measure(x, fs)
    c = m["c"]

    def rel(k: int | None) -> float:
        return float(k - c) if k is not None and k >= 0 else np.nan

    p_off = p_amp = None
    if m["p_on"] >= 0:
        rr_med = float(np.median(np.diff(m["peaks"]))) / fs
        p_off = p_offset(m["tmpl"], m["p_on"], m["q_on"], rr_med)
        s = m["tmpl"][1, m["p_on"] : m["q_on"] + 1]
        p_amp = float(np.abs(s - s[0]).max())
    keys = ("hr", "hr_spread", "n_beats", "rr_nmad", "qrs", "pr", "tmpl_beats", "v1_term")
    return (
        {"exam_id": e}
        | {k: m[k] for k in keys}
        | {
            "p_on": rel(m["p_on"]),
            "p_off": rel(p_off),
            "q_on": rel(m["q_on"]),
            "q_off": rel(m["q_off"]),
            "p_amp": np.nan if p_amp is None else p_amp,
            "peaks_s": " ".join(f"{(rows[0] + p) / fs:.4f}" for p in m["peaks"]),
        }
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw", type=Path, required=True, help="HDF5 with tracings [N, T, 12] in mV")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    with h5py.File(args.raw, "r") as f:
        n = f["tracings"].shape[0]
    with Pool(args.workers) as pool:
        rows = pool.starmap(exam_row, [(args.raw, e) for e in range(n)], chunksize=8)
    d = pd.DataFrame(rows)
    qrs = (d.tmpl_beats >= 5) & (d.hr_spread <= 5) & (d.rr_nmad < 0.07) & d.qrs.notna()
    d["quality_qrs"] = qrs
    d["quality_pr"] = qrs & d.pr.notna() & (d.p_amp >= 0.05) & d.p_off.notna()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
