import ctypes
import hashlib
import logging
import math
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from fractions import Fraction
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from time import perf_counter

import numpy as np

try:
    import tlsh as _tlsh
except (ImportError, OSError):
    _tlsh = None

DAY = timedelta(days=1)
PHASES = ("train", "val", "cal", "blind")
DATASET_IDS = {"EMBER2024": 0, "BODMAS": 1}
MISSING_TAGS = frozenset(
    ("", "none", "null", "nan", "na", "unknown", "singleton", "unlabeled", "benign")
)
PACKER_PREFIXES = (
    "upx",
    ".upx",
    "upx0",
    "upx1",
    "upx2",
    ".aspack",
    ".adata",
    ".mpress",
    ".petite",
    ".nsp",
    ".packed",
    ".themida",
    ".vmp",
)
DIGEST = re.compile(r"(?:T1)?([0-9A-F]{70})")
BODMAS_GROUPS = (
    slice(0, 256),
    slice(256, 512),
    slice(512, 616),
    slice(616, 963),
    slice(963, 2381),
)
EMBER_GROUPS = (
    np.r_[0:7, 696:770, 2405:2568],
    slice(770, 994),
    slice(994, 2405),
    slice(519, 696),
    slice(7, 519),
)

_symbols = (np.arange(256, dtype=np.int16)[:, None] >> np.arange(0, 8, 2)) & 3
_diff = np.abs(_symbols[:, None, :] - _symbols[None, :, :])
BYTE_DIFF_LUT = np.where(_diff == 3, 6, _diff).sum(axis=2, dtype=np.uint8)


def mod_diff(a, b, modulus):
    difference = abs(a - b)
    return min(difference, modulus - difference)


def l1_diff(left, right):
    return int(BYTE_DIFF_LUT[left, right].sum())


def _length_cost(diff):
    return diff if diff <= 1 else 12 * diff


def _q_cost(diff):
    return diff if diff <= 1 else 12 * (diff - 1)


HEADER_OFFSETS = tuple(
    (dl, dq1, dq2, cost)
    for dl in range(-2, 3)
    for dq1 in range(-3, 4)
    for dq2 in range(-3, 4)
    if (cost := _length_cost(abs(dl)) + _q_cost(abs(dq1)) + _q_cost(abs(dq2))) <= 30
)
_SORTED_HEADER_OFFSETS = tuple(sorted(HEADER_OFFSETS, key=lambda entry: entry[3]))
_TLSH_DEDUP_C_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint8_t *data;
    uint32_t len;
    uint32_t cap;
} Bucket;

static inline int bucket_match(
    const Bucket *b,
    const uint8_t *q,
    uint8_t thresh,
    const uint8_t *lut,
    uint64_t *compared
) {
    const uint32_t n = b->len;
    const uint8_t *p = b->data;
    *compared += n;
    for (uint32_t i = 0; i < n; i++, p += 33) {
        uint16_t d = (uint16_t)(p[32] != q[32]);
        for (int k = 0; k < 32; k += 4) {
            d += (uint16_t)lut[((uint32_t)p[k] << 8) | q[k]]
               + (uint16_t)lut[((uint32_t)p[k + 1] << 8) | q[k + 1]]
               + (uint16_t)lut[((uint32_t)p[k + 2] << 8) | q[k + 2]]
               + (uint16_t)lut[((uint32_t)p[k + 3] << 8) | q[k + 3]];
            if (d > thresh) {
                goto next_cand;
            }
        }
        return 1;
    next_cand:;
    }
    return 0;
}

int tlsh_dedup_exact(
    int64_t n_rows,
    const int32_t *headers,
    const uint8_t *packed,
    const uint8_t *lut,
    int32_t n_offsets,
    const int8_t *off_dl,
    const int8_t *off_dq1,
    const int8_t *off_dq2,
    const uint8_t *off_thresh,
    uint8_t *keep_out,
    uint64_t *stats_out
) {
    Bucket *buckets = (Bucket *)calloc(65536, sizeof(Bucket));
    if (!buckets) {
        return -1;
    }
    uint64_t near_dups = 0, compared = 0, potential = 0, indexed = 0;
    int status = 0;
    for (int64_t i = 0; i < n_rows; i++) {
        int32_t h = headers[i];
        if (h < 0) {
            keep_out[i] = 1;
            continue;
        }
        potential += indexed;
        const uint8_t *q = packed + (size_t)i * 33;
        int l = (h >> 8) & 255;
        int q1 = (h >> 4) & 15;
        int q2 = h & 15;
        int matched = 0;
        for (int o = 0; o < n_offsets; o++) {
            int nl = (l + off_dl[o]) & 255;
            int nq1 = (q1 + off_dq1[o]) & 15;
            int nq2 = (q2 + off_dq2[o]) & 15;
            const Bucket *b = &buckets[(nl << 8) | (nq1 << 4) | nq2];
            if (b->len && bucket_match(b, q, off_thresh[o], lut, &compared)) {
                matched = 1;
                break;
            }
        }
        if (matched) {
            keep_out[i] = 0;
            near_dups++;
        } else {
            keep_out[i] = 1;
            Bucket *b = &buckets[h];
            if (b->len == b->cap) {
                uint32_t ncap = b->cap ? b->cap * 2 : 16;
                uint8_t *grown = (uint8_t *)realloc(b->data, (size_t)ncap * 33);
                if (!grown) {
                    status = -1;
                    break;
                }
                b->data = grown;
                b->cap = ncap;
            }
            memcpy(b->data + (size_t)b->len * 33, q, 33);
            b->len++;
            indexed++;
        }
    }
    for (int h = 0; h < 65536; h++) {
        free(buckets[h].data);
    }
    free(buckets);
    stats_out[0] = near_dups;
    stats_out[1] = compared;
    stats_out[2] = potential;
    stats_out[3] = indexed;
    return status;
}
"""
_TLSH_NATIVE_LIB = None


def _load_tlsh_native_lib():
    global _TLSH_NATIVE_LIB
    if _TLSH_NATIVE_LIB is not None:
        return _TLSH_NATIVE_LIB or None
    compiler = next(
        (shutil.which(c) for c in ("gcc", "cc", "clang") if shutil.which(c)), None
    )
    if compiler is None:
        _TLSH_NATIVE_LIB = False
        return None
    digest = hashlib.sha256(_TLSH_DEDUP_C_SOURCE.encode("utf-8")).hexdigest()[:16]
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    so_path = Path(tempfile.gettempdir()) / f"decon_triage_tlsh_{digest}{ext}"
    try:
        if not so_path.is_file():
            pid = os.getpid()
            c_tmp = so_path.with_name(f".{so_path.stem}.{pid}.c")
            so_tmp = so_path.with_name(f".{so_path.stem}.{pid}{ext}")
            try:
                c_tmp.write_text(_TLSH_DEDUP_C_SOURCE, encoding="utf-8")
                subprocess.run(
                    [
                        compiler,
                        "-O3",
                        "-shared",
                        "-fPIC",
                        str(c_tmp),
                        "-o",
                        str(so_tmp),
                    ],
                    check=True,
                    capture_output=True,
                )
                so_tmp.replace(so_path)
            finally:
                c_tmp.unlink(missing_ok=True)
                so_tmp.unlink(missing_ok=True)
        lib = ctypes.CDLL(str(so_path))
        lib.tlsh_dedup_exact.restype = ctypes.c_int
        _TLSH_NATIVE_LIB = lib
        return lib
    except (OSError, subprocess.SubprocessError) as exc:
        logging.getLogger(__name__).warning(
            "Falling back to Python TLSH dedup: %s", exc
        )
        _TLSH_NATIVE_LIB = False
        return None


@dataclass(frozen=True)
class TLSH:
    digest: str
    header: tuple
    packed: bytes


def parse_tlsh(value):
    match = DIGEST.fullmatch(value.strip().upper()) if isinstance(value, str) else None
    if match is None:
        return None
    raw = bytes.fromhex(match[1])
    checksum, length, q = ((v >> 4) | ((v & 15) << 4) for v in raw[:3])
    return TLSH(
        "T1" + match[1], (length, q & 15, q >> 4), raw[3:][::-1] + bytes((checksum,))
    )


def _distance(left, right):
    l, q1, q2 = left.header
    r, u1, u2 = right.header
    x, y = (np.frombuffer(d.packed, dtype=np.uint8) for d in (left, right))
    return (
        _length_cost(mod_diff(l, r, 256))
        + _q_cost(mod_diff(q1, u1, 16))
        + _q_cost(mod_diff(q2, u2, 16))
        + int(x[-1] != y[-1])
        + l1_diff(x[:-1], y[:-1])
    )


def tlsh_distance(left, right, *, native=True):
    left, right = parse_tlsh(left), parse_tlsh(right)
    if left is None or right is None:
        raise ValueError("Expected two valid TLSH digests")
    if native and _tlsh is not None:
        return _tlsh.diff(left.digest, right.digest)
    return _distance(left, right)


@lru_cache(maxsize=1024)
def _neighbors(header):
    l, q1, q2 = header
    return tuple(
        (((l + dl) % 256, (q1 + d1) % 16, (q2 + d2) % 16), 30 - cost)
        for dl, d1, d2, cost in HEADER_OFFSETS
    )


def _bucket_match(bucket, query, threshold):
    values = np.frombuffer(bucket, dtype=np.uint8).reshape(-1, 33)
    body = BYTE_DIFF_LUT[values[:, :-1], query[:-1]].sum(axis=1, dtype=np.uint16)
    return np.any(body + (values[:, -1] != query[-1]) <= threshold)


def utc_timestamp(value):
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, UTC)
    stamp = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    return stamp.replace(tzinfo=UTC) if stamp.tzinfo is None else stamp.astimezone(UTC)


def midnight(day):
    return datetime.combine(day, time.min, UTC)


def dates(start, stop):
    return (start + i * DAY for i in range((stop - start).days))


def _ordered(rows):
    return sorted(
        rows,
        key=lambda r: (
            utc_timestamp(r["timestamp"]),
            r["sha256"],
            r.get("source_member_index", 0),
            r.get("source_row_index", 0),
        ),
    )


def deduplicate(rows, dataset="EMBER2024", *, brute_force=False, use_native_accel=True):
    start = perf_counter()
    ordered = _ordered(rows)
    seen = set()
    retained = []
    buckets = defaultdict(bytearray)
    prefix = []
    exact = near = invalid = compared = potential = indexed = 0

    native_lib = (
        _load_tlsh_native_lib()
        if dataset == "EMBER2024" and not brute_force and use_native_accel
        else None
    )
    if native_lib is not None and ordered:
        sha_rows = []
        headers = []
        packed_chunks = []
        for row in ordered:
            sha256 = row["sha256"]
            if sha256 in seen:
                exact += 1
                continue
            seen.add(sha256)
            digest = parse_tlsh(row.get("tlsh"))
            if digest is None:
                invalid += 1
                headers.append(-1)
                packed_chunks.append(b"\x00" * 33)
            else:
                l_val, q1, q2 = digest.header
                headers.append((l_val << 8) | (q1 << 4) | q2)
                packed_chunks.append(digest.packed)
            sha_rows.append(row)
        n_sha = len(sha_rows)
        if n_sha:
            hdr_arr = np.asarray(headers, dtype=np.int32)
            pak_arr = np.frombuffer(b"".join(packed_chunks), dtype=np.uint8)
            lut_arr = np.ascontiguousarray(BYTE_DIFF_LUT, dtype=np.uint8)
            off_dl = np.array([o[0] for o in _SORTED_HEADER_OFFSETS], dtype=np.int8)
            off_dq1 = np.array([o[1] for o in _SORTED_HEADER_OFFSETS], dtype=np.int8)
            off_dq2 = np.array([o[2] for o in _SORTED_HEADER_OFFSETS], dtype=np.int8)
            off_th = np.array(
                [30 - o[3] for o in _SORTED_HEADER_OFFSETS], dtype=np.uint8
            )
            keep_out = np.zeros(n_sha, dtype=np.uint8)
            stats_out = np.zeros(4, dtype=np.uint64)
            rc = native_lib.tlsh_dedup_exact(
                ctypes.c_int64(n_sha),
                hdr_arr.ctypes.data_as(ctypes.c_void_p),
                pak_arr.ctypes.data_as(ctypes.c_void_p),
                lut_arr.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_int32(len(_SORTED_HEADER_OFFSETS)),
                off_dl.ctypes.data_as(ctypes.c_void_p),
                off_dq1.ctypes.data_as(ctypes.c_void_p),
                off_dq2.ctypes.data_as(ctypes.c_void_p),
                off_th.ctypes.data_as(ctypes.c_void_p),
                keep_out.ctypes.data_as(ctypes.c_void_p),
                stats_out.ctypes.data_as(ctypes.c_void_p),
            )
            if rc != 0:
                raise MemoryError("Native TLSH deduplication allocation failed")
            near = int(stats_out[0])
            compared = int(stats_out[1])
            potential = int(stats_out[2])
            indexed = int(stats_out[3])
            retained = [row for row, keep in zip(sha_rows, keep_out) if keep]
    else:
        for row in ordered:
            sha256 = row["sha256"]
            if sha256 in seen:
                exact += 1
                continue
            seen.add(sha256)
            digest = parse_tlsh(row.get("tlsh")) if dataset == "EMBER2024" else None
            if digest is None:
                invalid += 1
            else:
                potential += indexed
                if brute_force:
                    match = False
                    for previous in prefix:
                        compared += 1
                        distance = (
                            _tlsh.diff(digest.digest, previous.digest)
                            if _tlsh is not None
                            else _distance(digest, previous)
                        )
                        if distance <= 30:
                            match = True
                            break
                    if not match:
                        prefix.append(digest)
                else:
                    query = np.frombuffer(digest.packed, dtype=np.uint8)
                    match = False
                    for header, threshold in _neighbors(digest.header):
                        bucket = buckets.get(header)
                        if bucket:
                            compared += len(bucket) // 33
                            if _bucket_match(bucket, query, threshold):
                                match = True
                                break
                    if not match:
                        buckets[digest.header].extend(digest.packed)
                if match:
                    near += 1
                    continue
                indexed += 1
            retained.append(row)
    elapsed = perf_counter() - start
    metrics = {
        "physical_rows": len(ordered),
        "retained_arrival_events": len(retained),
        "exact_sha256_dups_dropped": exact,
        "tlsh_dups_dropped": near,
        "tlsh_invalid_or_missing_kept": invalid,
        "tlsh_dedup_wall_seconds": elapsed,
        "tlsh_dedup_rows_per_sec": len(ordered) / elapsed,
        "tlsh_peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (2**20 if sys.platform == "darwin" else 2**10),
        "tlsh_candidate_prune_ratio": potential / compared if compared else None,
    }
    logging.getLogger(__name__).info("dedup %s %s", dataset, metrics)
    return retained, metrics


def brute_force_deduplicate(rows, dataset="EMBER2024"):
    return deduplicate(rows, dataset, brute_force=True)


def is_missing_raw(value):
    return value is None or (
        isinstance(value, (float, np.floating)) and math.isnan(float(value))
    )


def norm_family(value):
    return "" if is_missing_raw(value) else str(value).strip().lower()


def is_packed_benign(row, dataset="EMBER2024"):
    if dataset == "BODMAS":
        return None
    if row["label"] != 0:
        return False
    secs = (row.get("section") or {}).get("sections", []) or []
    gen_ent = float((row.get("general") or {}).get("entropy", 0))
    for sec in secs:
        entropy = float(sec.get("entropy", 0))
        props = sec.get("props", [])
        if (
            str(sec.get("name", "")).strip().lower().startswith(PACKER_PREFIXES)
            or (entropy >= 7.2 and gen_ent >= 6.8)
            or (entropy >= 7.0 and "MEM_EXECUTE" in props and "MEM_WRITE" in props)
            or (int(sec.get("vsize", 0)) > 0 and int(sec.get("size", 0)) == 0)
        ):
            return True
    return False


@dataclass(frozen=True)
class Stream:
    dataset: str
    x: np.ndarray
    y: np.ndarray
    timestamps: tuple[datetime, ...]
    families: tuple[str, ...]
    packed: np.ndarray
    cuts: tuple[int, int, int, int, int]
    groups: tuple
    ember_start: date | None = None

    def ranks(self, phase):
        i = PHASES.index(phase)
        return range(self.cuts[i], self.cuts[i + 1])

    def phase_days(self, phase):
        if self.ember_start is not None:
            i = PHASES.index(phase)
            start, stop = (
                self.ember_start + timedelta(weeks=w)
                for w in (0, 40, 46, 52, 64)[i : i + 2]
            )
            return start, stop - DAY
        ranks = self.ranks(phase)
        return self.timestamps[ranks.start].date(), self.timestamps[
            ranks.stop - 1
        ].date()

    def weekly_rate(self, phase):
        first, last = self.phase_days(phase)
        return Fraction(7 * len(self.ranks(phase)), (last - first).days + 1)


def split_stream(
    rows, dataset, *, ember_start=None, groups=None, dedup=True, matrix=None
):
    ordered = deduplicate(rows, dataset)[0] if dedup else rows
    timestamps = tuple(utc_timestamp(r["timestamp"]) for r in ordered)
    count = len(ordered)
    if dataset == "EMBER2024":
        if not timestamps:
            raise ValueError("ineligible_empty_phase")
        ember_start = timestamps[0].date() if ember_start is None else ember_start
        ticks = np.array([(stamp.date() - ember_start).days for stamp in timestamps])
        if np.any((ticks < 0) | (ticks >= 448)):
            raise ValueError("EMBER2024 arrival outside the locked 64-week calendar")
        cuts = (0, *map(int, np.searchsorted(ticks, [280, 322, 364])), count)
    else:
        cuts = (0, *(count * p // 100 for p in (60, 70, 80)), count)
    labels = [r["label"] for r in ordered]
    if any(y not in (0, 1) for y in labels):
        raise ValueError("Expected binary publisher labels")
    y = np.array(labels, dtype=np.int8)
    if any(a == b for a, b in pairwise(cuts)) or any(
        set(y[a:b]) != {0, 1} for a, b in pairwise(cuts[:3])
    ):
        raise ValueError("ineligible_empty_phase")
    packed = np.array(
        [
            r["packed_benign"] if "packed_benign" in r else is_packed_benign(r, dataset)
            for r in ordered
        ]
    )
    if matrix is None:
        matrix = np.asarray([r["x"] for r in ordered], dtype=np.float32)
    return Stream(
        dataset,
        matrix,
        y,
        timestamps,
        tuple(norm_family(r.get("family")) for r in ordered),
        packed,
        cuts,
        groups
        if groups is not None
        else (EMBER_GROUPS if dataset == "EMBER2024" else BODMAS_GROUPS),
        ember_start,
    )


def Fam_pre(stream):
    return frozenset(
        f
        for f, y in zip(stream.families[: stream.cuts[3]], stream.y[: stream.cuts[3]])
        if y == 1 and f not in MISSING_TAGS
    )


def generate_synthetic_stream(dataset="EMBER2024", seed=42, rows_per_week=96, dim=20):
    rng = np.random.default_rng(seed)
    start = date(2024, 1, 1)
    weekly_counts = (
        (rows_per_week,) * 64
        if isinstance(rows_per_week, int)
        else tuple(rows_per_week)
    )
    if dim < 5 or len(weekly_counts) != 64 or min(weekly_counts) < 2:
        raise ValueError(
            "Synthetic stream requires 64 weeks and at least five features"
        )
    count = sum(weekly_counts)
    y = rng.integers(0, 2, count)
    x = rng.normal(size=(count, dim)).astype(np.float32)
    x[:, :3] += (2 * y[:, None] - 1) * 1.35
    rows = []
    schedule = (
        (week, within, size)
        for week, size in enumerate(weekly_counts)
        for within in range(size)
    )
    for i, (week, within, size) in enumerate(schedule):
        burst = week >= 52 and week % 3 == 1 and within % 4 == 0
        if burst:
            x[i, 3:] += 2.5
        packed = y[i] == 0 and i % 5 == 0
        rows.append(
            {
                "timestamp": midnight(start)
                + timedelta(weeks=week, days=7 * within / size),
                "sha256": hashlib.sha256(str(i).encode()).hexdigest(),
                "label": int(y[i]),
                "family": ("new" if burst else "seen") if y[i] else None,
                "x": x[i],
                "general": {"entropy": 7.0 if packed else 4.0},
                "section": {
                    "sections": [{"name": ".upx", "entropy": 7.5}] if packed else []
                },
            }
        )
    groups = tuple(np.array_split(np.arange(dim), 5))
    return split_stream(rows, dataset, groups=groups)
