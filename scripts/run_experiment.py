import argparse
import csv
import hashlib
import io
import json
import logging
import multiprocessing
import os
import pickle
import re
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from datetime import date, datetime
from fractions import Fraction
from importlib import metadata
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit
from zipfile import ZipFile

import numpy as np

try:
    import orjson as _orjson
except ImportError:
    _orjson = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from decon_triage.auditor import run_gate_a, run_gate_b
from decon_triage.config import DECON, PACKER, load_spec
from decon_triage.controller import simulate_exec_run
from decon_triage.models import prepare_model, validation_handoff
from decon_triage.splits import (
    Stream,
    deduplicate,
    generate_synthetic_stream,
    is_packed_benign,
    split_stream,
    utc_timestamp,
)
from decon_triage.stats import audit_coverage, coverage_gate, score_study, summarize_run

HF_SHA = "3d23efef7c0f0b702c5024400cfff4c3744a3832"
THREMBER_SHA = "0ef753e81d98bf209f71b03cd331dfc190b5b54d"
LOGGER = logging.getLogger(__name__)
ARCHIVES = ("Win32_train.zip", "Win32_test.zip")
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
CACHE_SCHEMA_VERSION = 1


def cloud_root(value):
    if value:
        parsed = urlsplit(value)
        if (
            parsed.scheme in ("gs", "gdrive")
            and parsed.netloc
            and parsed.netloc not in (".", "..")
            and not parsed.query
            and not parsed.fragment
            and ".." not in PurePosixPath(parsed.path).parts
        ):
            return value.rstrip("/")
        folder = Path(value)
        if (
            folder.is_absolute()
            and ".." not in folder.parts
            and folder.is_relative_to("/content/drive")
            and folder != Path("/content/drive")
        ):
            return str(folder)
    raise argparse.ArgumentTypeError(
        "Expected gdrive://prefix, gs://bucket[/prefix], or /content/drive/..."
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("dry_run_synthetic", "audit", "pilot_train_val", "full"),
        required=True,
    )
    parser.add_argument("--seeds", nargs="+")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional persistent local directory to cache/reuse extracted EMBER2024 memmap",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable automatic checkpoint resume from --checkpoint-root",
    )
    for name in ("ember-root", "bodmas-root", "checkpoint-root"):
        parser.add_argument("--" + name, type=cloud_root)
    args = parser.parse_args(argv)
    if args.mode == "dry_run_synthetic":
        args.out_dir = args.out_dir.resolve()
        if not args.out_dir.is_relative_to(Path("/tmp").resolve()):
            parser.error("Synthetic output must be under /tmp/")
    else:
        if not args.ember_root or not args.bodmas_root:
            parser.error("Cloud modes require --ember-root and --bodmas-root")
        if args.mode == "full" and not args.checkpoint_root:
            parser.error("Full mode requires --checkpoint-root")
        if sys.platform == "darwin":
            parser.error(
                "Cloud modes run in Colab, where real data and outputs are stored"
            )
    if args.seeds:
        try:
            args.seeds = tuple(
                int(seed) for part in args.seeds for seed in part.split(",")
            )
        except ValueError:
            parser.error("--seeds accepts integers separated by spaces or commas")
        if len(set(args.seeds)) != len(args.seeds) or not set(args.seeds) <= set(
            range(42, 47)
        ):
            parser.error("--seeds must list distinct preregistered seeds 42–46")
    return args


def _gcs_fs():
    import gcsfs

    kwargs = {}
    token_file = os.environ.get("PAPER_GCS_TOKEN_FILE", "").strip()
    if token_file:
        token = Path(token_file).read_text(encoding="utf-8").strip()
        if token:
            from google.oauth2.credentials import Credentials

            kwargs = {
                "token": Credentials(token=token),
                "skip_instance_cache": True,
            }
    return gcsfs.GCSFileSystem(**kwargs)


def _import_paper_drive():
    for candidate in (
        Path(__file__).resolve().parents[2] / "scripts",
        Path(__file__).resolve().parents[1] / "src",
        Path(__file__).resolve().parent,
    ):
        if (candidate / "paper_drive.py").is_file() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    import paper_drive

    return paper_drive


def cloud_open(root, name, mode="rb"):
    if root.startswith("gdrive://"):
        paper_drive = _import_paper_drive()
        uri = f"{root.rstrip('/')}/{name.lstrip('/')}"
        return paper_drive.gdrive_open(uri, mode)
    if root.startswith("gs://"):
        return _gcs_fs().open(f"{root}/{name}", mode)
    path = Path(root) / name
    if "w" in mode:
        path.parent.mkdir(parents=True, exist_ok=True)
    return path.open(mode)


def cloud_exists(root, name):
    if root.startswith("gdrive://"):
        paper_drive = _import_paper_drive()
        uri = f"{root.rstrip('/')}/{name.lstrip('/')}"
        return paper_drive.gdrive_exists(uri)
    if root.startswith("gs://"):
        return bool(_gcs_fs().exists(f"{root}/{name}"))
    return (Path(root) / name).is_file()


def _json_loads(raw):
    return _orjson.loads(raw) if _orjson is not None else json.loads(raw)


def _pinned_extractor():
    from thrember.features import PEFeatureExtractor

    direct_url = metadata.distribution("thrember").read_text("direct_url.json")
    origin = json.loads(direct_url) if direct_url else {}
    if origin.get("vcs_info", {}).get("commit_id") != THREMBER_SHA:
        raise ValueError(
            f"Install thrember from the locked VCS revision {THREMBER_SHA}"
        )
    return PEFeatureExtractor()


_DEFAULT_PINNED_EXTRACTOR = _pinned_extractor
_WORKER_EXTRACTOR = None
_ARCHIVE_COPY_CHUNK_BYTES = 16 * 1024 * 1024


def _ingest_workers(n_members, *, require_default_extractor=False):
    if require_default_extractor and _pinned_extractor is not _DEFAULT_PINNED_EXTRACTOR:
        return 1
    env = os.environ.get("PAPER3_INGEST_WORKERS", "").strip()
    if env:
        return max(1, min(int(env), n_members))
    if n_members < 4:
        return 1
    return max(1, min(os.cpu_count() or 1, 12, n_members))


def _stage_ember_archives(root, cache):
    root_str = str(root)
    if not root_str.startswith(("gs://", "gdrive://")):
        return {name: Path(root_str) / name for name in ARCHIVES}, None

    stage_dir = Path(cache) / "_archives"
    stage_dir.mkdir(parents=True, exist_ok=True)
    local_paths = {}
    for name in ARCHIVES:
        dst = stage_dir / name
        expected_size = None
        if root_str.startswith("gs://"):
            try:
                info = _gcs_fs().info(f"{root_str}/{name}")
                size_val = int(info.get("size") or 0)
                if size_val > 0:
                    expected_size = size_val
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                LOGGER.warning("Could not query remote size for %s: %s", name, exc)
        if dst.is_file() and dst.stat().st_size > 0:
            actual = dst.stat().st_size
            if expected_size is None or actual == expected_size:
                LOGGER.info(
                    "Reusing locally staged EMBER2024 archive %s (%d bytes)",
                    dst,
                    actual,
                )
                local_paths[name] = dst
                continue
        t0 = time.perf_counter()
        LOGGER.info("Staging EMBER2024 archive %s from %s -> %s", name, root_str, dst)
        tmp = stage_dir / f".{name}.tmp.{os.getpid()}"
        try:
            with cloud_open(root_str, name, "rb") as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out, length=_ARCHIVE_COPY_CHUNK_BYTES)
            actual = tmp.stat().st_size
            if actual <= 0 or (expected_size is not None and actual != expected_size):
                raise OSError(
                    f"Incomplete staged archive {name}: got {actual} bytes, expected {expected_size}"
                )
            tmp.replace(dst)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        dt = max(time.perf_counter() - t0, 1e-6)
        LOGGER.info(
            "Staged %s (%.2f GiB in %.1fs, %.1f MiB/s)",
            name,
            actual / (1024**3),
            dt,
            (actual / (1024**2)) / dt,
        )
        local_paths[name] = dst
    return local_paths, stage_dir


def _ember_member_specs(local_paths):
    members = {}
    for name in ARCHIVES:
        zip_path = str(local_paths[name])
        with ZipFile(zip_path) as archive:
            for path in archive.namelist():
                if path.endswith(".jsonl") and not PurePosixPath(path).name.startswith(
                    "."
                ):
                    key = f"{name}::{path}"
                    if key in members:
                        raise ValueError(f"Duplicate EMBER2024 archive member {key}")
                    members[key] = (zip_path, path)
    manifest = sorted(members)
    return [
        (idx, key, members[key][0], members[key][1]) for idx, key in enumerate(manifest)
    ]


def _scan_member_worker(task):
    idx, zip_path, member = task
    out = []
    with ZipFile(zip_path) as archive, archive.open(member) as fd:
        for i, line in enumerate(fd):
            raw = _json_loads(line)
            out.append(
                (raw["first_submission_date"], raw["sha256"], raw.get("tlsh"), i)
            )
    return idx, out


def _init_extract_worker():
    global _WORKER_EXTRACTOR
    _WORKER_EXTRACTOR = _pinned_extractor()


def _extract_member_worker(task):
    idx, zip_path, member, row_to_rank, groups, matrix_path, n_retained = task
    extractor = (
        _WORKER_EXTRACTOR if _WORKER_EXTRACTOR is not None else _pinned_extractor()
    )
    meta = []
    mm = np.memmap(matrix_path, mode="r+", dtype=np.float32, shape=(n_retained, 2568))
    try:
        with ZipFile(zip_path) as archive, archive.open(member) as fd:
            for i, line in enumerate(fd):
                rank = row_to_rank.get(i)
                if rank is None:
                    continue
                raw = _json_loads(line)
                vector = np.asarray(
                    extractor.process_raw_features({k: raw[k] for k in groups}),
                    dtype=np.float32,
                )
                if vector.shape != (2568,):
                    raise ValueError(
                        f"Unexpected EMBER2024 feature shape {vector.shape}"
                    )
                mm[rank] = vector
                meta.append(
                    (rank, raw["label"], raw.get("family"), is_packed_benign(raw))
                )
        mm.flush()
    finally:
        if getattr(mm, "_mmap", None) is not None:
            mm._mmap.close()
    return idx, meta


def _write_ember_manifest(manifest_path, payload):
    with tempfile.NamedTemporaryFile(
        "wb", dir=manifest_path.parent, delete=False
    ) as fd:
        if _orjson is not None:
            fd.write(_orjson.dumps(payload))
            fd.write(b"\n")
        else:
            fd.write(
                (
                    json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n"
                ).encode("utf-8")
            )
        staging = Path(fd.name)
    staging.replace(manifest_path)


def load_ember(root, spec, cache):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    manifest_path = cache / "ember_manifest.json"
    matrix_path = cache / "ember.f32"
    if manifest_path.is_file() and matrix_path.is_file():
        try:
            cached = _json_loads(manifest_path.read_bytes())
            cached_rows = cached.get("retained", [])
            expected_bytes = len(cached_rows) * 2568 * np.dtype(np.float32).itemsize
            if (
                cached.get("schema_version") == CACHE_SCHEMA_VERSION
                and cached.get("root") == str(root)
                and cached.get("hf_commit_sha") == HF_SHA
                and cached.get("thrember_commit_sha") == THREMBER_SHA
                and expected_bytes > 0
                and matrix_path.stat().st_size == expected_bytes
            ):
                retained = [
                    {**row, "timestamp": utc_timestamp(row["timestamp"])}
                    for row in cached_rows
                ]
                first = date.fromisoformat(cached["first_date"])
                matrix = np.memmap(
                    matrix_path,
                    mode="r",
                    dtype=np.float32,
                    shape=(len(retained), 2568),
                )
                report = dict(cached["report"])
                report["cache_hit"] = True
                LOGGER.info(
                    "Loaded EMBER2024 from persistent cache %s (%d rows)",
                    cache,
                    len(retained),
                )
                return split_stream(
                    retained, "EMBER2024", ember_start=first, dedup=False, matrix=matrix
                ), report
        except (OSError, ValueError, KeyError, TypeError) as exc:
            LOGGER.warning("Ignoring stale EMBER2024 cache in %s: %s", cache, exc)

    groups = tuple(
        spec.split_lock["datasets"]["primary"]["causal_isolation"][
            "allowed_arrival_feature_groups"
        ]
    )
    local_paths, staged_dir = _stage_ember_archives(root, cache)
    member_specs = _ember_member_specs(local_paths)
    manifest = [key for _, key, _, _ in member_specs]
    n_members = len(member_specs)

    t_pass1 = time.perf_counter()
    pass1_workers = _ingest_workers(n_members)
    LOGGER.info(
        "EMBER2024 Pass 1/2: scanning %d members with workers=%d",
        n_members,
        pass1_workers,
    )
    scan_tasks = [(idx, zip_path, member) for idx, _, zip_path, member in member_specs]
    rows = []
    if pass1_workers > 1:
        mp_ctx = multiprocessing.get_context("spawn")
        per_member = {}
        with ProcessPoolExecutor(max_workers=pass1_workers, mp_context=mp_ctx) as pool:
            futures = [pool.submit(_scan_member_worker, task) for task in scan_tasks]
            for done, fut in enumerate(as_completed(futures), start=1):
                idx, member_rows = fut.result()
                per_member[idx] = member_rows
                if done == n_members or done % 8 == 0:
                    LOGGER.info(
                        "EMBER2024 Pass 1/2: %d/%d members scanned (%.1fs)",
                        done,
                        n_members,
                        time.perf_counter() - t_pass1,
                    )
        for idx in range(n_members):
            for stamp, sha256, tlsh_val, i in per_member.pop(idx):
                rows.append(
                    {
                        "timestamp": utc_timestamp(stamp),
                        "sha256": sha256,
                        "tlsh": tlsh_val,
                        "source_member_index": idx,
                        "source_row_index": i,
                    }
                )
    else:
        for task in scan_tasks:
            idx, member_rows = _scan_member_worker(task)
            for stamp, sha256, tlsh_val, i in member_rows:
                rows.append(
                    {
                        "timestamp": utc_timestamp(stamp),
                        "sha256": sha256,
                        "tlsh": tlsh_val,
                        "source_member_index": idx,
                        "source_row_index": i,
                    }
                )
            if (idx + 1) == n_members or (idx + 1) % 8 == 0:
                LOGGER.info(
                    "EMBER2024 Pass 1/2: %d/%d members scanned (%d rows, %.1fs)",
                    idx + 1,
                    n_members,
                    len(rows),
                    time.perf_counter() - t_pass1,
                )

    retained, report = deduplicate(rows, "EMBER2024")
    if not retained:
        raise ValueError("ineligible_empty_phase")
    first = min(row["timestamp"] for row in rows).date()
    del rows

    member_selected = defaultdict(dict)
    for rank, r in enumerate(retained):
        member_selected[r["source_member_index"]][r["source_row_index"]] = rank

    n_retained = len(retained)
    matrix = np.memmap(
        matrix_path,
        mode="w+",
        dtype=np.float32,
        shape=(n_retained, 2568),
    )
    matrix.flush()

    t_pass2 = time.perf_counter()
    pass2_workers = _ingest_workers(n_members, require_default_extractor=True)
    LOGGER.info(
        "EMBER2024 Pass 2/2: extracting %d retained rows across %d members with workers=%d",
        n_retained,
        n_members,
        pass2_workers,
    )
    if pass2_workers > 1:
        _pinned_extractor()
        extract_tasks = [
            (
                idx,
                zip_path,
                member,
                member_selected[idx],
                groups,
                str(matrix_path),
                n_retained,
            )
            for idx, _, zip_path, member in member_specs
            if member_selected.get(idx)
        ]
        mp_ctx = multiprocessing.get_context("spawn")
        extracted_rows = 0
        with ProcessPoolExecutor(
            max_workers=pass2_workers,
            mp_context=mp_ctx,
            initializer=_init_extract_worker,
        ) as pool:
            futures = [
                pool.submit(_extract_member_worker, task) for task in extract_tasks
            ]
            total_tasks = len(extract_tasks)
            for done, fut in enumerate(as_completed(futures), start=1):
                _, meta = fut.result()
                for rank, label, family, packed_benign in meta:
                    retained[rank].update(
                        label=label,
                        family=family,
                        packed_benign=packed_benign,
                    )
                extracted_rows += len(meta)
                if done == total_tasks or done % 8 == 0:
                    LOGGER.info(
                        "EMBER2024 Pass 2/2: %d/%d members extracted (%d/%d rows, %.1fs)",
                        done,
                        total_tasks,
                        extracted_rows,
                        n_retained,
                        time.perf_counter() - t_pass2,
                    )
    else:
        extractor = _pinned_extractor()
        extracted_rows = 0
        for idx, _, zip_path, member in member_specs:
            row_to_rank = member_selected.get(idx)
            if not row_to_rank:
                continue
            with ZipFile(zip_path) as archive, archive.open(member) as fd:
                for i, line in enumerate(fd):
                    rank = row_to_rank.get(i)
                    if rank is None:
                        continue
                    raw = _json_loads(line)
                    vector = np.asarray(
                        extractor.process_raw_features({k: raw[k] for k in groups}),
                        dtype=np.float32,
                    )
                    if vector.shape != (2568,):
                        raise ValueError(
                            f"Unexpected EMBER2024 feature shape {vector.shape}"
                        )
                    matrix[rank] = vector
                    retained[rank].update(
                        label=raw["label"],
                        family=raw.get("family"),
                        packed_benign=is_packed_benign(raw),
                    )
                    extracted_rows += 1
            if (idx + 1) == n_members or (idx + 1) % 8 == 0:
                LOGGER.info(
                    "EMBER2024 Pass 2/2: %d/%d members extracted (%d/%d rows, %.1fs)",
                    idx + 1,
                    n_members,
                    extracted_rows,
                    n_retained,
                    time.perf_counter() - t_pass2,
                )
    matrix.flush()
    if getattr(matrix, "_mmap", None) is not None:
        matrix._mmap.close()
    del matrix

    report.update(
        hf_commit_sha=HF_SHA,
        thrember_commit_sha=THREMBER_SHA,
        member_manifest=manifest,
        cache_hit=False,
    )
    serializable_retained = [
        {**row, "timestamp": row["timestamp"].isoformat()} for row in retained
    ]
    _write_ember_manifest(
        manifest_path,
        {
            "schema_version": CACHE_SCHEMA_VERSION,
            "root": str(root),
            "hf_commit_sha": HF_SHA,
            "thrember_commit_sha": THREMBER_SHA,
            "first_date": first.isoformat(),
            "report": json_value(report),
            "retained": serializable_retained,
        },
    )
    if staged_dir is not None:
        shutil.rmtree(staged_dir, ignore_errors=True)
        LOGGER.info("Cleaned staged EMBER2024 archives under %s", staged_dir)
    matrix = np.memmap(
        matrix_path,
        mode="r",
        dtype=np.float32,
        shape=(n_retained, 2568),
    )
    return split_stream(
        retained, "EMBER2024", ember_start=first, dedup=False, matrix=matrix
    ), report


def load_bodmas(root):
    with cloud_open(root, "bodmas_metadata.csv") as raw:
        reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig"))
        fields = set(reader.fieldnames or ())
        sha_col = (
            "sha" if "sha" in fields else ("sha256" if "sha256" in fields else None)
        )
        if sha_col is None or not {"timestamp", "family"} <= fields:
            raise ValueError(
                f"Unexpected BODMAS metadata header: {reader.fieldnames}; expected sha,timestamp,family"
            )
        md = list(reader)
    with (
        cloud_open(root, "bodmas.npz") as fd,
        np.load(fd, allow_pickle=False) as archive,
    ):
        x, y = archive["X"], archive["y"].reshape(-1)
    if x.ndim != 2 or x.shape[1] != 2381 or len(md) != len(x) or len(y) != len(x):
        raise ValueError("BODMAS metadata and native feature arrays do not align")
    rows = []
    non_64hex = 0
    for i, r in enumerate(md):
        sha_val = (r[sha_col] or "").strip().lower()
        if not sha_val:
            raise ValueError(f"Empty BODMAS SHA identifier at row {i}")
        is_hex64 = bool(SHA256_RE.match(sha_val))
        if not is_hex64:
            non_64hex += 1
        rows.append(
            {
                "timestamp": r["timestamp"],
                "sha256": sha_val,
                "source_row_index": i,
                "family": r["family"],
                "label": y[i],
                "_non_64hex": not is_hex64,
            }
        )
    retained, report = deduplicate(rows, "BODMAS")
    matrix = x[[r["source_row_index"] for r in retained]].astype(np.float32, copy=False)
    stream = split_stream(retained, "BODMAS", dedup=False, matrix=matrix)
    non_64hex_by_phase = {
        phase: sum(1 for r in stream.ranks(phase) if retained[r]["_non_64hex"])
        for phase in ("train", "val", "cal", "blind")
    }
    report["header_sha_column"] = sha_col
    report["non_64hex_sha_rows"] = non_64hex
    report["non_64hex_sha_policy"] = (
        "publisher identifier, SHA-256 unverified; frozen cohort boundaries preserved"
    )
    report["non_64hex_by_phase"] = non_64hex_by_phase
    return stream, report


def json_value(value):
    if isinstance(value, dict):
        if any(isinstance(k, tuple) for k in value):
            return [
                {"key": json_value(k), "value": json_value(v)} for k, v in value.items()
            ]
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(x) for x in value]
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _json(data):
    return json.dumps(json_value(data), allow_nan=False, separators=(",", ":"))


def _atomic_summary(out_path, data):
    with tempfile.NamedTemporaryFile("w", dir=out_path.parent, delete=False) as fd:
        fd.write(_json(data) + "\n")
        staging = Path(fd.name)
    staging.replace(out_path)


def _spec_digest(spec):
    payload = json.dumps(
        {"prereg": spec.prereg, "split_lock": spec.split_lock},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _encode_checkpoint(value):
    if isinstance(value, Fraction):
        return {
            "__ckpt_type__": "fraction",
            "n": value.numerator,
            "d": value.denominator,
        }
    if isinstance(value, datetime):
        return {"__ckpt_type__": "datetime", "v": value.isoformat()}
    if isinstance(value, date):
        return {"__ckpt_type__": "date", "v": value.isoformat()}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return {
            "__ckpt_type__": "tuple",
            "items": [_encode_checkpoint(x) for x in value],
        }
    if isinstance(value, list):
        return [_encode_checkpoint(x) for x in value]
    if isinstance(value, dict):
        if any(not isinstance(k, str) or k == "__ckpt_type__" for k in value):
            return {
                "__ckpt_type__": "dict",
                "items": [
                    [_encode_checkpoint(k), _encode_checkpoint(v)]
                    for k, v in value.items()
                ],
            }
        return {k: _encode_checkpoint(v) for k, v in value.items()}
    return value


def _decode_checkpoint(value):
    if isinstance(value, list):
        return [_decode_checkpoint(x) for x in value]
    if isinstance(value, dict):
        tag = value.get("__ckpt_type__")
        if tag == "fraction":
            return Fraction(value["n"], value["d"])
        if tag == "datetime":
            return datetime.fromisoformat(value["v"])
        if tag == "date":
            return date.fromisoformat(value["v"])
        if tag == "tuple":
            return tuple(_decode_checkpoint(x) for x in value["items"])
        if tag == "dict":
            return {
                _decode_checkpoint(k): _decode_checkpoint(v) for k, v in value["items"]
            }
        return {k: _decode_checkpoint(v) for k, v in value.items()}
    return value


def _checkpoint_name(exec_id, seed):
    return f"{'-'.join(map(str, exec_id))}/seed-{seed}.json"


def _checkpoint(root, exec_id, seed, result, spec_digest):
    encoded = _encode_checkpoint(
        {"checkpoint_format": 2, "spec_digest": spec_digest, **result}
    )
    with cloud_open(root, _checkpoint_name(exec_id, seed), "wb") as fd:
        fd.write(json.dumps(encoded, allow_nan=False, separators=(",", ":")).encode())


def _load_checkpoint(root, exec_id, seed, spec_digest):
    rel = _checkpoint_name(exec_id, seed)
    if not cloud_exists(root, rel):
        return None
    try:
        with cloud_open(root, rel, "rb") as fd:
            raw = json.loads(fd.read().decode("utf-8"))
        payload = _decode_checkpoint(raw)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        LOGGER.warning("Ignoring unreadable checkpoint %s: %s", rel, exc)
        return None
    if (
        not isinstance(payload, dict)
        or payload.get("checkpoint_format") != 2
        or payload.get("spec_digest") != spec_digest
        or not isinstance(payload.get("arms"), dict)
    ):
        LOGGER.warning("Ignoring stale/incompatible checkpoint %s", rel)
        return None
    return payload


_DEFAULT_SIMULATE_EXEC_RUN = simulate_exec_run
_DEFAULT_PREPARE_MODEL = prepare_model
_SIM_WORKER_CTX = None


def _total_ram_gib():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3)
    except (AttributeError, OSError, ValueError):
        return 16.0


def _sim_workers(dataset_name, n_tasks, *, smoke=False):
    if (
        smoke
        or n_tasks <= 1
        or simulate_exec_run is not _DEFAULT_SIMULATE_EXEC_RUN
        or prepare_model is not _DEFAULT_PREPARE_MODEL
    ):
        return 1
    env = os.environ.get("PAPER3_SIM_WORKERS", "").strip()
    if env:
        return max(1, min(int(env), n_tasks))
    cpus = os.cpu_count() or 1
    cpu_cap = max(1, min(16, cpus // 2 if cpus >= 8 else cpus))
    total_gib = _total_ram_gib()
    if dataset_name == "EMBER2024":
        ram_cap = max(1, int((total_gib - 24.0) // 13.0))
    else:
        ram_cap = max(1, int((total_gib - 8.0) // 2.0))
    return max(1, min(n_tasks, cpu_cap, ram_cap))


def _run_exec_key(stream, spec, key, seed, frozen, validation, smoke):
    t0 = time.perf_counter()
    key_arms = {}
    key_audit = None
    for arm in spec.arms(key):
        if arm == PACKER:
            row = key_arms[DECON]
            key_arms[arm] = {
                name: row[name]
                for name in (
                    "n_pb",
                    "n_npb",
                    "esc_pb",
                    "esc_npb",
                    "packed_benign_status",
                )
            }
            continue
        try:
            run = simulate_exec_run(
                stream,
                key,
                seed,
                arm,
                frozen=frozen,
                validation=validation,
                smoke=smoke,
            )
        except ValueError as exc:
            if str(exc) != "ineligible_low_volume":
                raise
            key_arms[DECON] = {"status": str(exc)}
            break
        key_arms[arm] = summarize_run(run)
        if arm == DECON:
            key_audit = audit_coverage(run)
        del run
    return key_arms, key_audit, time.perf_counter() - t0


def _init_sim_worker(ctx_path):
    global _SIM_WORKER_CTX
    with Path(ctx_path).open("rb") as fh:
        bundle = pickle.load(fh)
    mm = np.memmap(
        bundle["matrix_path"],
        mode="r",
        dtype=np.float32,
        shape=bundle["matrix_shape"],
    )
    meta = bundle["stream_meta"]
    stream = Stream(
        meta["dataset"],
        mm,
        meta["y"],
        meta["timestamps"],
        meta["families"],
        meta["packed"],
        meta["cuts"],
        meta["groups"],
        meta["ember_start"],
    )
    _SIM_WORKER_CTX = (
        stream,
        bundle["frozen"],
        bundle["val_by_beta"],
        bundle["spec"],
    )


def _sim_key_worker(task):
    key, seed, smoke = task
    stream, frozen, val_by_beta, spec = _SIM_WORKER_CTX
    key_arms, key_audit, wall = _run_exec_key(
        stream, spec, key, seed, frozen, val_by_beta[key.beta], smoke
    )
    return key, key_arms, key_audit, wall


def _simulate(args, spec, datasets, seeds, smoke, wandb_run=None):
    runs = defaultdict(lambda: defaultdict(dict))
    audit_reports = defaultdict(dict)
    units = {"fixed": [], "replay": []}
    omega = tuple(
        spec.split_lock["validation_and_controller_schedule"]["omega_drift_grid"]
    )
    keys = sorted(spec.exec_ids, key=lambda k: (k.dataset, k.arch, k.beta, k.block))
    spec_digest = _spec_digest(spec)
    allow_resume = bool(
        args.checkpoint_root and not smoke and not getattr(args, "no_resume", False)
    )
    resumed_count = 0
    completed_units = 0
    total_units = len(seeds) * len(keys)

    def _record_unit_result(key, seed, key_arms, key_audit):
        for arm, report in key_arms.items():
            runs[key][arm][seed] = report
        if key_audit is not None:
            audit_reports[key][seed] = key_audit
            for (_, a, branch), data in key_audit.items():
                for metric, group in units.items():
                    group.append((key, a, branch, data[metric]))

    for seed in seeds:
        pending_by_model = defaultdict(list)
        seed_results = {}
        for key in keys:
            if allow_resume:
                cached = _load_checkpoint(args.checkpoint_root, key, seed, spec_digest)
                if cached is not None:
                    seed_results[key] = (cached["arms"], cached.get("audit"))
                    resumed_count += 1
                    completed_units += 1
                    LOGGER.info(
                        "seed=%d exec_id=%s resumed (%d/%d)",
                        seed,
                        tuple(key),
                        completed_units,
                        total_units,
                    )
                    if wandb_run is not None:
                        wandb_run.log(
                            {
                                "progress/completed_units": completed_units,
                                "progress/resumed_units": resumed_count,
                                "progress/seed": seed,
                            }
                        )
                    continue
            pending_by_model[(key.dataset, key.arch)].append(key)

        for (dataset_name, arch), group_keys in pending_by_model.items():
            stream = datasets[dataset_name]
            frozen = prepare_model(
                stream,
                arch,
                seed,
                smoke=smoke,
                device="cpu" if smoke else "cuda",
            )
            val_by_beta = {
                beta: validation_handoff(stream, frozen, beta, omega)
                for beta in sorted({k.beta for k in group_keys})
            }
            workers = (
                1
                if arch != "lightgbm"
                else _sim_workers(dataset_name, len(group_keys), smoke=smoke)
            )
            if workers > 1:
                LOGGER.info(
                    "seed=%d group=(%s,%s): running %d exec_ids with workers=%d",
                    seed,
                    dataset_name,
                    arch,
                    len(group_keys),
                    workers,
                )
                with tempfile.TemporaryDirectory(
                    prefix="paper3-sim-", dir="/tmp"
                ) as sim_tmp:
                    sim_tmp_path = Path(sim_tmp)
                    if (
                        isinstance(stream.x, np.memmap)
                        and getattr(stream.x, "filename", None)
                        and Path(stream.x.filename).is_file()
                    ):
                        matrix_path = str(stream.x.filename)
                    else:
                        mm_file = sim_tmp_path / f"{dataset_name}.f32"
                        mm_out = np.memmap(
                            mm_file,
                            mode="w+",
                            dtype=np.float32,
                            shape=stream.x.shape,
                        )
                        mm_out[:] = np.asarray(stream.x, dtype=np.float32)
                        mm_out.flush()
                        if getattr(mm_out, "_mmap", None) is not None:
                            mm_out._mmap.close()
                        matrix_path = str(mm_file)
                    ctx_path = sim_tmp_path / "worker_ctx.pkl"
                    with ctx_path.open("wb") as fh:
                        pickle.dump(
                            {
                                "matrix_path": matrix_path,
                                "matrix_shape": tuple(stream.x.shape),
                                "stream_meta": {
                                    "dataset": stream.dataset,
                                    "y": stream.y,
                                    "timestamps": stream.timestamps,
                                    "families": stream.families,
                                    "packed": stream.packed,
                                    "cuts": stream.cuts,
                                    "groups": stream.groups,
                                    "ember_start": stream.ember_start,
                                },
                                "frozen": frozen,
                                "val_by_beta": val_by_beta,
                                "spec": spec,
                            },
                            fh,
                            protocol=pickle.HIGHEST_PROTOCOL,
                        )
                    mp_ctx = multiprocessing.get_context("spawn")
                    with ProcessPoolExecutor(
                        max_workers=workers,
                        mp_context=mp_ctx,
                        initializer=_init_sim_worker,
                        initargs=(str(ctx_path),),
                    ) as pool:
                        futures = [
                            pool.submit(_sim_key_worker, (key, seed, smoke))
                            for key in group_keys
                        ]
                        for fut in as_completed(futures):
                            key, key_arms, key_audit, wall = fut.result()
                            seed_results[key] = (key_arms, key_audit)
                            if args.checkpoint_root and not smoke:
                                _checkpoint(
                                    args.checkpoint_root,
                                    key,
                                    seed,
                                    {"arms": key_arms, "audit": key_audit},
                                    spec_digest,
                                )
                            completed_units += 1
                            LOGGER.info(
                                "seed=%d exec_id=%s done in %.1fs (%d/%d)",
                                seed,
                                tuple(key),
                                wall,
                                completed_units,
                                total_units,
                            )
                            if wandb_run is not None:
                                wandb_run.log(
                                    {
                                        "progress/completed_units": completed_units,
                                        "progress/resumed_units": resumed_count,
                                        "progress/unit_wall_sec": wall,
                                        "progress/seed": seed,
                                    }
                                )
            else:
                for key in group_keys:
                    LOGGER.info("seed=%d exec_id=%s", seed, tuple(key))
                    key_arms, key_audit, wall = _run_exec_key(
                        stream, spec, key, seed, frozen, val_by_beta[key.beta], smoke
                    )
                    seed_results[key] = (key_arms, key_audit)
                    if args.checkpoint_root and not smoke:
                        _checkpoint(
                            args.checkpoint_root,
                            key,
                            seed,
                            {"arms": key_arms, "audit": key_audit},
                            spec_digest,
                        )
                    completed_units += 1
                    LOGGER.info(
                        "seed=%d exec_id=%s done in %.1fs (%d/%d)",
                        seed,
                        tuple(key),
                        wall,
                        completed_units,
                        total_units,
                    )
                    if wandb_run is not None:
                        wandb_run.log(
                            {
                                "progress/completed_units": completed_units,
                                "progress/resumed_units": resumed_count,
                                "progress/unit_wall_sec": wall,
                                "progress/seed": seed,
                            }
                        )

        for key in keys:
            key_arms, key_audit = seed_results[key]
            _record_unit_result(key, seed, key_arms, key_audit)

    eligible = {
        key: row
        for key, row in runs.items()
        if not any("status" in report for report in row.get(DECON, {}).values())
    }
    return {
        "execution_rows": len(runs),
        "resumed_checkpoints": resumed_count,
        "cal_evaluated": True,
        "blind_evaluated": True,
        "runs": runs,
        "audits": audit_reports,
        "e3_matched_references": {
            key: key._replace(block="E1") for key in spec.exec_ids if key.block == "E3"
        },
        "coverage": {name: coverage_gate(group) for name, group in units.items()},
        "scoring": score_study(spec, eligible, primary_backend_verified=not smoke),
    }


def _pilot_train_val(args, spec, datasets, seeds, *, smoke=False, wandb_run=None):
    import torch

    device = "cuda" if (not smoke and torch.cuda.is_available()) else "cpu"
    omega = tuple(
        spec.split_lock["validation_and_controller_schedule"]["omega_drift_grid"]
    )
    model_pairs = sorted({(k.dataset, k.arch) for k in spec.exec_ids})
    val_triples = sorted({(k.dataset, k.arch, k.beta) for k in spec.exec_ids})
    spec_digest = _spec_digest(spec)
    pilot_entries = []
    checkpoint_verified = []

    for seed in seeds:
        fitted = {}
        for dataset_name, arch in model_pairs:
            t0 = time.perf_counter()
            frozen = prepare_model(
                datasets[dataset_name], arch, seed, smoke=smoke, device=device
            )
            wall = time.perf_counter() - t0
            fitted[(dataset_name, arch)] = (frozen, wall)
            if wandb_run is not None:
                wandb_run.log(
                    {
                        f"pilot/{dataset_name}_{arch}_fit_sec": wall,
                        "pilot/seed": seed,
                    }
                )
        for dataset_name, arch, beta in val_triples:
            frozen, fit_wall = fitted[(dataset_name, arch)]
            t1 = time.perf_counter()
            handoff = validation_handoff(datasets[dataset_name], frozen, beta, omega)
            val_wall = time.perf_counter() - t1
            entry = {
                "seed": seed,
                "dataset": dataset_name,
                "arch": arch,
                "beta": beta,
                "backend": frozen.predictor.backend,
                "fit_wall_sec": fit_wall,
                "val_wall_sec": val_wall,
                "omega_drift": float(handoff.omega_drift),
                "cal_budget": list(handoff.cal_budget),
                "thresholds": list(frozen.thresholds),
                "calibrator": frozen.calibrator.kind,
            }
            pilot_entries.append(entry)
            if args.checkpoint_root:
                pilot_key = ("PILOT_TRAIN_VAL", arch, dataset_name, beta)
                payload = {"arms": {"pilot": entry}, "audit": None}
                _checkpoint(args.checkpoint_root, pilot_key, seed, payload, spec_digest)
                restored = _load_checkpoint(
                    args.checkpoint_root, pilot_key, seed, spec_digest
                )
                if restored is None or restored["arms"]["pilot"]["thresholds"] != list(
                    frozen.thresholds
                ):
                    raise RuntimeError(
                        f"Pilot checkpoint resume verification failed for {pilot_key}"
                    )
                checkpoint_verified.append(_checkpoint_name(pilot_key, seed))

    return {
        "execution_rows": 0,
        "cal_evaluated": False,
        "blind_evaluated": False,
        "formal_seed_consumed": False,
        "pilot_units": pilot_entries,
        "pilot_checkpoints_verified": checkpoint_verified,
    }


def main(argv=None):
    started = time.perf_counter()
    args = parse_args(argv)
    spec = load_spec(ROOT)
    smoke = args.mode == "dry_run_synthetic"
    if args.mode in ("full", "pilot_train_val"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seeds = args.seeds or (
        spec.seeds[:1]
        if args.mode in ("dry_run_synthetic", "pilot_train_val")
        else spec.seeds
    )
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    gates = {"A": run_gate_a(), "B": run_gate_b()}
    if not all(gate["passed"] for gate in gates.values()):
        raise RuntimeError(f"Locked synthetic sampler gate failed: {gates}")
    LOGGER.info("Gate A/B PASS")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "mode": args.mode,
        "seeds": seeds,
        "gates": gates,
        "wandb_project": spec.wandb,
    }

    wandb_run = None
    wandb_mod = None
    if not args.no_wandb:
        import wandb as wandb_mod

        entity, project = spec.wandb
        os.environ["WANDB_DIR"] = str(args.out_dir)
        wandb_run = wandb_mod.init(
            entity=entity,
            project=project,
            job_type=args.mode,
            config={
                "seeds": seeds,
                "mode": args.mode,
                "split_version": spec.split_lock["split_version"],
                "spec_digest": _spec_digest(spec),
                "cache_dir": str(args.cache_dir) if args.cache_dir else None,
                "resume_enabled": not args.no_resume,
            },
        )
        wandb_run.log(
            {
                "gate_a_pass": gates["A"]["passed"],
                "gate_b_pass": gates["B"]["passed"],
            }
        )

    cache_ctx = (
        nullcontext(str(args.cache_dir))
        if args.cache_dir is not None
        else tempfile.TemporaryDirectory(prefix="paper3-", dir="/tmp")
    )
    try:
        with cache_ctx as cache:
            if smoke:
                datasets = {
                    "EMBER2024": generate_synthetic_stream(
                        "EMBER2024",
                        rows_per_week=(24,) * 40 + (524,) * 12 + (80,) * 12,
                    ),
                    "BODMAS": generate_synthetic_stream("BODMAS", rows_per_week=128),
                }
            else:
                bodmas, bodmas_report = load_bodmas(args.bodmas_root)
                ember, ember_report = load_ember(args.ember_root, spec, Path(cache))
                datasets = {"EMBER2024": ember, "BODMAS": bodmas}
                result["ingestion"] = {
                    "EMBER2024": ember_report,
                    "BODMAS": bodmas_report,
                }
            result["phase_counts"] = {
                name: {
                    phase: len(stream.ranks(phase))
                    for phase in ("train", "val", "cal", "blind")
                }
                for name, stream in datasets.items()
            }
            if wandb_run is not None:
                wandb_run.log(
                    {
                        f"ingestion/{name}/{phase}": count
                        for name, phases in result["phase_counts"].items()
                        for phase, count in phases.items()
                    }
                )
            if args.mode == "pilot_train_val":
                result.update(
                    _pilot_train_val(
                        args, spec, datasets, seeds, smoke=smoke, wandb_run=wandb_run
                    )
                )
            elif args.mode != "audit":
                result.update(
                    _simulate(args, spec, datasets, seeds, smoke, wandb_run=wandb_run)
                )
        result["wall_seconds"] = time.perf_counter() - started
        summary = args.out_dir / "summary.json"
        _atomic_summary(summary, result)
        if wandb_run is not None and wandb_mod is not None:
            wandb_run.log(
                {
                    "execution_rows": result.get("execution_rows", 0),
                    "resumed_checkpoints": result.get("resumed_checkpoints", 0),
                    "wall_seconds": result["wall_seconds"],
                }
            )
            artifact = wandb_mod.Artifact("decon-triage-summary", type="evaluation")
            artifact.add_file(str(summary))
            wandb_run.log_artifact(artifact)
        print(
            f"{args.mode}: Gate A/B PASS; execution_rows={result.get('execution_rows', 0)}; {summary}"
        )
        return 0
    finally:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    raise SystemExit(main())
