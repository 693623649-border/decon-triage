#!/usr/bin/env python3

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import http.server
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

OWNER_EMAIL = "dddkazusa@gmail.com"
QUOTA_PROJECT = "paper0528kazusa"
READER_SA_EMAIL = "paper-gcs-sync@paper0528kazusa.iam.gserviceaccount.com"
ROOT_FOLDER_NAME = "Paper-Research-Archive"

DRIVE_API = "https://www.googleapis.com/drive/v3"
DRIVE_UPLOAD_API = "https://www.googleapis.com/upload/drive/v3"
OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
IAMCRED_API = "https://iamcredentials.googleapis.com/v1"
DRIVE_FOLDER_MIME = "application/vnd.google-apps.folder"
DRIVE_FILE_SCOPE = "https://www.googleapis.com/auth/drive.file"
DRIVE_RO_SCOPE = "https://www.googleapis.com/auth/drive.readonly"

DEFAULT_CRED_PATH = Path.home() / ".config" / "paper-research-drive" / "authorized_user.json"
CHUNK_BYTES = 16 << 20
LOCAL_LARGE_DOWNLOAD_LIMIT_BYTES = 50 << 20
CST = timezone(timedelta(hours=8))

DEFAULT_SKIP_DIR_NAMES = frozenset(
    {
        ".git",
        ".venv",
        ".venv-neural",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".omc",
        "node_modules",
    }
)
DEFAULT_SKIP_FILE_NAMES = frozenset({".DS_Store"})

PAPER_LAYOUT_FOLDERS = (
    "datasets/bodmas",
    "datasets/ember2024",
    "papers/paper1-phish",
    "papers/paper2-doh",
    "papers/paper3-decon-triage/checkpoints",
    "papers/paper3-decon-triage/outputs",
    "papers/paper4-monotcp-ttp/checkpoints",
    "papers/paper4-monotcp-ttp/outputs",
    "manifests",
)


class _NoRedirect308Handler(urllib.request.HTTPRedirectHandler):
    def http_error_308(self, req, fp, code, msg, headers):
        return urllib.response.addinfourl(fp, headers, req.full_url, code)

    redirect_request = http_error_308


_NO_308_OPENER = urllib.request.build_opener(_NoRedirect308Handler)
_DEFAULT_OPENER = urllib.request.build_opener()


def _escape_q(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def normalize_rel_path(rel_or_uri: str) -> str:
    raw = rel_or_uri.strip()
    if raw.startswith("gdrive://"):
        raw = raw[len("gdrive://") :]
    raw = raw.strip("/")
    parts = [p for p in raw.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Invalid gdrive relative path: {rel_or_uri!r}")
    return "/".join(parts)


def parse_gdrive_uri(uri: str) -> str:
    if not uri.startswith("gdrive://"):
        raise ValueError(f"Expected gdrive:// URI, got {uri!r}")
    return normalize_rel_path(uri)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


class DriveClient:

    def __init__(
        self,
        *,
        owner_token: str | None = None,
        ro_token: str | None = None,
        oauth_file: Path | None = None,
        upload_uris: dict[str, str] | None = None,
        drive_api: str = DRIVE_API,
        drive_upload_api: str = DRIVE_UPLOAD_API,
        quota_project: str = QUOTA_PROJECT,
        root_folder_name: str = ROOT_FOLDER_NAME,
    ):
        self.owner_token = owner_token
        self.ro_token = ro_token
        self.oauth_file = oauth_file
        self.upload_uris = dict(upload_uris or {})
        self.drive_api = drive_api.rstrip("/")
        self.drive_upload_api = drive_upload_api.rstrip("/")
        self.quota_project = quota_project
        self.root_folder_name = root_folder_name
        self._oauth_cache: tuple[str, float] | None = None
        self._folder_cache: dict[str, str] = {}
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls, *, readonly_ok: bool = True) -> "DriveClient":
        tok_file = os.environ.get("PAPER_DRIVE_TOKEN_FILE", "").strip()
        ro_file = os.environ.get("PAPER_DRIVE_RO_TOKEN_FILE", "").strip()
        oauth_env = os.environ.get("PAPER_DRIVE_OAUTH_FILE", "").strip()
        uris_file = os.environ.get("PAPER_DRIVE_UPLOAD_URIS_FILE", "").strip()

        owner_tok = (
            Path(tok_file).read_text(encoding="utf-8").strip() if tok_file else None
        )
        ro_tok = (
            Path(ro_file).read_text(encoding="utf-8").strip()
            if (readonly_ok and ro_file)
            else None
        )
        oauth_path = Path(oauth_env) if oauth_env else DEFAULT_CRED_PATH
        upload_uris = (
            json.loads(Path(uris_file).read_text(encoding="utf-8"))
            if uris_file and Path(uris_file).is_file()
            else {}
        )
        return cls(
            owner_token=owner_tok or None,
            ro_token=ro_tok or None,
            oauth_file=oauth_path if oauth_path.is_file() else None,
            upload_uris=upload_uris,
        )

    def _refresh_oauth_token(self) -> str:
        with self._lock:
            now = time.monotonic()
            if self._oauth_cache and self._oauth_cache[1] - now > 120:
                return self._oauth_cache[0]
            if not self.oauth_file or not self.oauth_file.is_file():
                raise PermissionError(
                    "Paper Google Drive OAuth credential missing. Run: "
                    "python3 scripts/paper_drive.py auth --client-id-file <client_secret.json>"
                )
            info = json.loads(self.oauth_file.read_text(encoding="utf-8"))
            for k in ("client_id", "client_secret", "refresh_token"):
                if not info.get(k):
                    raise ValueError(f"OAuth credential missing field {k}")
            form = urllib.parse.urlencode(
                {
                    "client_id": info["client_id"],
                    "client_secret": info["client_secret"],
                    "refresh_token": info["refresh_token"],
                    "grant_type": "refresh_token",
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                info.get("token_uri", OAUTH_TOKEN_URL),
                data=form,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                method="POST",
            )
            with _DEFAULT_OPENER.open(req, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            token = payload["access_token"]
            ttl = float(payload.get("expires_in", 3600))
            self._oauth_cache = (token, now + ttl)
            return token

    def get_write_token(self) -> str:
        if self.owner_token:
            return self.owner_token
        return self._refresh_oauth_token()

    def get_read_token(self) -> str:
        if self.ro_token:
            return self.ro_token
        return self.get_write_token()

    def _api_json(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
        write: bool = False,
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        if params:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}{urllib.parse.urlencode(params)}"
        token = self.get_write_token() if write else self.get_read_token()
        headers = {
            "Authorization": f"Bearer {token}",
            "X-Goog-User-Project": self.quota_project,
        }
        if extra_headers:
            headers.update(extra_headers)
        data = None
        if body is not None:
            data = json.dumps(body, separators=(",", ":")).encode("utf-8")
            headers.setdefault("Content-Type", "application/json; charset=utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with _DEFAULT_OPENER.open(req, timeout=60) as resp:
                raw = resp.read().decode("utf-8")
                parsed = json.loads(raw) if raw.strip() else {}
                return resp.status, {k.lower(): v for k, v in resp.headers.items()}, parsed
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Drive API {method} {url} failed HTTP {exc.code}: {err_body[:400]}"
            ) from exc

    def about(self) -> dict[str, Any]:
        _, _, data = self._api_json(
            "GET",
            f"{self.drive_api}/about",
            params={"fields": "user(emailAddress,displayName),storageQuota"},
            write=False,
        )
        email = (data.get("user") or {}).get("emailAddress")
        if email and email != OWNER_EMAIL and not self.ro_token:
            raise PermissionError(f"Drive owner {email!r} != {OWNER_EMAIL!r}")
        return data

    def find_root_folder(self, *, create: bool = False) -> str | None:
        if "" in self._folder_cache:
            return self._folder_cache[""]
        clauses = [
            f"name = '{_escape_q(self.root_folder_name)}'",
            f"mimeType = '{DRIVE_FOLDER_MIME}'",
            "trashed = false",
        ]
        if not self.ro_token:
            clauses.append("'root' in parents")
        _, _, data = self._api_json(
            "GET",
            f"{self.drive_api}/files",
            params={
                "q": " and ".join(clauses),
                "fields": "files(id,name)",
                "pageSize": 10,
            },
            write=False,
        )
        files = data.get("files", [])
        if files:
            root_id = files[0]["id"]
            self._folder_cache[""] = root_id
            return root_id
        if not create:
            return None
        _, _, created = self._api_json(
            "POST",
            f"{self.drive_api}/files",
            params={"fields": "id,name"},
            body={
                "name": self.root_folder_name,
                "mimeType": DRIVE_FOLDER_MIME,
                "description": "Dedicated 30 TB Google Drive archive for Paper Research workspace (isolated from Harbor).",
            },
            write=True,
        )
        root_id = created["id"]
        self._folder_cache[""] = root_id
        return root_id

    def ensure_reader_permission(self, root_id: str) -> dict[str, Any]:
        _, _, perms = self._api_json(
            "GET",
            f"{self.drive_api}/files/{root_id}/permissions",
            params={"fields": "permissions(id,emailAddress,role,type)"},
            write=True,
        )
        for p in perms.get("permissions", []):
            if (p.get("emailAddress") or "").lower() == READER_SA_EMAIL.lower() and p.get(
                "role"
            ) == "reader":
                return {"status": "already_shared", "permission": p}
        _, _, created = self._api_json(
            "POST",
            f"{self.drive_api}/files/{root_id}/permissions",
            params={"sendNotificationEmail": "false", "fields": "id,role,type"},
            body={
                "type": "user",
                "role": "reader",
                "emailAddress": READER_SA_EMAIL,
            },
            write=True,
        )
        return {"status": "shared", "permission": created}

    def _find_child(
        self,
        parent_id: str,
        name: str,
        *,
        mime_type: str | None = None,
        folder: bool | None = None,
    ) -> dict[str, Any] | None:
        clauses = [
            f"name = '{_escape_q(name)}'",
            f"'{parent_id}' in parents",
            "trashed = false",
        ]
        if mime_type is not None:
            clauses.append(f"mimeType = '{_escape_q(mime_type)}'")
        elif folder is False:
            clauses.append(f"mimeType != '{DRIVE_FOLDER_MIME}'")
        elif folder is True:
            clauses.append(f"mimeType = '{DRIVE_FOLDER_MIME}'")
        _, _, data = self._api_json(
            "GET",
            f"{self.drive_api}/files",
            params={
                "q": " and ".join(clauses),
                "fields": "files(id,name,mimeType,size,md5Checksum,sha256Checksum,modifiedTime,appProperties)",
                "pageSize": 10,
                "orderBy": "modifiedTime desc",
            },
            write=False,
        )
        files = data.get("files", [])
        return files[0] if files else None

    def resolve_folder_id(self, rel_folder: str, *, create: bool = False) -> str | None:
        clean = rel_folder.strip("/")
        if clean in self._folder_cache:
            return self._folder_cache[clean]
        parent_id = self.find_root_folder(create=create)
        if parent_id is None:
            return None
        if not clean:
            return parent_id
        acc: list[str] = []
        for part in clean.split("/"):
            if not part or part in (".", ".."):
                raise ValueError(f"Invalid folder component in {rel_folder!r}")
            acc.append(part)
            acc_key = "/".join(acc)
            if acc_key in self._folder_cache:
                parent_id = self._folder_cache[acc_key]
                continue
            existing = self._find_child(parent_id, part, folder=True)
            if existing is not None:
                parent_id = existing["id"]
            elif create:
                _, _, created = self._api_json(
                    "POST",
                    f"{self.drive_api}/files",
                    params={"fields": "id,name"},
                    body={
                        "name": part,
                        "mimeType": DRIVE_FOLDER_MIME,
                        "parents": [parent_id],
                    },
                    write=True,
                )
                parent_id = created["id"]
            else:
                return None
            self._folder_cache[acc_key] = parent_id
        return parent_id

    def get_file_metadata(self, rel_path: str) -> dict[str, Any] | None:
        clean = normalize_rel_path(rel_path)
        if "/" in clean:
            parent_rel, fname = clean.rsplit("/", 1)
            parent_id = self.resolve_folder_id(parent_rel, create=False)
        else:
            parent_id = self.find_root_folder(create=False)
            fname = clean
        if parent_id is None:
            return None
        item = self._find_child(parent_id, fname, folder=False)
        if item is None:
            return None
        return {
            "id": item["id"],
            "name": item["name"],
            "path": clean,
            "size": int(item.get("size", 0)),
            "md5Checksum": item.get("md5Checksum", ""),
            "sha256Checksum": item.get("sha256Checksum", ""),
            "modifiedTime": item.get("modifiedTime", ""),
            "appProperties": item.get("appProperties") or {},
        }

    def list_files(self, prefix: str = "", *, limit: int = 10000) -> list[dict[str, Any]]:
        clean = prefix.strip("/")
        start_id = (
            self.resolve_folder_id(clean, create=False)
            if clean
            else self.find_root_folder(create=False)
        )
        if start_id is None:
            return []
        results: list[dict[str, Any]] = []
        stack: list[tuple[str, str]] = [(start_id, clean)]
        while stack and len(results) < limit:
            folder_id, rel_base = stack.pop()
            page_token: str | None = None
            subfolders: list[tuple[str, str]] = []
            while len(results) < limit:
                params: dict[str, Any] = {
                    "q": f"'{folder_id}' in parents and trashed = false",
                    "fields": (
                        "nextPageToken,files(id,name,mimeType,size,md5Checksum,"
                        "sha256Checksum,modifiedTime,appProperties)"
                    ),
                    "pageSize": 200,
                    "orderBy": "name",
                }
                if page_token:
                    params["pageToken"] = page_token
                _, _, data = self._api_json(
                    "GET", f"{self.drive_api}/files", params=params, write=False
                )
                for item in data.get("files", []):
                    rel = f"{rel_base}/{item['name']}" if rel_base else item["name"]
                    if item.get("mimeType") == DRIVE_FOLDER_MIME:
                        subfolders.append((item["id"], rel))
                    else:
                        results.append(
                            {
                                "id": item["id"],
                                "path": rel,
                                "name": item["name"],
                                "size": int(item.get("size", 0)),
                                "md5Checksum": item.get("md5Checksum", ""),
                                "sha256Checksum": item.get("sha256Checksum", ""),
                                "modifiedTime": item.get("modifiedTime", ""),
                                "appProperties": item.get("appProperties") or {},
                            }
                        )
                        if len(results) >= limit:
                            break
                page_token = data.get("nextPageToken")
                if not page_token:
                    break
            for sf in reversed(subfolders):
                stack.append(sf)
        results.sort(key=lambda x: x["path"])
        return results

    def create_resumable_upload_session(
        self,
        rel_path: str,
        *,
        size_bytes: int,
        sha256_hex: str,
        overwrite: bool = False,
        content_type: str = "application/octet-stream",
    ) -> str:
        clean = normalize_rel_path(rel_path)
        if "/" in clean:
            parent_rel, fname = clean.rsplit("/", 1)
            parent_id = self.resolve_folder_id(parent_rel, create=True)
        else:
            parent_id = self.find_root_folder(create=True)
            fname = clean
        assert parent_id is not None

        existing = self._find_child(parent_id, fname, folder=False)
        headers = {
            "X-Upload-Content-Type": content_type,
            "X-Upload-Content-Length": str(size_bytes),
        }
        params = {
            "uploadType": "resumable",
            "fields": "id,name,size,md5Checksum,sha256Checksum,modifiedTime",
        }
        if existing is not None and not overwrite:
            raise FileExistsError(f"Drive file already exists: {self.root_folder_name}/{clean}")
        if existing is not None:
            status, resp_headers, _ = self._api_json(
                "PATCH",
                f"{self.drive_upload_api}/files/{existing['id']}",
                params=params,
                body={"appProperties": {"expected_sha256": sha256_hex}},
                write=True,
                extra_headers=headers,
            )
        else:
            status, resp_headers, _ = self._api_json(
                "POST",
                f"{self.drive_upload_api}/files",
                params=params,
                body={
                    "name": fname,
                    "parents": [parent_id],
                    "appProperties": {"expected_sha256": sha256_hex},
                },
                write=True,
                extra_headers=headers,
            )
        if status not in (200, 201):
            raise RuntimeError(f"Drive resumable init unexpected HTTP {status} for {clean}")
        location = resp_headers.get("location")
        if not location:
            raise RuntimeError(f"Drive resumable init missing Location header for {clean}")
        return location

    def _put_stream_resumable(
        self,
        upload_uri: str,
        stream: Any,
        size_bytes: int,
        *,
        expected_sha256: str,
        rel_path: str,
    ) -> dict[str, Any]:
        if size_bytes == 0:
            req = urllib.request.Request(
                upload_uri,
                data=b"",
                headers={"Content-Range": "bytes */0", "Content-Length": "0"},
                method="PUT",
            )
            with _NO_308_OPENER.open(req, timeout=60) as resp:
                result = json.loads(resp.read().decode("utf-8"))
        else:
            offset = 0
            result = {}
            retries = 0
            max_retries = 8
            while offset < size_bytes:
                stream.seek(offset)
                chunk = stream.read(CHUNK_BYTES)
                if not chunk:
                    raise RuntimeError(f"Unexpected EOF at {offset}/{size_bytes} for {rel_path}")
                end = offset + len(chunk) - 1
                req = urllib.request.Request(
                    upload_uri,
                    data=chunk,
                    headers={
                        "Content-Range": f"bytes {offset}-{end}/{size_bytes}",
                        "Content-Length": str(len(chunk)),
                    },
                    method="PUT",
                )
                try:
                    with _NO_308_OPENER.open(req, timeout=300) as resp:
                        code = resp.status
                        body = resp.read().decode("utf-8", errors="replace")
                except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
                    http_code = exc.code if isinstance(exc, urllib.error.HTTPError) else None
                    if http_code is not None and http_code < 500 and http_code != 429:
                        err_body = exc.read().decode("utf-8", errors="replace")
                        raise RuntimeError(
                            f"Drive PUT failed HTTP {http_code} at {offset}-{end}/{size_bytes} ({rel_path}): {err_body[:300]}"
                        ) from exc
                    retries += 1
                    if retries > max_retries:
                        raise RuntimeError(
                            f"Drive PUT exhausted retries at {offset}-{end}/{size_bytes} ({rel_path}): {exc}"
                        ) from exc
                    time.sleep(min(30, 2**retries))
                    probe = urllib.request.Request(
                        upload_uri,
                        data=b"",
                        headers={"Content-Range": f"bytes */{size_bytes}", "Content-Length": "0"},
                        method="PUT",
                    )
                    try:
                        with _NO_308_OPENER.open(probe, timeout=60) as presp:
                            if presp.status in (200, 201):
                                pbody = presp.read().decode("utf-8", errors="replace")
                                result = json.loads(pbody) if pbody.strip() else {}
                                offset = size_bytes
                                break
                            rng = presp.headers.get("Range", "")
                            if "-" in rng:
                                offset = int(rng.rsplit("-", 1)[1]) + 1
                            else:
                                offset = 0
                    except Exception:
                        pass
                    continue
                if code == 308:
                    retries = 0
                    offset = end + 1
                    continue
                if code in (200, 201):
                    result = json.loads(body) if body.strip() else {}
                    offset = end + 1
                    break
                raise RuntimeError(f"Drive PUT unexpected HTTP {code} for {rel_path}: {body[:300]}")
            if offset != size_bytes or not result:
                raise RuntimeError(f"Drive upload incomplete ({offset}/{size_bytes}) for {rel_path}")

        remote_sha = result.get("sha256Checksum", "")
        if remote_sha and remote_sha != expected_sha256:
            raise RuntimeError(
                f"Drive server SHA-256 mismatch for {rel_path}: {remote_sha} != {expected_sha256}"
            )
        return {
            "id": result.get("id", ""),
            "name": result.get("name", ""),
            "path": rel_path,
            "size": int(result.get("size", size_bytes)),
            "sha256Checksum": remote_sha or expected_sha256,
            "md5Checksum": result.get("md5Checksum", ""),
            "modifiedTime": result.get("modifiedTime", ""),
        }

    def upload_file(
        self,
        source: Path,
        rel_path: str,
        *,
        expected_sha256: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        clean = normalize_rel_path(rel_path)
        if not source.is_file():
            raise FileNotFoundError(f"Missing local file: {source}")
        sig = sha256_file(source)
        if expected_sha256 and sig != expected_sha256:
            raise RuntimeError(f"Local SHA-256 mismatch for {source}: {sig} != {expected_sha256}")
        size = source.stat().st_size

        preset_uri = self.upload_uris.get(clean)
        if preset_uri:
            with source.open("rb") as fh:
                return self._put_stream_resumable(
                    preset_uri, fh, size, expected_sha256=sig, rel_path=clean
                )

        existing = self.get_file_metadata(clean)
        if (
            existing is not None
            and not overwrite
            and existing["size"] == size
            and existing["sha256Checksum"] == sig
        ):
            return {**existing, "skipped_identical": True}

        upload_uri = self.create_resumable_upload_session(
            clean, size_bytes=size, sha256_hex=sig, overwrite=overwrite or (existing is not None)
        )
        with source.open("rb") as fh:
            return self._put_stream_resumable(
                upload_uri, fh, size, expected_sha256=sig, rel_path=clean
            )

    def upload_bytes(
        self,
        payload: bytes,
        rel_path: str,
        *,
        overwrite: bool = True,
        content_type: str = "application/octet-stream",
    ) -> dict[str, Any]:
        clean = normalize_rel_path(rel_path)
        sig = hashlib.sha256(payload).hexdigest()
        size = len(payload)
        preset_uri = self.upload_uris.get(clean)
        if not preset_uri:
            existing = self.get_file_metadata(clean)
            preset_uri = self.create_resumable_upload_session(
                clean,
                size_bytes=size,
                sha256_hex=sig,
                overwrite=overwrite or (existing is not None),
                content_type=content_type,
            )
        import io

        return self._put_stream_resumable(
            preset_uri, io.BytesIO(payload), size, expected_sha256=sig, rel_path=clean
        )

    def download_to_path(
        self,
        rel_path: str,
        destination: Path,
        *,
        expected_sha256: str | None = None,
        authorized_local_large_download: bool = False,
    ) -> dict[str, Any]:
        clean = normalize_rel_path(rel_path)
        meta = self.get_file_metadata(clean)
        if meta is None:
            raise FileNotFoundError(f"Drive file not found: {self.root_folder_name}/{clean}")
        size = meta["size"]
        if size > LOCAL_LARGE_DOWNLOAD_LIMIT_BYTES and not authorized_local_large_download:
            raise PermissionError(
                f"Refusing large local download ({size / (1 << 20):.1f} MiB) without "
                f"explicit authorization: {clean}"
            )
        want_sha = expected_sha256 or meta["sha256Checksum"]
        if destination.is_file() and destination.stat().st_size == size and want_sha:
            if sha256_file(destination) == want_sha:
                return {**meta, "destination": str(destination), "cache_hit": True}

        destination.parent.mkdir(parents=True, exist_ok=True)
        pending = destination.with_name(destination.name + f".pending.{os.getpid()}")
        token = self.get_read_token()
        req = urllib.request.Request(
            f"{self.drive_api}/files/{meta['id']}?alt=media",
            headers={
                "Authorization": f"Bearer {token}",
                "X-Goog-User-Project": self.quota_project,
            },
            method="GET",
        )
        sha = hashlib.sha256()
        try:
            with _DEFAULT_OPENER.open(req, timeout=300) as resp, pending.open("wb") as out:
                while True:
                    block = resp.read(8 << 20)
                    if not block:
                        break
                    out.write(block)
                    sha.update(block)
            got_sha = sha.hexdigest()
            if want_sha and got_sha != want_sha:
                raise RuntimeError(
                    f"SHA-256 mismatch after Drive download for {clean}: {got_sha} != {want_sha}"
                )
            pending.replace(destination)
        except Exception:
            pending.unlink(missing_ok=True)
            raise
        return {**meta, "destination": str(destination), "cache_hit": False}

    def read_bytes(self, rel_path: str, *, max_bytes: int | None = None) -> bytes:
        clean = normalize_rel_path(rel_path)
        meta = self.get_file_metadata(clean)
        if meta is None:
            raise FileNotFoundError(f"Drive file not found: {self.root_folder_name}/{clean}")
        if max_bytes is not None and meta["size"] > max_bytes:
            raise ValueError(f"Refusing in-memory read of {meta['size']} B (> {max_bytes} B) for {clean}")
        token = self.get_read_token()
        req = urllib.request.Request(
            f"{self.drive_api}/files/{meta['id']}?alt=media",
            headers={
                "Authorization": f"Bearer {token}",
                "X-Goog-User-Project": self.quota_project,
            },
            method="GET",
        )
        with _DEFAULT_OPENER.open(req, timeout=300) as resp:
            raw = resp.read()
        want_sha = meta["sha256Checksum"]
        if want_sha and hashlib.sha256(raw).hexdigest() != want_sha:
            raise RuntimeError(f"SHA-256 mismatch reading {clean} from Drive")
        return raw


def init_paper_drive(client: DriveClient) -> dict[str, Any]:
    about = client.about()
    root_id = client.find_root_folder(create=True)
    assert root_id is not None
    share_info = client.ensure_reader_permission(root_id)
    folders = {rel: client.resolve_folder_id(rel, create=True) for rel in PAPER_LAYOUT_FOLDERS}
    quota = about.get("storageQuota") or {}
    limit_b = int(quota.get("limit", 0))
    usage_b = int(quota.get("usage", 0))
    layout = {
        "initialized_at": datetime.now(CST).isoformat(timespec="seconds"),
        "owner_email": OWNER_EMAIL,
        "quota_project": QUOTA_PROJECT,
        "root_folder": client.root_folder_name,
        "root_folder_id": root_id,
        "readonly_service_account": READER_SA_EMAIL,
        "share_status": share_info["status"],
        "drive_quota_tib": round(limit_b / (1024**4), 2) if limit_b else None,
        "drive_used_gib": round(usage_b / (1 << 30), 3),
        "folders": folders,
    }
    client.upload_bytes(
        (json.dumps(layout, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
        "manifests/DRIVE_LAYOUT.json",
        overwrite=True,
        content_type="application/json",
    )
    return layout


def sync_directory(
    client: DriveClient,
    local_dir: Path,
    drive_prefix: str,
    *,
    skip_dirs: frozenset[str] = DEFAULT_SKIP_DIR_NAMES,
    dry_run: bool = False,
    workers: int = 8,
) -> dict[str, Any]:
    root = local_dir.resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {root}")
    prefix = normalize_rel_path(drive_prefix)
    files: list[tuple[Path, str]] = []
    for cur_root, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
        for fname in sorted(filenames):
            if fname in DEFAULT_SKIP_FILE_NAMES or fname.startswith("._"):
                continue
            full = Path(cur_root) / fname
            if full.is_symlink() or not full.is_file():
                continue
            rel = full.relative_to(root).as_posix()
            files.append((full, f"{prefix}/{rel}"))

    total_bytes = sum(full.stat().st_size for full, _ in files)
    if dry_run:
        entries = [
            {"local": str(full), "drive": rel_target, "size": full.stat().st_size}
            for full, rel_target in files
        ]
        return {
            "source_dir": str(root),
            "drive_prefix": prefix,
            "dry_run": True,
            "total_files": len(files),
            "total_bytes": total_bytes,
            "uploaded": 0,
            "skipped_identical": 0,
            "entries": entries,
        }

    parent_folders = sorted(
        {
            rel_target.rsplit("/", 1)[0]
            for _, rel_target in files
            if "/" in rel_target
        }
    )
    for folder_rel in parent_folders:
        client.resolve_folder_id(folder_rel, create=True)

    def _upload_one(item: tuple[Path, str]) -> dict[str, Any]:
        full, rel_target = item
        res = client.upload_file(full, rel_target, overwrite=False)
        return {
            "drive": rel_target,
            "size": res["size"],
            "sha256": res["sha256Checksum"],
            "skipped": bool(res.get("skipped_identical")),
        }

    max_workers = max(1, int(workers))
    if max_workers == 1 or len(files) <= 1:
        entries = [_upload_one(item) for item in files]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            entries = list(pool.map(_upload_one, files))

    skipped = sum(1 for e in entries if e["skipped"])
    uploaded = len(entries) - skipped
    return {
        "source_dir": str(root),
        "drive_prefix": prefix,
        "dry_run": False,
        "workers": max_workers,
        "total_files": len(files),
        "total_bytes": total_bytes,
        "uploaded": uploaded,
        "skipped_identical": skipped,
        "entries": entries,
    }


def mint_sa_readonly_token(lifetime_seconds: int = 1800) -> dict[str, str]:
    broker = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
    url = f"{IAMCRED_API}/projects/-/serviceAccounts/{READER_SA_EMAIL}:generateAccessToken"
    req = urllib.request.Request(
        url,
        data=json.dumps({"scope": [DRIVE_RO_SCOPE], "lifetime": f"{lifetime_seconds}s"}).encode(),
        headers={"Authorization": f"Bearer {broker}", "Content-Type": "application/json"},
        method="POST",
    )
    with _DEFAULT_OPENER.open(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return {"accessToken": payload["accessToken"], "expireTime": payload.get("expireTime", "")}


def run_pkce_oauth(client_id_file: Path, out_path: Path, *, launch_browser: bool = True) -> Path:
    raw = json.loads(client_id_file.read_text(encoding="utf-8"))
    cfg = raw.get("installed") or raw.get("web") or raw
    client_id = cfg["client_id"]
    client_secret = cfg["client_secret"]
    auth_uri = cfg.get("auth_uri", "https://accounts.google.com/o/oauth2/auth")
    token_uri = cfg.get("token_uri", OAUTH_TOKEN_URL)

    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    state = secrets.token_urlsafe(24)

    captured: dict[str, str] = {}
    done = threading.Event()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if qs.get("state", [""])[0] == state and "code" in qs:
                captured["code"] = qs["code"][0]
                body = b"Paper Drive authorization completed. You may close this tab."
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                done.set()
            else:
                self.send_response(400)
                self.end_headers()

        def log_message(self, *_args):
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler) if launch_browser else None
    port = server.server_address[1] if server else 18765
    redirect_uri = f"http://127.0.0.1:{port}"
    params = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": DRIVE_FILE_SCOPE,
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
    )
    full_url = f"{auth_uri}?{params}"
    if server is not None:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        print(f"Open in browser to authorize ({DRIVE_FILE_SCOPE}):\n{full_url}", flush=True)
        webbrowser.open(full_url)
        try:
            if not done.wait(300):
                raise TimeoutError("Timed out waiting for OAuth callback")
            code = captured["code"]
        finally:
            server.shutdown()
            server.server_close()
    else:
        print(f"Open this URL in browser and sign in as {OWNER_EMAIL}:\n{full_url}", flush=True)
        pasted = input("Paste the redirected http://127.0.0.1:... URL (or raw code): ").strip()
        if pasted.startswith("http"):
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(pasted).query)
            code = qs["code"][0]
        else:
            code = pasted

    form = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "client_secret": client_secret,
            "code": code,
            "code_verifier": verifier,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        }
    ).encode()
    req = urllib.request.Request(
        token_uri,
        data=form,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with _DEFAULT_OPENER.open(req, timeout=30) as resp:
        tokens = json.loads(resp.read().decode("utf-8"))
    if not tokens.get("refresh_token"):
        raise RuntimeError("OAuth response did not include refresh_token (ensure prompt=consent)")
    stored = {
        "type": "authorized_user",
        "client_id": client_id,
        "client_secret": client_secret,
        "refresh_token": tokens["refresh_token"],
        "token_uri": token_uri,
        "scopes": [DRIVE_FILE_SCOPE],
        "quota_project_id": QUOTA_PROJECT,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(stored, indent=2) + "\n")
    os.chmod(out_path, 0o600)
    return out_path


class GDriveBinaryWriter:

    def __init__(self, client: DriveClient, rel_path: str):
        self._client = client
        self._rel_path = normalize_rel_path(rel_path)
        self._spool = tempfile.SpooledTemporaryFile(max_size=16 << 20, mode="w+b")
        self._closed = False

    def write(self, data: bytes | bytearray | memoryview) -> int:
        return self._spool.write(data)

    def flush(self) -> None:
        self._spool.flush()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._spool.seek(0)
            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                shutil.copyfileobj(self._spool, tmp)
                tmp_path = Path(tmp.name)
            try:
                self._client.upload_file(tmp_path, self._rel_path, overwrite=True)
            finally:
                tmp_path.unlink(missing_ok=True)
        finally:
            self._spool.close()

    def __enter__(self) -> "GDriveBinaryWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            self._closed = True
            self._spool.close()


def gdrive_exists(uri: str) -> bool:
    rel = parse_gdrive_uri(uri)
    return DriveClient.from_env(readonly_ok=True).get_file_metadata(rel) is not None


def gdrive_open(uri: str, mode: str = "rb", *, cache_dir: Path | None = None):
    rel = parse_gdrive_uri(uri)
    if "w" in mode:
        return GDriveBinaryWriter(DriveClient.from_env(readonly_ok=False), rel)
    client = DriveClient.from_env(readonly_ok=True)
    cache_root = cache_dir or Path("/tmp/paper_drive_cache")
    dst = cache_root / rel
    client.download_to_path(rel, dst, authorized_local_large_download=True)
    return dst.open(mode)


def _main():
    parser = argparse.ArgumentParser(description="Paper Research 30 TB Google Drive CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_auth = sub.add_parser("auth")
    p_auth.add_argument("--client-id-file", type=Path, required=True)
    p_auth.add_argument("--out", type=Path, default=DEFAULT_CRED_PATH)
    p_auth.add_argument("--no-launch-browser", action="store_true")

    sub.add_parser("init")

    p_ls = sub.add_parser("list")
    p_ls.add_argument("--prefix", default="")
    p_ls.add_argument("--limit", type=int, default=500)

    p_up = sub.add_parser("upload-file")
    p_up.add_argument("source", type=Path)
    p_up.add_argument("drive_rel")
    p_up.add_argument("--overwrite", action="store_true")

    p_sync = sub.add_parser("sync-dir")
    p_sync.add_argument("local_dir", type=Path)
    p_sync.add_argument("drive_prefix")
    p_sync.add_argument("--dry-run", action="store_true")
    p_sync.add_argument("--workers", type=int, default=8)

    p_dl = sub.add_parser("download")
    p_dl.add_argument("drive_rel")
    p_dl.add_argument("destination", type=Path)
    p_dl.add_argument("--authorize-large", action="store_true")

    p_ro = sub.add_parser("mint-ro-token")
    p_ro.add_argument("--lifetime", type=int, default=1800)

    args = parser.parse_args()
    if args.cmd == "auth":
        out = run_pkce_oauth(
            args.client_id_file, args.out, launch_browser=not args.no_launch_browser
        )
        print(json.dumps({"saved": str(out), "scope": DRIVE_FILE_SCOPE}))
    elif args.cmd == "init":
        res = init_paper_drive(DriveClient.from_env(readonly_ok=False))
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "list":
        items = DriveClient.from_env(readonly_ok=True).list_files(args.prefix, limit=args.limit)
        print(json.dumps(items, indent=2, ensure_ascii=False))
    elif args.cmd == "upload-file":
        res = DriveClient.from_env(readonly_ok=False).upload_file(
            args.source, args.drive_rel, overwrite=args.overwrite
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "sync-dir":
        res = sync_directory(
            DriveClient.from_env(readonly_ok=False),
            args.local_dir,
            args.drive_prefix,
            dry_run=args.dry_run,
            workers=args.workers,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "download":
        res = DriveClient.from_env(readonly_ok=True).download_to_path(
            args.drive_rel,
            args.destination,
            authorized_local_large_download=args.authorize_large,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "mint-ro-token":
        tok = mint_sa_readonly_token(args.lifetime)
        print(json.dumps({"token_len": len(tok["accessToken"]), "expireTime": tok["expireTime"]}))


if __name__ == "__main__":
    _main()
