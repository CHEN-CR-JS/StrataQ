"""Google Drive dual-folder CLI synchronization & OAuth scope diagnostics via ``gdrive``.

Pure Python 3.11+ standard-library wrapper around the verified ``gdrive`` CLI namespaces
(``auth``, ``readonly``, ``mutate``) targeting the two configurable project Drive folders:
- ``StrataQ``: ``YOUR_STRATAQ_DRIVE_FOLDER_ID`` (override via ``STRATAQ_DRIVE_FOLDER_ID``)
- ``Colab Notebooks``: ``YOUR_COLAB_NOTEBOOKS_FOLDER_ID`` (override via ``STRATAQ_COLAB_NOTEBOOKS_FOLDER_ID``, ``application/vnd.google.colaboratory``)
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from strataq.colab import (
    COLAB_NOTEBOOK_MIME_TYPE,
    DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID,
    DEFAULT_DRIVE_PROJECT_FOLDER_ID,
    DRIVE_PROJECT_SUBDIRS,
)

__all__ = [
    "COLAB_NOTEBOOKS_FOLDER_URL",
    "COLAB_NOTEBOOK_MIME_TYPE",
    "CommandResult",
    "CommandRunner",
    "DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID",
    "DEFAULT_DRIVE_PROJECT_FOLDER_ID",
    "DRIVE_FOLDER_MIME_TYPE",
    "DRIVE_PROJECT_FOLDER_URL",
    "DRIVE_PROJECT_SUBDIRS",
    "DriveItem",
    "DriveLayoutResult",
    "DriveScopeDiagnosis",
    "DriveScopeError",
    "DriveSyncClient",
    "DriveSyncError",
    "DriveSyncResult",
    "DriveTransferItem",
    "DriveValidationError",
    "HEAVY_LOCAL_SUBDIRS",
    "check_drive_status",
    "diagnose_drive_error",
    "diagnose_oauth_scope",
    "ensure_drive_layout",
    "pull_from_drive",
    "push_notebooks_to_drive",
    "push_to_drive",
    "run_drive_sync_action",
]

DRIVE_FOLDER_MIME_TYPE: Final[str] = "application/vnd.google-apps.folder"
DRIVE_PROJECT_FOLDER_URL: Final[str] = (
    f"https://drive.google.com/drive/folders/{DEFAULT_DRIVE_PROJECT_FOLDER_ID}"
)
COLAB_NOTEBOOKS_FOLDER_URL: Final[str] = (
    f"https://drive.google.com/drive/folders/{DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID}"
)
HEAVY_LOCAL_SUBDIRS: Final[frozenset[str]] = frozenset(
    {"weights", "hf_cache", "checkpoints", "datasets", "wheels", "snapshots"}
)

_DRIVE_ID_RE: Final[re.Pattern[str]] = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z")
_MIME_TYPE_RE: Final[re.Pattern[str]] = re.compile(
    r"\A[A-Za-z0-9][A-Za-z0-9!#$&^_.+-]*/[A-Za-z0-9][A-Za-z0-9!#$&^_.+-]*\Z"
)
_TEXT_ID_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(
        r"(?:^|[\s(])id\s*[:=]\s*([A-Za-z0-9][A-Za-z0-9_-]{2,127})(?=$|[\s,;.)\]\"'/])",
        re.IGNORECASE | re.MULTILINE,
    ),
    re.compile(r"/(?:folders|d)/([A-Za-z0-9][A-Za-z0-9_-]{2,127})(?=$|[/?#\s])"),
    re.compile(r"\bid=([A-Za-z0-9][A-Za-z0-9_-]{2,127})(?=$|[&#\s])"),
)
_CONTROL_CHARS_RE: Final[re.Pattern[str]] = re.compile(r"[\x00-\x1f\x7f]")
_CAPABILITY_FILTER: Final[str] = "canAddChildren,canEdit,canListChildren"


class DriveValidationError(ValueError):
    """Raised when local paths, Drive IDs, filenames, or CLI actions fail validation."""


class DriveSyncError(RuntimeError):
    """Raised when a ``gdrive`` CLI invocation fails."""

    def __init__(
        self,
        message: str,
        *,
        diagnosis: DriveScopeDiagnosis | None = None,
        returncode: int | None = None,
        command: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.diagnosis = diagnosis
        self.returncode = returncode
        self.command = tuple(command)


class DriveScopeError(DriveSyncError):
    """Raised when OAuth scope restrictions (e.g. ``drive.file`` vs full ``drive``) block access."""


@dataclass(frozen=True)
class CommandResult:
    """Normalized subprocess output from a ``gdrive`` command."""

    command: tuple[str, ...]
    returncode: int
    stdout: str = ""
    stderr: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": list(self.command),
            "returncode": self.returncode,
            "ok": self.ok,
            "stdout": self.stdout,
            "stderr": self.stderr,
        }


CommandRunner = Callable[
    [Sequence[str]],
    CommandResult | subprocess.CompletedProcess[str] | Mapping[str, Any],
]


@dataclass(frozen=True)
class DriveItem:
    """Metadata for a single Google Drive file or folder."""

    id: str
    name: str
    mime_type: str
    size: int | None = None
    modified_time: str | None = None
    parents: tuple[str, ...] = ()
    web_view_link: str | None = None
    trashed: bool = False

    @property
    def is_folder(self) -> bool:
        return self.mime_type == DRIVE_FOLDER_MIME_TYPE

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "mime_type": self.mime_type,
            "is_folder": self.is_folder,
            "size": self.size,
            "modified_time": self.modified_time,
            "parents": list(self.parents),
            "web_view_link": self.web_view_link,
            "trashed": self.trashed,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DriveItem:
        if not isinstance(data, Mapping):
            raise DriveValidationError("DriveItem payload must be a mapping")
        item_id = str(data.get("id", "")).strip()
        name = str(data.get("name", ""))
        mime = str(data.get("mimeType") or data.get("mime_type") or "")
        raw_size = data.get("size")
        size: int | None = None
        if raw_size is not None and raw_size != "":
            try:
                size = int(raw_size)
            except (TypeError, ValueError):
                size = None
        mod_raw = data.get("modifiedTime") or data.get("modified_time")
        mod_time = str(mod_raw) if mod_raw is not None else None
        raw_parents = data.get("parents")
        parents: tuple[str, ...] = (
            tuple(str(p) for p in raw_parents)
            if isinstance(raw_parents, Sequence) and not isinstance(raw_parents, (str, bytes))
            else ()
        )
        link_raw = data.get("webViewLink") or data.get("web_view_link")
        link = str(link_raw) if link_raw is not None else None
        trashed = bool(data.get("trashed", False))
        return cls(
            id=item_id,
            name=name,
            mime_type=mime,
            size=size,
            modified_time=mod_time,
            parents=parents,
            web_view_link=link,
            trashed=trashed,
        )


@dataclass(frozen=True)
class DriveScopeDiagnosis:
    """Structured diagnosis for Google Drive CLI errors and OAuth scope shortfalls."""

    category: str
    http_status: int | None
    is_scope_issue: bool
    suspected_scope: str | None
    summary: str
    remediation: tuple[str, ...]
    raw_error: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "http_status": self.http_status,
            "is_scope_issue": self.is_scope_issue,
            "suspected_scope": self.suspected_scope,
            "summary": self.summary,
            "remediation": list(self.remediation),
            "raw_error": self.raw_error,
        }


@dataclass(frozen=True)
class DriveLayoutResult:
    """Outcome of idempotent Google Drive 10-subdirectory hierarchy creation."""

    folder_id: str
    subdirs: dict[str, str | None]
    existing: dict[str, str]
    created: dict[str, str]
    warnings: tuple[str, ...]
    commands: tuple[tuple[str, ...], ...]
    dry_run: bool
    ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "folder_id": self.folder_id,
            "subdirs": dict(self.subdirs),
            "existing": dict(self.existing),
            "created": dict(self.created),
            "warnings": list(self.warnings),
            "commands": [list(c) for c in self.commands],
            "dry_run": self.dry_run,
            "ok": self.ok,
        }


@dataclass(frozen=True)
class DriveTransferItem:
    """Single uploaded, updated, downloaded, skipped, or planned Drive transfer item."""

    local_path: str
    remote_name: str
    parent_id: str | None
    file_id: str | None
    action: str
    mime_type: str | None = None
    colab_url: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "local_path": self.local_path,
            "remote_name": self.remote_name,
            "parent_id": self.parent_id,
            "file_id": self.file_id,
            "action": self.action,
            "mime_type": self.mime_type,
            "colab_url": self.colab_url,
        }


@dataclass(frozen=True)
class DriveSyncResult:
    """Structured outcome of a ``push``, ``pull``, or ``push_notebooks`` operation."""

    action: str
    folder_id: str
    items: tuple[DriveTransferItem, ...]
    commands: tuple[tuple[str, ...], ...]
    warnings: tuple[str, ...]
    dry_run: bool
    ok: bool
    diagnosis: DriveScopeDiagnosis | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def uploaded_count(self) -> int:
        return sum(1 for item in self.items if item.action == "uploaded")

    @property
    def updated_count(self) -> int:
        return sum(1 for item in self.items if item.action == "updated")

    @property
    def downloaded_count(self) -> int:
        return sum(1 for item in self.items if item.action == "downloaded")

    @property
    def skipped_count(self) -> int:
        return sum(1 for item in self.items if item.action == "skipped")

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "folder_id": self.folder_id,
            "items": [item.to_dict() for item in self.items],
            "commands": [list(c) for c in self.commands],
            "warnings": list(self.warnings),
            "dry_run": self.dry_run,
            "ok": self.ok,
            "uploaded_count": self.uploaded_count,
            "updated_count": self.updated_count,
            "downloaded_count": self.downloaded_count,
            "skipped_count": self.skipped_count,
            "diagnosis": self.diagnosis.to_dict() if self.diagnosis is not None else None,
            "metadata": dict(self.metadata),
        }


def _is_colab_environment() -> bool:
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        return True
    try:
        import google.colab  # type: ignore[import-not-found]  # noqa: F401
    except Exception:
        return False
    return True


def _validate_folder_id(folder_id: str, label: str = "folder_id") -> str:
    if not isinstance(folder_id, str) or not _DRIVE_ID_RE.match(folder_id):
        raise DriveValidationError(
            f"Invalid {label} {folder_id!r}: must match ^[A-Za-z0-9][A-Za-z0-9_-]{{0,127}}$"
        )
    return folder_id


def _validate_drive_name(name: str, label: str = "name") -> str:
    if not isinstance(name, str) or name.strip() == "":
        raise DriveValidationError(f"Invalid {label}: must be a non-empty string")
    if name in {".", ".."} or "/" in name or "\\" in name:
        raise DriveValidationError(f"Invalid {label} {name!r}: path separators and '..' forbidden")
    if name.startswith("-"):
        raise DriveValidationError(f"Invalid {label} {name!r}: leading '-' forbidden")
    if _CONTROL_CHARS_RE.search(name):
        raise DriveValidationError(f"Invalid {label} {name!r}: control characters forbidden")
    return name


def _validate_remote_filename(name: str) -> str:
    if not isinstance(name, str) or name.strip() == "":
        raise DriveValidationError(f"Unsafe remote filename {name!r}: empty")
    if name in {".", ".."} or "/" in name or "\\" in name or ".." in Path(name).parts:
        raise DriveValidationError(
            f"Unsafe remote filename {name!r}: path traversal or separator detected"
        )
    if _CONTROL_CHARS_RE.search(name):
        raise DriveValidationError(f"Unsafe remote filename {name!r}: control characters")
    if Path(name).name != name:
        raise DriveValidationError(f"Unsafe remote filename {name!r}: must be a single component")
    return name


def _validate_remote_subdir_parts(remote_subdir: str) -> tuple[str, ...]:
    if not isinstance(remote_subdir, str) or remote_subdir.strip() == "":
        raise DriveValidationError("remote_subdir must be a non-empty relative path string")
    if remote_subdir.startswith(("/", "\\")) or "\\" in remote_subdir:
        raise DriveValidationError(
            f"Invalid remote_subdir {remote_subdir!r}: must be a relative POSIX path"
        )
    parts = [p for p in remote_subdir.split("/") if p != ""]
    if not parts:
        raise DriveValidationError(f"Invalid remote_subdir {remote_subdir!r}")
    for part in parts:
        _validate_drive_name(part, label="remote_subdir component")
    return tuple(parts)


def _validate_mime_type(mime_type: str) -> str:
    if not isinstance(mime_type, str) or mime_type == "":
        raise DriveValidationError(f"Invalid mime_type {mime_type!r}: must be a non-empty string")
    if mime_type.startswith("-") or not _MIME_TYPE_RE.match(mime_type):
        raise DriveValidationError(
            f"Invalid mime_type {mime_type!r}: expected 'type/subtype' without whitespace, "
            "control characters, or leading '-'"
        )
    return mime_type


def _safe_local_arg(path: Path) -> str:
    return str(path.resolve())


def _normalize_command_result(
    cmd: Sequence[str],
    raw: CommandResult | subprocess.CompletedProcess[str] | Mapping[str, Any],
) -> CommandResult:
    cmd_tuple = tuple(cmd)
    if isinstance(raw, CommandResult):
        return raw
    if isinstance(raw, subprocess.CompletedProcess):
        return CommandResult(
            command=cmd_tuple,
            returncode=int(raw.returncode),
            stdout=raw.stdout if isinstance(raw.stdout, str) else "",
            stderr=raw.stderr if isinstance(raw.stderr, str) else "",
        )
    if isinstance(raw, Mapping):
        return CommandResult(
            command=tuple(raw.get("command", cmd_tuple)),
            returncode=int(raw.get("returncode", 0)),
            stdout=str(raw.get("stdout", "")),
            stderr=str(raw.get("stderr", "")),
        )
    raise DriveValidationError(
        f"Custom runner returned unsupported result type: {type(raw).__name__}"
    )


def _parse_json_stdout(stdout: str, context: str) -> Any:
    stripped = stdout.strip()
    if stripped == "":
        return {}
    try:
        return json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise DriveSyncError(f"Malformed JSON from gdrive ({context}): {exc}") from exc


def _parse_item_list(payload: Any) -> list[DriveItem]:
    if isinstance(payload, list):
        raw_items = payload
    elif isinstance(payload, Mapping):
        for key in ("files", "items", "entries"):
            val = payload.get(key)
            if isinstance(val, list):
                raw_items = val
                break
        else:
            raw_items = []
    else:
        raw_items = []
    return [DriveItem.from_dict(it) for it in raw_items if isinstance(it, Mapping)]


def _extract_item_id(payload: Any) -> str | None:
    if isinstance(payload, Mapping):
        for key in ("id", "fileId", "file_id"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        nested = payload.get("file") or payload.get("item")
        if isinstance(nested, Mapping):
            return _extract_item_id(nested)
    return None


def _parse_quota_stdout(stdout: str) -> dict[str, Any]:
    """Parse ``gdrive readonly quota`` output accepting both JSON and human-readable text."""
    stripped = stdout.strip()
    if stripped == "":
        return {}
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, Mapping):
        return dict(parsed)
    if parsed is not None:
        return {"value": parsed}

    parsed_text: dict[str, Any] = {"raw": stripped}
    for line in stripped.splitlines():
        if ":" not in line:
            continue
        key_raw, val_raw = line.split(":", 1)
        key = key_raw.strip().lower().replace(" ", "_")
        val = val_raw.strip()
        if key and val:
            parsed_text[key] = val
    return parsed_text


def _extract_item_id_from_stdout(stdout: str, context: str) -> str | None:
    """Extract a Drive item ID from ``gdrive mutate`` output (JSON or plain text)."""
    _ = context
    stripped = stdout.strip()
    if stripped == "":
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        parsed = None
    if parsed is not None:
        return _extract_item_id(parsed)

    for pattern in _TEXT_ID_PATTERNS:
        match = pattern.search(stripped)
        if match:
            return match.group(1).strip()
    if _DRIVE_ID_RE.match(stripped):
        return stripped
    return None


def diagnose_drive_error(
    stderr: str,
    stdout: str = "",
    returncode: int = 1,
    *,
    folder_id: str | None = None,
    quota_ok: bool | None = None,
    shared_drives_error: str | None = None,
    root_info_error: str | None = None,
    full_scope_verified: bool = False,
) -> DriveScopeDiagnosis:
    """Classify ``gdrive`` CLI errors and distinguish ``drive.file`` OAuth scope issues."""
    primary = f"{stderr}\n{stdout}".strip()
    primary_low = primary.lower()
    sd_low = (shared_drives_error or "").lower()
    root_low = (root_info_error or "").lower()

    if returncode == 0 and primary == "" and not sd_low:
        return DriveScopeDiagnosis(
            category="ok",
            http_status=200,
            is_scope_issue=False,
            suspected_scope=None,
            summary="Google Drive access verified with no errors.",
            remediation=(),
            raw_error="",
        )

    if returncode == 127 or "binary not found" in primary_low or (
        "no such file or directory" in primary_low and "gdrive" in primary_low
    ):
        return DriveScopeDiagnosis(
            category="binary_missing",
            http_status=None,
            is_scope_issue=False,
            suspected_scope=None,
            summary="The 'gdrive' CLI binary was not found on PATH.",
            remediation=(
                "Ensure the official Antigravity gdrive plugin is connected and /opt/antigravity/bin "
                "is on PATH.",
            ),
            raw_error=primary,
        )

    has_scope_403_primary = (
        "access_token_scope_insufficient" in primary_low
        or "insufficient authentication scopes" in primary_low
    )
    has_scope_403_sd = (
        "access_token_scope_insufficient" in sd_low
        or "insufficient authentication scopes" in sd_low
    )

    if has_scope_403_primary:
        return DriveScopeDiagnosis(
            category="scope_insufficient_403",
            http_status=403,
            is_scope_issue=True,
            suspected_scope="drive.file",
            summary=(
                "Google Drive OAuth token returned HTTP 403 ACCESS_TOKEN_SCOPE_INSUFFICIENT "
                "(likely restricted to per-file 'drive.file' scope)."
            ),
            remediation=(
                "Reconnect the Google Drive OAuth plugin with full "
                "'https://www.googleapis.com/auth/drive' scope, or explicitly attach the target "
                "Drive folders to project resources so per-file consent grants access.",
                "Verify access with: gdrive readonly info "
                f"{folder_id or DEFAULT_DRIVE_PROJECT_FOLDER_ID} --json",
            ),
            raw_error=primary,
        )

    if any(
        tok in primary_low
        for tok in (
            "error 401",
            "invalid_grant",
            "token expired",
            "bad credentials",
            "not logged in",
            "unauthenticated",
        )
    ):
        return DriveScopeDiagnosis(
            category="auth_required",
            http_status=401,
            is_scope_issue=False,
            suspected_scope=None,
            summary="Google Drive OAuth credentials are missing, expired, or revoked (HTTP 401).",
            remediation=(
                "Reconnect the Google Drive plugin on the Customizations page to refresh OAuth "
                "credentials.",
                "Verify login state with: gdrive auth status",
            ),
            raw_error=primary,
        )

    if (
        "error 404" in primary_low
        or "file not found" in primary_low
        or "notfound" in primary_low
    ):
        target_desc = f"folder '{folder_id}'" if folder_id else "target Drive resource"
        if full_scope_verified and not has_scope_403_sd:
            return DriveScopeDiagnosis(
                category="not_found_404",
                http_status=404,
                is_scope_issue=False,
                suspected_scope=None,
                summary=(
                    f"HTTP 404 File not found for {target_desc} despite full Drive scope being "
                    "verified (wrong folder ID, deleted folder, or different Google account)."
                ),
                remediation=(
                    f"Confirm {target_desc} exists and is shared with the authenticated Google "
                    "account.",
                    "Check folder IDs: StrataQ="
                    f"{DEFAULT_DRIVE_PROJECT_FOLDER_ID}, Colab Notebooks="
                    f"{DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID}.",
                ),
                raw_error=primary,
            )

        evidence_bits: list[str] = []
        if quota_ok:
            evidence_bits.append("readonly quota succeeded")
        if has_scope_403_sd:
            evidence_bits.append("shared-drives returned 403 ACCESS_TOKEN_SCOPE_INSUFFICIENT")
        if "404" in root_low or "not found" in root_low:
            evidence_bits.append("readonly info root also returned 404")
        evidence_str = f" ({'; '.join(evidence_bits)})" if evidence_bits else ""

        return DriveScopeDiagnosis(
            category="drive_file_scope_404",
            http_status=404,
            is_scope_issue=True,
            suspected_scope="drive.file",
            summary=(
                f"HTTP 404 File not found for {target_desc}{evidence_str}: strongly indicates "
                "granular 'drive.file'-only OAuth consent hiding pre-existing folders."
            ),
            remediation=(
                "Add both folders to project resources or reconnect the Google Drive plugin with "
                "full 'https://www.googleapis.com/auth/drive' scope.",
                "Confirm the authenticated Google account owns the 30 TB Drive containing "
                f"StrataQ ({DEFAULT_DRIVE_PROJECT_FOLDER_ID}) and Colab Notebooks "
                f"({DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID}).",
            ),
            raw_error=primary,
        )

    if has_scope_403_sd:
        return DriveScopeDiagnosis(
            category="scope_insufficient_403",
            http_status=403,
            is_scope_issue=True,
            suspected_scope="drive.file",
            summary=(
                "Google Drive probe 'shared-drives' failed with HTTP 403 "
                "ACCESS_TOKEN_SCOPE_INSUFFICIENT (token limited to 'drive.file' scope)."
            ),
            remediation=(
                "Reconnect Google Drive with full 'https://www.googleapis.com/auth/drive' scope "
                "or attach required folders explicitly as project resources.",
            ),
            raw_error=shared_drives_error or primary,
        )

    if "error 403" in primary_low or "forbidden" in primary_low or "permission" in primary_low:
        return DriveScopeDiagnosis(
            category="permission_denied_403",
            http_status=403,
            is_scope_issue=False,
            suspected_scope=None,
            summary="Google Drive returned HTTP 403 permission denied on the requested resource.",
            remediation=(
                "Verify the authenticated account has Editor/Owner permissions "
                "(canAddChildren, canEdit, canListChildren) on the folder.",
            ),
            raw_error=primary,
        )

    if (
        "error 429" in primary_low
        or "ratelimitexceeded" in primary_low
        or "userratelimitexceeded" in primary_low
    ):
        return DriveScopeDiagnosis(
            category="rate_limited_429",
            http_status=429,
            is_scope_issue=False,
            suspected_scope=None,
            summary="Google Drive API rate limit exceeded (HTTP 429).",
            remediation=("Retry with exponential backoff or batch small files into .tar bundles.",),
            raw_error=primary,
        )

    if any(
        tok in primary_low
        for tok in (
            "nxdomain",
            "no such host",
            "connection refused",
            "timed out",
            "timeout",
            "temporary failure in name resolution",
        )
    ):
        return DriveScopeDiagnosis(
            category="network_error",
            http_status=None,
            is_scope_issue=False,
            suspected_scope=None,
            summary="Network or DNS failure contacting Google Drive API.",
            remediation=(
                "Verify outbound HTTPS access to www.googleapis.com and drive.googleapis.com.",
            ),
            raw_error=primary,
        )

    return DriveScopeDiagnosis(
        category="unknown_error",
        http_status=None,
        is_scope_issue=False,
        suspected_scope=None,
        summary=f"gdrive CLI exited with code {returncode}.",
        remediation=("Inspect raw stderr and run 'gdrive auth status' to troubleshoot.",),
        raw_error=primary,
    )


class DriveSyncClient:
    """Testable, idempotent wrapper around the ``gdrive`` CLI for project Drive sync."""

    def __init__(
        self,
        *,
        project_folder_id: str = DEFAULT_DRIVE_PROJECT_FOLDER_ID,
        notebooks_folder_id: str = DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID,
        gdrive_bin: str = "gdrive",
        runner: CommandRunner | None = None,
        dry_run: bool = False,
        timeout_seconds: float = 120.0,
    ) -> None:
        self.project_folder_id = _validate_folder_id(project_folder_id, "project_folder_id")
        self.notebooks_folder_id = _validate_folder_id(notebooks_folder_id, "notebooks_folder_id")
        if not isinstance(gdrive_bin, str) or gdrive_bin.strip() == "":
            raise DriveValidationError("gdrive_bin must be a non-empty string")
        if "\x00" in gdrive_bin:
            raise DriveValidationError("gdrive_bin must not contain NUL bytes")
        if runner is not None and not callable(runner):
            raise DriveValidationError("runner must be callable or None")
        if not isinstance(dry_run, bool):
            raise DriveValidationError("dry_run must be bool")
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
            raise DriveValidationError("timeout_seconds must be a positive finite number")
        try:
            timeout_f = float(timeout_seconds)
        except OverflowError as exc:
            raise DriveValidationError("timeout_seconds overflowed float range") from exc
        if not math.isfinite(timeout_f) or timeout_f <= 0.0:
            raise DriveValidationError(
                f"timeout_seconds must be finite and strictly > 0, got {timeout_seconds!r}"
            )
        self.gdrive_bin = gdrive_bin
        self._runner = runner
        self.dry_run = dry_run
        self.timeout_seconds = timeout_f

    def _effective_dry_run(self, dry_run: bool | None) -> bool:
        if dry_run is None:
            return self.dry_run
        if not isinstance(dry_run, bool):
            raise DriveValidationError("dry_run must be bool or None")
        return dry_run

    def _exec(
        self,
        cmd: Sequence[str],
        *,
        commands_log: list[tuple[str, ...]],
        allow_failure: bool = False,
        folder_id: str | None = None,
    ) -> CommandResult:
        cmd_tuple = tuple(cmd)
        commands_log.append(cmd_tuple)
        if self._runner is not None:
            res = _normalize_command_result(cmd_tuple, self._runner(cmd_tuple))
        else:
            try:
                cp = subprocess.run(
                    list(cmd_tuple),
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=self.timeout_seconds,
                )
                res = CommandResult(
                    command=cmd_tuple,
                    returncode=cp.returncode,
                    stdout=cp.stdout,
                    stderr=cp.stderr,
                )
            except FileNotFoundError as exc:
                res = CommandResult(
                    command=cmd_tuple,
                    returncode=127,
                    stdout="",
                    stderr=f"gdrive binary not found: {exc}",
                )
            except subprocess.TimeoutExpired as exc:
                res = CommandResult(
                    command=cmd_tuple,
                    returncode=124,
                    stdout=str(exc.stdout or ""),
                    stderr=f"gdrive command timed out after {self.timeout_seconds}s",
                )

        if not res.ok and not allow_failure:
            diag = diagnose_drive_error(
                res.stderr,
                res.stdout,
                res.returncode,
                folder_id=folder_id,
            )
            exc_cls = DriveScopeError if diag.is_scope_issue else DriveSyncError
            raise exc_cls(
                f"{diag.summary} (cmd={' '.join(cmd_tuple)})",
                diagnosis=diag,
                returncode=res.returncode,
                command=cmd_tuple,
            )
        return res

    def _list_folder_items(
        self,
        folder_id: str,
        *,
        commands_log: list[tuple[str, ...]],
        max_items: int = 0,
        cache: dict[str, list[DriveItem]] | None = None,
    ) -> list[DriveItem]:
        if cache is not None and folder_id in cache:
            return cache[folder_id]
        cmd = [
            self.gdrive_bin,
            "readonly",
            "ls",
            folder_id,
            "--max",
            str(max_items),
            "--json",
        ]
        res = self._exec(cmd, commands_log=commands_log, folder_id=folder_id)
        items = _parse_item_list(_parse_json_stdout(res.stdout, f"ls {folder_id}"))
        if cache is not None:
            cache[folder_id] = items
        return items

    def _resolve_or_create_subdir_path(
        self,
        root_folder_id: str,
        parts: Sequence[str],
        *,
        create_missing: bool,
        commands_log: list[tuple[str, ...]],
        ls_cache: dict[str, list[DriveItem]],
    ) -> str:
        current_id = root_folder_id
        for part in parts:
            items = self._list_folder_items(
                current_id, commands_log=commands_log, max_items=0, cache=ls_cache
            )
            matching = [
                it for it in items if not it.trashed and it.is_folder and it.name == part
            ]
            if matching:
                current_id = matching[0].id
                continue
            if not create_missing:
                raise DriveSyncError(
                    f"Remote subdirectory '{part}' not found inside folder '{current_id}'",
                    command=(),
                )
            mk_cmd = [
                self.gdrive_bin,
                "mutate",
                "mkdir",
                part,
                "--parent",
                current_id,
                "--json",
            ]
            mk_res = self._exec(mk_cmd, commands_log=commands_log, folder_id=current_id)
            new_id = _extract_item_id_from_stdout(mk_res.stdout, f"mkdir {part}")
            if not new_id:
                raise DriveSyncError(
                    f"gdrive mutate mkdir '{part}' did not return a folder id",
                    command=mk_cmd,
                )
            ls_cache[current_id].append(
                DriveItem(id=new_id, name=part, mime_type=DRIVE_FOLDER_MIME_TYPE)
            )
            ls_cache[new_id] = []
            current_id = new_id
        return current_id

    def status(
        self,
        *,
        folder_id: str | None = None,
        notebooks_folder_id: str | None = None,
        dry_run: bool | None = None,
    ) -> dict[str, Any]:
        """Inspect auth status, Drive quota, and capabilities on both project folders."""
        proj_id = _validate_folder_id(folder_id or self.project_folder_id, "folder_id")
        nb_id = _validate_folder_id(
            notebooks_folder_id or self.notebooks_folder_id, "notebooks_folder_id"
        )
        is_dry = self._effective_dry_run(dry_run)

        planned: list[list[str]] = [
            [self.gdrive_bin, "auth", "status"],
            [self.gdrive_bin, "readonly", "quota", "--json"],
            [self.gdrive_bin, "readonly", "info", proj_id, "--json"],
            [
                self.gdrive_bin,
                "readonly",
                "capabilities",
                proj_id,
                "--filter",
                _CAPABILITY_FILTER,
                "--json",
            ],
            [self.gdrive_bin, "readonly", "info", nb_id, "--json"],
            [
                self.gdrive_bin,
                "readonly",
                "capabilities",
                nb_id,
                "--filter",
                _CAPABILITY_FILTER,
                "--json",
            ],
        ]
        if is_dry:
            return {
                "ok": True,
                "dry_run": True,
                "project_folder_id": proj_id,
                "notebooks_folder_id": nb_id,
                "planned_commands": planned,
            }

        commands_log: list[tuple[str, ...]] = []
        auth_res = self._exec(planned[0], commands_log=commands_log, allow_failure=True)
        quota_res = self._exec(planned[1], commands_log=commands_log, allow_failure=True)
        proj_info = self._exec(
            planned[2], commands_log=commands_log, allow_failure=True, folder_id=proj_id
        )
        proj_caps = self._exec(
            planned[3], commands_log=commands_log, allow_failure=True, folder_id=proj_id
        )
        nb_info = self._exec(
            planned[4], commands_log=commands_log, allow_failure=True, folder_id=nb_id
        )
        nb_caps = self._exec(
            planned[5], commands_log=commands_log, allow_failure=True, folder_id=nb_id
        )

        diagnosis: DriveScopeDiagnosis | None = None
        first_fail: tuple[CommandResult, str] | None = None
        for res, fid in ((proj_info, proj_id), (nb_info, nb_id)):
            if not res.ok:
                first_fail = (res, fid)
                break

        if first_fail is not None:
            fail_res, fail_fid = first_fail
            root_err: str | None = None
            sd_err: str | None = None
            full_scope = False
            if "404" in (fail_res.stderr + fail_res.stdout).lower() or "not found" in (
                fail_res.stderr + fail_res.stdout
            ).lower():
                root_res = self._exec(
                    [self.gdrive_bin, "readonly", "info", "root", "--json"],
                    commands_log=commands_log,
                    allow_failure=True,
                )
                sd_res = self._exec(
                    [self.gdrive_bin, "readonly", "shared-drives", "--json"],
                    commands_log=commands_log,
                    allow_failure=True,
                )
                if not root_res.ok:
                    root_err = root_res.stderr or root_res.stdout
                if not sd_res.ok:
                    sd_err = sd_res.stderr or sd_res.stdout
                else:
                    full_scope = True
            diagnosis = diagnose_drive_error(
                fail_res.stderr,
                fail_res.stdout,
                fail_res.returncode,
                folder_id=fail_fid,
                quota_ok=quota_res.ok,
                shared_drives_error=sd_err,
                root_info_error=root_err,
                full_scope_verified=full_scope,
            )
        elif not auth_res.ok or not quota_res.ok:
            err_res = auth_res if not auth_res.ok else quota_res
            diagnosis = diagnose_drive_error(
                err_res.stderr, err_res.stdout, err_res.returncode
            )
        else:
            diagnosis = diagnose_drive_error("", "", 0)

        overall_ok = auth_res.ok and quota_res.ok and proj_info.ok and nb_info.ok
        return {
            "ok": overall_ok,
            "dry_run": False,
            "project_folder_id": proj_id,
            "notebooks_folder_id": nb_id,
            "auth": auth_res.to_dict(),
            "quota": _parse_quota_stdout(quota_res.stdout) if quota_res.ok else None,
            "project_folder": {
                "id": proj_id,
                "accessible": proj_info.ok,
                "info": _parse_json_stdout(proj_info.stdout, "project info")
                if proj_info.ok
                else None,
                "capabilities": _parse_json_stdout(proj_caps.stdout, "project capabilities")
                if proj_caps.ok
                else None,
            },
            "notebooks_folder": {
                "id": nb_id,
                "accessible": nb_info.ok,
                "info": _parse_json_stdout(nb_info.stdout, "notebooks info")
                if nb_info.ok
                else None,
                "capabilities": _parse_json_stdout(nb_caps.stdout, "notebooks capabilities")
                if nb_caps.ok
                else None,
            },
            "diagnosis": diagnosis.to_dict(),
            "commands": [list(c) for c in commands_log],
        }

    def diagnose_oauth_scope(
        self,
        *,
        folder_id: str | None = None,
        dry_run: bool | None = None,
    ) -> DriveScopeDiagnosis:
        """Run read-only OAuth scope diagnostic probes against ``folder_id``, ``root``, and ``shared-drives``."""
        proj_id = _validate_folder_id(folder_id or self.project_folder_id, "folder_id")
        if self._effective_dry_run(dry_run):
            return DriveScopeDiagnosis(
                category="dry_run",
                http_status=None,
                is_scope_issue=False,
                suspected_scope=None,
                summary=f"Dry-run: would probe quota, info({proj_id}), info(root), shared-drives.",
                remediation=(),
                raw_error="",
            )
        commands_log: list[tuple[str, ...]] = []
        quota_res = self._exec(
            [self.gdrive_bin, "readonly", "quota", "--json"],
            commands_log=commands_log,
            allow_failure=True,
        )
        folder_res = self._exec(
            [self.gdrive_bin, "readonly", "info", proj_id, "--json"],
            commands_log=commands_log,
            allow_failure=True,
            folder_id=proj_id,
        )
        root_res = self._exec(
            [self.gdrive_bin, "readonly", "info", "root", "--json"],
            commands_log=commands_log,
            allow_failure=True,
        )
        sd_res = self._exec(
            [self.gdrive_bin, "readonly", "shared-drives", "--json"],
            commands_log=commands_log,
            allow_failure=True,
        )
        if folder_res.ok and quota_res.ok:
            return diagnose_drive_error("", "", 0, folder_id=proj_id, quota_ok=True)
        primary = folder_res if not folder_res.ok else quota_res
        return diagnose_drive_error(
            primary.stderr,
            primary.stdout,
            primary.returncode,
            folder_id=proj_id,
            quota_ok=quota_res.ok,
            shared_drives_error=None if sd_res.ok else (sd_res.stderr or sd_res.stdout),
            root_info_error=None if root_res.ok else (root_res.stderr or root_res.stdout),
            full_scope_verified=sd_res.ok,
        )

    def ensure_drive_layout(
        self,
        *,
        folder_id: str | None = None,
        subdirs: Sequence[str] = DRIVE_PROJECT_SUBDIRS,
        dry_run: bool | None = None,
    ) -> DriveLayoutResult:
        """Idempotently create the canonical 10-subdir hierarchy inside ``folder_id``."""
        target_id = _validate_folder_id(folder_id or self.project_folder_id, "folder_id")
        if isinstance(subdirs, (str, bytes)) or not isinstance(subdirs, Sequence):
            raise DriveValidationError("subdirs must be a sequence of folder names")
        deduped: list[str] = []
        seen: set[str] = set()
        for raw_name in subdirs:
            valid_name = _validate_drive_name(raw_name, label="subdir")
            if valid_name not in seen:
                seen.add(valid_name)
                deduped.append(valid_name)

        is_dry = self._effective_dry_run(dry_run)
        if is_dry:
            planned_cmds = tuple(
                (self.gdrive_bin, "mutate", "mkdir", name, "--parent", target_id, "--json")
                for name in deduped
            )
            return DriveLayoutResult(
                folder_id=target_id,
                subdirs={name: None for name in deduped},
                existing={},
                created={},
                warnings=(),
                commands=planned_cmds,
                dry_run=True,
                ok=True,
            )

        commands_log: list[tuple[str, ...]] = []
        warnings: list[str] = []
        items = self._list_folder_items(target_id, commands_log=commands_log, max_items=0)
        folder_buckets: dict[str, list[DriveItem]] = {}
        for item in items:
            if not item.trashed and item.is_folder:
                folder_buckets.setdefault(item.name, []).append(item)

        existing: dict[str, str] = {}
        created: dict[str, str] = {}
        merged: dict[str, str | None] = {}

        for name in deduped:
            matches = folder_buckets.get(name, [])
            if matches:
                if len(matches) > 1:
                    warnings.append(
                        f"Duplicate remote folders named '{name}' found under '{target_id}'; "
                        f"reusing first ID '{matches[0].id}'."
                    )
                existing[name] = matches[0].id
                merged[name] = matches[0].id
                continue
            mk_cmd = [
                self.gdrive_bin,
                "mutate",
                "mkdir",
                name,
                "--parent",
                target_id,
                "--json",
            ]
            res = self._exec(mk_cmd, commands_log=commands_log, folder_id=target_id)
            new_id = _extract_item_id_from_stdout(res.stdout, f"mkdir {name}")
            if not new_id:
                raise DriveSyncError(
                    f"gdrive mutate mkdir '{name}' returned no folder ID",
                    command=mk_cmd,
                )
            created[name] = new_id
            merged[name] = new_id

        return DriveLayoutResult(
            folder_id=target_id,
            subdirs=merged,
            existing=existing,
            created=created,
            warnings=tuple(warnings),
            commands=tuple(commands_log),
            dry_run=False,
            ok=True,
        )

    def push(
        self,
        local_path: str | Path,
        *,
        folder_id: str | None = None,
        remote_subdir: str | None = None,
        mime_type: str | None = None,
        update_existing: bool = True,
        recursive: bool = True,
        exclude_names: Collection[str] = (".git", "__pycache__", ".DS_Store"),
        dry_run: bool | None = None,
    ) -> DriveSyncResult:
        """Upload or in-place update a local file or directory tree to Google Drive."""
        target_root = _validate_folder_id(folder_id or self.project_folder_id, "folder_id")
        if mime_type is not None:
            mime_type = _validate_mime_type(mime_type)
        src = Path(local_path)
        if not src.exists():
            raise DriveValidationError(f"Local path does not exist: {src}")
        subdir_parts = (
            _validate_remote_subdir_parts(remote_subdir) if remote_subdir is not None else ()
        )
        is_dry = self._effective_dry_run(dry_run)
        excluded = set(exclude_names)

        # Collect (local_file_path, relative_folder_parts_under_target)
        to_transfer: list[tuple[Path, tuple[str, ...]]] = []
        if src.is_file():
            _validate_drive_name(src.name, label="local filename")
            to_transfer.append((src, subdir_parts))
        elif src.is_dir():
            if recursive:
                for root_str, dirnames, filenames in os.walk(src):
                    dirnames[:] = sorted(d for d in dirnames if d not in excluded)
                    for dname in dirnames:
                        _validate_drive_name(dname, label="local subdirectory")
                    rel_dir = Path(root_str).relative_to(src)
                    rel_parts = tuple(p for p in rel_dir.parts if p not in {"", "."})
                    for part in rel_parts:
                        _validate_drive_name(part, label="local subdirectory")
                    for fname in sorted(filenames):
                        if fname in excluded:
                            continue
                        _validate_drive_name(fname, label="local filename")
                        to_transfer.append((Path(root_str) / fname, subdir_parts + rel_parts))
            else:
                for child in sorted(src.iterdir()):
                    if child.is_file() and child.name not in excluded:
                        _validate_drive_name(child.name, label="local filename")
                        to_transfer.append((child, subdir_parts))
        else:
            raise DriveValidationError(f"Unsupported local path type: {src}")

        if is_dry:
            planned_cmds: list[tuple[str, ...]] = []
            planned_items: list[DriveTransferItem] = []
            for fpath, rel_parts in to_transfer:
                eff_mime = (
                    mime_type
                    if mime_type is not None
                    else (COLAB_NOTEBOOK_MIME_TYPE if fpath.suffix == ".ipynb" else None)
                )
                cmd = [
                    self.gdrive_bin,
                    "mutate",
                    "upload",
                    _safe_local_arg(fpath),
                    "--parent",
                    target_root,
                ]
                if eff_mime is not None:
                    cmd.extend(["--mime-type", eff_mime])
                cmd.append("--json")
                planned_cmds.append(tuple(cmd))
                planned_items.append(
                    DriveTransferItem(
                        local_path=str(fpath.resolve()),
                        remote_name="/".join((*rel_parts, fpath.name)) if rel_parts else fpath.name,
                        parent_id=target_root,
                        file_id=None,
                        action="planned_upload",
                        mime_type=eff_mime,
                    )
                )
            return DriveSyncResult(
                action="push",
                folder_id=target_root,
                items=tuple(planned_items),
                commands=tuple(planned_cmds),
                warnings=(),
                dry_run=True,
                ok=True,
            )

        commands_log: list[tuple[str, ...]] = []
        warnings: list[str] = []
        ls_cache: dict[str, list[DriveItem]] = {}
        parent_id_cache: dict[tuple[str, ...], str] = {(): target_root}
        results: list[DriveTransferItem] = []

        for fpath, rel_parts in to_transfer:
            if rel_parts not in parent_id_cache:
                parent_id_cache[rel_parts] = self._resolve_or_create_subdir_path(
                    target_root,
                    rel_parts,
                    create_missing=True,
                    commands_log=commands_log,
                    ls_cache=ls_cache,
                )
            parent_id = parent_id_cache[rel_parts]
            eff_mime = (
                mime_type
                if mime_type is not None
                else (COLAB_NOTEBOOK_MIME_TYPE if fpath.suffix == ".ipynb" else None)
            )
            remote_items = self._list_folder_items(
                parent_id, commands_log=commands_log, max_items=0, cache=ls_cache
            )
            existing_files = [
                it for it in remote_items if not it.trashed and not it.is_folder and it.name == fpath.name
            ]
            if existing_files:
                if len(existing_files) > 1:
                    warnings.append(
                        f"Multiple existing remote files named '{fpath.name}' in '{parent_id}'; "
                        f"targeting '{existing_files[0].id}'."
                    )
                existing = existing_files[0]
                if not update_existing:
                    results.append(
                        DriveTransferItem(
                            local_path=str(fpath.resolve()),
                            remote_name=fpath.name,
                            parent_id=parent_id,
                            file_id=existing.id,
                            action="skipped",
                            mime_type=eff_mime,
                            colab_url=(
                                f"https://colab.research.google.com/drive/{existing.id}"
                                if eff_mime == COLAB_NOTEBOOK_MIME_TYPE
                                else None
                            ),
                        )
                    )
                    continue
                upd_cmd = [
                    self.gdrive_bin,
                    "mutate",
                    "update",
                    existing.id,
                    _safe_local_arg(fpath),
                ]
                if eff_mime is not None:
                    upd_cmd.extend(["--mime-type", eff_mime])
                upd_cmd.append("--json")
                upd_res = self._exec(upd_cmd, commands_log=commands_log, folder_id=parent_id)
                upd_id = (
                    _extract_item_id_from_stdout(upd_res.stdout, f"update {fpath.name}")
                    or existing.id
                )
                results.append(
                    DriveTransferItem(
                        local_path=str(fpath.resolve()),
                        remote_name=fpath.name,
                        parent_id=parent_id,
                        file_id=upd_id,
                        action="updated",
                        mime_type=eff_mime,
                        colab_url=(
                            f"https://colab.research.google.com/drive/{upd_id}"
                            if eff_mime == COLAB_NOTEBOOK_MIME_TYPE
                            else None
                        ),
                    )
                )
            else:
                up_cmd = [
                    self.gdrive_bin,
                    "mutate",
                    "upload",
                    _safe_local_arg(fpath),
                    "--parent",
                    parent_id,
                ]
                if eff_mime is not None:
                    up_cmd.extend(["--mime-type", eff_mime])
                up_cmd.append("--json")
                up_res = self._exec(up_cmd, commands_log=commands_log, folder_id=parent_id)
                new_id = _extract_item_id_from_stdout(up_res.stdout, f"upload {fpath.name}")
                if new_id:
                    ls_cache.setdefault(parent_id, []).append(
                        DriveItem(id=new_id, name=fpath.name, mime_type=eff_mime or "")
                    )
                results.append(
                    DriveTransferItem(
                        local_path=str(fpath.resolve()),
                        remote_name=fpath.name,
                        parent_id=parent_id,
                        file_id=new_id,
                        action="uploaded",
                        mime_type=eff_mime,
                        colab_url=(
                            f"https://colab.research.google.com/drive/{new_id}"
                            if (new_id and eff_mime == COLAB_NOTEBOOK_MIME_TYPE)
                            else None
                        ),
                    )
                )

        return DriveSyncResult(
            action="push",
            folder_id=target_root,
            items=tuple(results),
            commands=tuple(commands_log),
            warnings=tuple(warnings),
            dry_run=False,
            ok=True,
        )

    def pull(
        self,
        local_dir: str | Path,
        *,
        folder_id: str | None = None,
        file_id: str | None = None,
        remote_subdir: str | None = None,
        local_filename: str | None = None,
        overwrite: bool = False,
        max_files: int = 0,
        allow_heavy_local_pull: bool = False,
        dry_run: bool | None = None,
    ) -> DriveSyncResult:
        """Download a file or folder contents from Google Drive using ``gdrive readonly download --out``."""
        target_root = _validate_folder_id(folder_id or self.project_folder_id, "folder_id")
        if file_id is not None:
            _validate_folder_id(file_id, "file_id")
        if isinstance(max_files, bool) or not isinstance(max_files, int) or max_files < 0:
            raise DriveValidationError(f"max_files must be a non-negative int, got {max_files!r}")

        subdir_parts: tuple[str, ...] = ()
        if remote_subdir is not None:
            subdir_parts = _validate_remote_subdir_parts(remote_subdir)
            if (
                any(part.lower() in HEAVY_LOCAL_SUBDIRS for part in subdir_parts)
                and not _is_colab_environment()
                and not allow_heavy_local_pull
            ):
                raise DriveValidationError(
                    f"Method 2A Local Zero-Bloat Guard: refusing to pull heavy Drive subdir "
                    f"'{remote_subdir}' onto a non-Colab local machine. Heavy subdirectories "
                    f"({', '.join(sorted(HEAVY_LOCAL_SUBDIRS))}) must stay strictly between "
                    "Google Drive (30 TB) and Colab /content, or pass allow_heavy_local_pull=True "
                    "to override."
                )

        dst_dir = Path(local_dir)
        is_dry = self._effective_dry_run(dry_run)

        if is_dry:
            planned_cmds: list[tuple[str, ...]] = []
            planned_items: list[DriveTransferItem] = []
            if file_id is not None:
                safe_name = (
                    _validate_remote_filename(local_filename)
                    if local_filename is not None
                    else f"{file_id}.download"
                )
                out_path = (dst_dir / safe_name).resolve()
                dl_cmd = (
                    self.gdrive_bin,
                    "readonly",
                    "download",
                    file_id,
                    "--out",
                    str(out_path),
                )
                planned_cmds.append(dl_cmd)
                planned_items.append(
                    DriveTransferItem(
                        local_path=str(out_path),
                        remote_name=safe_name,
                        parent_id=target_root,
                        file_id=file_id,
                        action="planned_download",
                    )
                )
            else:
                ls_cmd = (
                    self.gdrive_bin,
                    "readonly",
                    "ls",
                    target_root,
                    "--max",
                    str(max_files),
                    "--json",
                )
                planned_cmds.append(ls_cmd)
            return DriveSyncResult(
                action="pull",
                folder_id=target_root,
                items=tuple(planned_items),
                commands=tuple(planned_cmds),
                warnings=(),
                dry_run=True,
                ok=True,
            )

        dst_dir.mkdir(parents=True, exist_ok=True)
        resolved_dst_root = dst_dir.resolve()
        commands_log: list[tuple[str, ...]] = []
        ls_cache: dict[str, list[DriveItem]] = {}
        results: list[DriveTransferItem] = []

        if file_id is not None:
            if local_filename is not None:
                fname = _validate_remote_filename(local_filename)
            else:
                info_cmd = [self.gdrive_bin, "readonly", "info", file_id, "--json"]
                info_res = self._exec(info_cmd, commands_log=commands_log, folder_id=file_id)
                info_obj = _parse_json_stdout(info_res.stdout, f"info {file_id}")
                raw_name = info_obj.get("name") if isinstance(info_obj, Mapping) else None
                if not isinstance(raw_name, str) or raw_name.strip() == "":
                    raise DriveSyncError(
                        f"Could not determine filename for file_id '{file_id}'",
                        command=info_cmd,
                    )
                fname = _validate_remote_filename(raw_name)

            target_file = (resolved_dst_root / fname).resolve()
            if target_file.parent != resolved_dst_root:
                raise DriveValidationError(f"Path traversal blocked for '{fname}'")

            if target_file.exists() and not overwrite:
                results.append(
                    DriveTransferItem(
                        local_path=str(target_file),
                        remote_name=fname,
                        parent_id=target_root,
                        file_id=file_id,
                        action="skipped",
                    )
                )
            else:
                dl_cmd_file: list[str] = [
                    self.gdrive_bin,
                    "readonly",
                    "download",
                    file_id,
                    "--out",
                    str(target_file),
                ]
                self._exec(dl_cmd_file, commands_log=commands_log, folder_id=file_id)
                results.append(
                    DriveTransferItem(
                        local_path=str(target_file),
                        remote_name=fname,
                        parent_id=target_root,
                        file_id=file_id,
                        action="downloaded",
                    )
                )
            return DriveSyncResult(
                action="pull",
                folder_id=target_root,
                items=tuple(results),
                commands=tuple(commands_log),
                warnings=(),
                dry_run=False,
                ok=True,
            )

        actual_folder_id = target_root
        if subdir_parts:
            actual_folder_id = self._resolve_or_create_subdir_path(
                target_root,
                subdir_parts,
                create_missing=False,
                commands_log=commands_log,
                ls_cache=ls_cache,
            )

        items = self._list_folder_items(
            actual_folder_id, commands_log=commands_log, max_items=max_files, cache=ls_cache
        )
        for item in items:
            if item.trashed or item.is_folder:
                continue
            safe_name = _validate_remote_filename(item.name)
            target_file = (resolved_dst_root / safe_name).resolve()
            if target_file.parent != resolved_dst_root:
                raise DriveValidationError(f"Path traversal blocked for '{item.name}'")
            if target_file.exists() and not overwrite:
                results.append(
                    DriveTransferItem(
                        local_path=str(target_file),
                        remote_name=safe_name,
                        parent_id=actual_folder_id,
                        file_id=item.id,
                        action="skipped",
                        mime_type=item.mime_type,
                    )
                )
                continue
            dl_cmd_item: list[str] = [
                self.gdrive_bin,
                "readonly",
                "download",
                item.id,
                "--out",
                str(target_file),
            ]
            self._exec(dl_cmd_item, commands_log=commands_log, folder_id=item.id)
            results.append(
                DriveTransferItem(
                    local_path=str(target_file),
                    remote_name=safe_name,
                    parent_id=actual_folder_id,
                    file_id=item.id,
                    action="downloaded",
                    mime_type=item.mime_type,
                )
            )

        return DriveSyncResult(
            action="pull",
            folder_id=actual_folder_id,
            items=tuple(results),
            commands=tuple(commands_log),
            warnings=(),
            dry_run=False,
            ok=True,
        )

    def push_notebooks(
        self,
        notebooks_source: str | Path | Sequence[str | Path],
        *,
        notebooks_folder_id: str | None = None,
        update_existing: bool = True,
        validate_json: bool = True,
        dry_run: bool | None = None,
    ) -> DriveSyncResult:
        """Upload/update ``.ipynb`` notebooks to ``Colab Notebooks`` with Colab MIME type."""
        nb_folder_id = _validate_folder_id(
            notebooks_folder_id or self.notebooks_folder_id, "notebooks_folder_id"
        )
        nb_paths: list[Path] = []
        if isinstance(notebooks_source, (bytes, bytearray)):
            raise DriveValidationError(
                "notebooks_source must be a path or sequence of paths, not bytes"
            )
        if isinstance(notebooks_source, (str, Path)):
            src = Path(notebooks_source)
            if not src.exists():
                raise DriveValidationError(f"Notebooks source does not exist: {src}")
            if src.is_dir():
                nb_paths = sorted(p for p in src.iterdir() if p.is_file() and p.suffix == ".ipynb")
            elif src.is_file():
                if src.suffix != ".ipynb":
                    raise DriveValidationError(f"Expected .ipynb file, got: {src}")
                nb_paths = [src]
            else:
                raise DriveValidationError(f"Unsupported notebooks source: {src}")
        elif isinstance(notebooks_source, Sequence):
            for entry in notebooks_source:
                if not isinstance(entry, (str, Path)):
                    raise DriveValidationError(
                        f"Notebook path entries must be str or Path, got {type(entry).__name__}"
                    )
                p = Path(entry)
                if not p.is_file():
                    raise DriveValidationError(f"Notebook file does not exist: {p}")
                if p.suffix != ".ipynb":
                    raise DriveValidationError(f"Expected .ipynb file, got: {p}")
                nb_paths.append(p)
            nb_paths.sort(key=lambda p: p.name)
        else:
            raise DriveValidationError("notebooks_source must be a path or sequence of paths")

        if not nb_paths:
            raise DriveValidationError("No .ipynb notebook files found to push")

        for p in nb_paths:
            _validate_drive_name(p.name, label="notebook filename")
            if validate_json:
                try:
                    obj = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise DriveValidationError(f"Invalid JSON in notebook '{p}': {exc}") from exc
                if (
                    not isinstance(obj, dict)
                    or "cells" not in obj
                    or "nbformat" not in obj
                ):
                    raise DriveValidationError(
                        f"Notebook '{p}' missing required 'cells' or 'nbformat' keys"
                    )

        is_dry = self._effective_dry_run(dry_run)
        if is_dry:
            planned_cmds: list[tuple[str, ...]] = []
            planned_items: list[DriveTransferItem] = []
            for p in nb_paths:
                cmd = (
                    self.gdrive_bin,
                    "mutate",
                    "upload",
                    _safe_local_arg(p),
                    "--parent",
                    nb_folder_id,
                    "--mime-type",
                    COLAB_NOTEBOOK_MIME_TYPE,
                    "--json",
                )
                planned_cmds.append(cmd)
                planned_items.append(
                    DriveTransferItem(
                        local_path=str(p.resolve()),
                        remote_name=p.name,
                        parent_id=nb_folder_id,
                        file_id=None,
                        action="planned_upload",
                        mime_type=COLAB_NOTEBOOK_MIME_TYPE,
                    )
                )
            return DriveSyncResult(
                action="push-notebooks",
                folder_id=nb_folder_id,
                items=tuple(planned_items),
                commands=tuple(planned_cmds),
                warnings=(),
                dry_run=True,
                ok=True,
            )

        commands_log: list[tuple[str, ...]] = []
        warnings: list[str] = []
        ls_cache: dict[str, list[DriveItem]] = {}
        existing_items = self._list_folder_items(
            nb_folder_id, commands_log=commands_log, max_items=0, cache=ls_cache
        )
        results: list[DriveTransferItem] = []

        for p in nb_paths:
            matches = [
                it
                for it in existing_items
                if not it.trashed and not it.is_folder and it.name == p.name
            ]
            if matches:
                if len(matches) > 1:
                    warnings.append(
                        f"Multiple remote notebooks named '{p.name}' in '{nb_folder_id}'; "
                        f"updating first ID '{matches[0].id}'."
                    )
                existing = matches[0]
                if not update_existing:
                    results.append(
                        DriveTransferItem(
                            local_path=str(p.resolve()),
                            remote_name=p.name,
                            parent_id=nb_folder_id,
                            file_id=existing.id,
                            action="skipped",
                            mime_type=COLAB_NOTEBOOK_MIME_TYPE,
                            colab_url=f"https://colab.research.google.com/drive/{existing.id}",
                        )
                    )
                    continue
                upd_cmd = [
                    self.gdrive_bin,
                    "mutate",
                    "update",
                    existing.id,
                    _safe_local_arg(p),
                    "--mime-type",
                    COLAB_NOTEBOOK_MIME_TYPE,
                    "--json",
                ]
                upd_res = self._exec(upd_cmd, commands_log=commands_log, folder_id=nb_folder_id)
                fid = (
                    _extract_item_id_from_stdout(upd_res.stdout, f"update {p.name}")
                    or existing.id
                )
                results.append(
                    DriveTransferItem(
                        local_path=str(p.resolve()),
                        remote_name=p.name,
                        parent_id=nb_folder_id,
                        file_id=fid,
                        action="updated",
                        mime_type=COLAB_NOTEBOOK_MIME_TYPE,
                        colab_url=f"https://colab.research.google.com/drive/{fid}",
                    )
                )
            else:
                up_cmd = [
                    self.gdrive_bin,
                    "mutate",
                    "upload",
                    _safe_local_arg(p),
                    "--parent",
                    nb_folder_id,
                    "--mime-type",
                    COLAB_NOTEBOOK_MIME_TYPE,
                    "--json",
                ]
                up_res = self._exec(up_cmd, commands_log=commands_log, folder_id=nb_folder_id)
                uploaded_id = _extract_item_id_from_stdout(up_res.stdout, f"upload {p.name}")
                if uploaded_id:
                    existing_items.append(
                        DriveItem(id=uploaded_id, name=p.name, mime_type=COLAB_NOTEBOOK_MIME_TYPE)
                    )
                results.append(
                    DriveTransferItem(
                        local_path=str(p.resolve()),
                        remote_name=p.name,
                        parent_id=nb_folder_id,
                        file_id=uploaded_id,
                        action="uploaded",
                        mime_type=COLAB_NOTEBOOK_MIME_TYPE,
                        colab_url=(
                            f"https://colab.research.google.com/drive/{uploaded_id}"
                            if uploaded_id
                            else None
                        ),
                    )
                )

        return DriveSyncResult(
            action="push-notebooks",
            folder_id=nb_folder_id,
            items=tuple(results),
            commands=tuple(commands_log),
            warnings=tuple(warnings),
            dry_run=False,
            ok=True,
        )


def check_drive_status(
    *,
    folder_id: str = DEFAULT_DRIVE_PROJECT_FOLDER_ID,
    notebooks_folder_id: str = DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID,
    dry_run: bool = False,
    runner: CommandRunner | None = None,
    gdrive_bin: str = "gdrive",
) -> dict[str, Any]:
    client = DriveSyncClient(
        project_folder_id=folder_id,
        notebooks_folder_id=notebooks_folder_id,
        gdrive_bin=gdrive_bin,
        runner=runner,
        dry_run=dry_run,
    )
    return client.status()


def diagnose_oauth_scope(
    *,
    folder_id: str = DEFAULT_DRIVE_PROJECT_FOLDER_ID,
    dry_run: bool = False,
    runner: CommandRunner | None = None,
    gdrive_bin: str = "gdrive",
) -> DriveScopeDiagnosis:
    client = DriveSyncClient(
        project_folder_id=folder_id,
        gdrive_bin=gdrive_bin,
        runner=runner,
        dry_run=dry_run,
    )
    return client.diagnose_oauth_scope()


def ensure_drive_layout(
    *,
    folder_id: str = DEFAULT_DRIVE_PROJECT_FOLDER_ID,
    subdirs: Sequence[str] = DRIVE_PROJECT_SUBDIRS,
    dry_run: bool = False,
    runner: CommandRunner | None = None,
    gdrive_bin: str = "gdrive",
) -> DriveLayoutResult:
    client = DriveSyncClient(
        project_folder_id=folder_id,
        gdrive_bin=gdrive_bin,
        runner=runner,
        dry_run=dry_run,
    )
    return client.ensure_drive_layout(subdirs=subdirs)


def push_to_drive(
    local_path: str | Path,
    *,
    folder_id: str = DEFAULT_DRIVE_PROJECT_FOLDER_ID,
    remote_subdir: str | None = None,
    mime_type: str | None = None,
    update_existing: bool = True,
    recursive: bool = True,
    dry_run: bool = False,
    runner: CommandRunner | None = None,
    gdrive_bin: str = "gdrive",
) -> DriveSyncResult:
    client = DriveSyncClient(
        project_folder_id=folder_id,
        gdrive_bin=gdrive_bin,
        runner=runner,
        dry_run=dry_run,
    )
    return client.push(
        local_path,
        remote_subdir=remote_subdir,
        mime_type=mime_type,
        update_existing=update_existing,
        recursive=recursive,
    )


def pull_from_drive(
    local_dir: str | Path,
    *,
    folder_id: str = DEFAULT_DRIVE_PROJECT_FOLDER_ID,
    file_id: str | None = None,
    remote_subdir: str | None = None,
    local_filename: str | None = None,
    overwrite: bool = False,
    max_files: int = 0,
    allow_heavy_local_pull: bool = False,
    dry_run: bool = False,
    runner: CommandRunner | None = None,
    gdrive_bin: str = "gdrive",
) -> DriveSyncResult:
    client = DriveSyncClient(
        project_folder_id=folder_id,
        gdrive_bin=gdrive_bin,
        runner=runner,
        dry_run=dry_run,
    )
    return client.pull(
        local_dir,
        file_id=file_id,
        remote_subdir=remote_subdir,
        local_filename=local_filename,
        overwrite=overwrite,
        max_files=max_files,
        allow_heavy_local_pull=allow_heavy_local_pull,
    )


def push_notebooks_to_drive(
    notebooks_source: str | Path | Sequence[str | Path],
    *,
    notebooks_folder_id: str = DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID,
    update_existing: bool = True,
    validate_json: bool = True,
    dry_run: bool = False,
    runner: CommandRunner | None = None,
    gdrive_bin: str = "gdrive",
) -> DriveSyncResult:
    client = DriveSyncClient(
        notebooks_folder_id=notebooks_folder_id,
        gdrive_bin=gdrive_bin,
        runner=runner,
        dry_run=dry_run,
    )
    return client.push_notebooks(
        notebooks_source,
        update_existing=update_existing,
        validate_json=validate_json,
    )


def run_drive_sync_action(
    action: str,
    *,
    folder_id: str = DEFAULT_DRIVE_PROJECT_FOLDER_ID,
    notebooks_folder_id: str = DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID,
    local_dir: str | Path | None = None,
    local_path: str | Path | None = None,
    remote_subdir: str | None = None,
    file_id: str | None = None,
    overwrite: bool = False,
    update_existing: bool = True,
    allow_heavy_local_pull: bool = False,
    dry_run: bool = False,
    runner: CommandRunner | None = None,
    gdrive_bin: str = "gdrive",
) -> dict[str, Any]:
    """Unified dispatcher for CLI ``sync-drive`` actions."""
    norm_action = action.strip().lower().replace("_", "-") if isinstance(action, str) else ""
    client = DriveSyncClient(
        project_folder_id=folder_id,
        notebooks_folder_id=notebooks_folder_id,
        gdrive_bin=gdrive_bin,
        runner=runner,
        dry_run=dry_run,
    )
    if norm_action == "status":
        return client.status()
    if norm_action == "diagnose":
        diag = client.diagnose_oauth_scope()
        return {
            "ok": diag.category in {"ok", "dry_run"},
            "dry_run": dry_run,
            "folder_id": client.project_folder_id,
            "diagnosis": diag.to_dict(),
        }
    if norm_action == "ensure-layout":
        return client.ensure_drive_layout().to_dict()
    if norm_action == "push":
        src = local_path if local_path is not None else local_dir
        if src is None:
            raise DriveValidationError("Action 'push' requires local_path or local_dir")
        return client.push(
            src,
            remote_subdir=remote_subdir,
            update_existing=update_existing,
        ).to_dict()
    if norm_action == "pull":
        dst = local_dir if local_dir is not None else local_path
        if dst is None:
            raise DriveValidationError("Action 'pull' requires local_dir")
        return client.pull(
            dst,
            file_id=file_id,
            remote_subdir=remote_subdir,
            overwrite=overwrite,
            allow_heavy_local_pull=allow_heavy_local_pull,
        ).to_dict()
    if norm_action == "push-notebooks":
        src = local_path if local_path is not None else local_dir
        if src is None:
            raise DriveValidationError(
                "Action 'push-notebooks' requires local_dir or local_path pointing to notebooks"
            )
        return client.push_notebooks(
            src,
            notebooks_folder_id=notebooks_folder_id,
            update_existing=update_existing,
        ).to_dict()
    raise DriveValidationError(
        f"Unsupported sync-drive action {action!r}. Expected one of: "
        "status, diagnose, ensure-layout, push, pull, push-notebooks."
    )
