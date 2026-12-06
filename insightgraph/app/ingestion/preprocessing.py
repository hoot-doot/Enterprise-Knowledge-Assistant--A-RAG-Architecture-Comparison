"""Text normalization, timestamp formatting, and document extraction helpers."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


_MULTI_SPACE_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Normalize Unicode encoding and excessive whitespace while preserving paragraphs."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFC", str(text))
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def normalize_timestamp(value: Any) -> Optional[str]:
    """Convert dates, ISO strings, or Unix timestamps to normalized ISO string."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    # Unix epoch seconds (e.g. Slack thread_ts like '1718326400' or '1718326400.000100')
    if re.fullmatch(r"\d{9,11}(\.\d+)?", raw):
        try:
            ts = float(raw)
            return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except (ValueError, OverflowError, OSError):
            return raw
    return raw


def _stringify_value(value: Any) -> str:
    """Convert nested JSON field value to readable plain text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = [_stringify_value(item) for item in value]
        return "\n".join(p for p in parts if p)
    if isinstance(value, dict):
        parts = [f"{k}: {_stringify_value(v)}" for k, v in value.items() if v is not None]
        return "\n".join(parts)
    return str(value)


def extract_title_and_content(raw_doc: Dict[str, Any], fallback_title: str = "") -> Tuple[str, str]:
    """Extract title and readable text from a Redwood JSON document using field labels or fallback."""
    title_field = raw_doc.get("title_field_name")
    if isinstance(title_field, str) and title_field in raw_doc and raw_doc[title_field]:
        title = normalize_text(str(raw_doc[title_field]))
    else:
        title = ""
        for candidate in ("title", "subject", "summary", "company_name", "channel", "key", "name"):
            val = raw_doc.get(candidate)
            if val:
                title = normalize_text(str(val))
                break
        if not title:
            title = normalize_text(fallback_title) or "Untitled Document"

    content_fields = raw_doc.get("content_field_names")
    content_parts: List[str] = []

    if isinstance(content_fields, list) and content_fields:
        for field_name in content_fields:
            if field_name in raw_doc and raw_doc[field_name] is not None:
                text_val = normalize_text(_stringify_value(raw_doc[field_name]))
                if text_val:
                    if len(content_fields) == 1:
                        content_parts.append(text_val)
                    else:
                        content_parts.append(f"## {field_name}\n{text_val}")
    else:
        for candidate in (
            "doc_body",
            "body",
            "messages",
            "transcript",
            "description",
            "summary",
            "investigation",
            "resolution",
            "notes",
            "use_case_summary",
            "comments",
        ):
            val = raw_doc.get(candidate)
            if val:
                text_val = normalize_text(_stringify_value(val))
                if text_val:
                    content_parts.append(f"## {candidate}\n{text_val}")

    content = normalize_text("\n\n".join(content_parts))
    return title, content


def extract_timestamps(raw_doc: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """Extract created_at and updated_at across heterogeneous Redwood schemas."""
    created_at = None
    for key in ("created_at", "recorded_at", "first_email_at", "first_message_ts", "thread_ts"):
        if raw_doc.get(key) is not None:
            created_at = normalize_timestamp(raw_doc.get(key))
            if created_at:
                break

    updated_at = None
    for key in (
        "updated_at",
        "last_updated",
        "last_modified",
        "last_email_at",
        "last_activity_at",
        "last_message_ts",
    ):
        if raw_doc.get(key) is not None:
            updated_at = normalize_timestamp(raw_doc.get(key))
            if updated_at:
                break

    return created_at, updated_at


def extract_doc_type(raw_doc: Dict[str, Any], source_system: str) -> Optional[str]:
    """Identify the document sub-type if available, else fall back to source_system."""
    for key in ("issue_type", "doc_type", "thread_type", "call_type"):
        val = raw_doc.get(key)
        if val:
            return str(val).strip()
    if raw_doc.get("pr_number"):
        return "pull_request"
    if raw_doc.get("company_id"):
        return "crm_company"
    if source_system == "slack":
        return "slack_thread"
    if source_system == "confluence":
        return "wiki_page"
    return source_system


_EXCLUDED_METADATA_FIELDS = {
    "body",
    "doc_body",
    "messages",
    "transcript",
    "description",
    "investigation",
    "resolution",
    "review_comments",
    "content_field_names",
    "title_field_name",
    "dataset_doc_uuid",
    "_file_format_version",
}


def extract_metadata(raw_doc: Dict[str, Any]) -> Dict[str, Any]:
    """Preserve structured metadata fields without duplicating large narrative bodies."""
    meta: Dict[str, Any] = {}
    for key, val in raw_doc.items():
        if key in _EXCLUDED_METADATA_FIELDS or val is None:
            continue
        if isinstance(val, str) and len(val) > 500:
            meta[key] = val[:500]
        else:
            meta[key] = val
    return meta
