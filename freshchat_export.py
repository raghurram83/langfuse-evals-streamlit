import csv
import html
import json
import re
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import random
import requests
import streamlit as st
import zipfile

from freshchat_audit_transform import build_audit_export, write_audit_export

EXPORT_DIR = Path(__file__).resolve().parent / "Freshchat Export"
CONFIG_PATH = EXPORT_DIR / "config.json"

DEFAULT_CONFIG = {
    "reports_base_url": "https://api.freshchat.com/v2",
    "access_token": "",
    "start_date": "",
    "end_date": "",
    "max_conversations": 1000,
    "request_interval": 60,
}
MAX_EXPORT_RANGE_DAYS = 30
DEFAULT_EXPORT_RANGE_DAYS = MAX_EXPORT_RANGE_DAYS


def utc_today() -> date:
    return datetime.now(timezone.utc).date()


def default_date_range(end_date: Optional[date] = None, range_days: int = DEFAULT_EXPORT_RANGE_DAYS) -> Tuple[date, date]:
    resolved_end = end_date or utc_today()
    bounded_days = max(1, min(int(range_days), MAX_EXPORT_RANGE_DAYS))
    resolved_start = resolved_end - timedelta(days=bounded_days - 1)
    return resolved_start, resolved_end


def parse_config_date(value: Any) -> Optional[date]:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str) and value:
        try:
            return date.fromisoformat(value)
        except ValueError:
            return None
    return None


def load_config() -> dict:
    if not CONFIG_PATH.exists():
        start_date, end_date = default_date_range()
        config = DEFAULT_CONFIG.copy()
        config["start_date"] = start_date.isoformat()
        config["end_date"] = end_date.isoformat()
        return config
    try:
        with CONFIG_PATH.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (json.JSONDecodeError, OSError):
        start_date, end_date = default_date_range()
        config = DEFAULT_CONFIG.copy()
        config["start_date"] = start_date.isoformat()
        config["end_date"] = end_date.isoformat()
        return config
    config = DEFAULT_CONFIG.copy()
    config.update({k: data.get(k, v) for k, v in DEFAULT_CONFIG.items()})
    start_date = parse_config_date(config.get("start_date"))
    end_date = parse_config_date(config.get("end_date"))
    if not end_date:
        end_date = utc_today()
    if not start_date:
        legacy_days_back = data.get("days_back", DEFAULT_EXPORT_RANGE_DAYS)
        try:
            range_days = int(legacy_days_back)
        except (TypeError, ValueError):
            range_days = DEFAULT_EXPORT_RANGE_DAYS
        start_date, end_date = default_date_range(end_date=end_date, range_days=range_days)
    config["start_date"] = start_date.isoformat()
    config["end_date"] = end_date.isoformat()
    return config


def save_config(config: dict) -> None:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    with CONFIG_PATH.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, sort_keys=True)


def init_session_state(config: dict) -> None:
    for key, value in config.items():
        if key not in st.session_state:
            if key in {"start_date", "end_date"}:
                st.session_state[key] = parse_config_date(value)
            else:
                st.session_state[key] = value


def config_from_state() -> dict:
    config: dict = {}
    for key, default_value in DEFAULT_CONFIG.items():
        value = st.session_state.get(key, default_value)
        if key in {"start_date", "end_date"}:
            parsed = parse_config_date(value)
            config[key] = parsed.isoformat() if parsed else ""
        else:
            config[key] = value
    return config


def persist_config() -> None:
    save_config(config_from_state())


def to_iso_z(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def resolve_export_range(config: dict) -> Tuple[date, date, datetime, datetime]:
    today = utc_today()
    start_date = parse_config_date(config.get("start_date"))
    end_date = parse_config_date(config.get("end_date"))
    if not start_date or not end_date:
        raise ValueError("Start date and end date are required.")
    if end_date > today:
        raise ValueError("End date cannot be in the future.")
    if start_date > end_date:
        raise ValueError("Start date must be on or before end date.")

    range_days = (end_date - start_date).days + 1
    if range_days > MAX_EXPORT_RANGE_DAYS:
        raise ValueError(f"Date range cannot exceed {MAX_EXPORT_RANGE_DAYS} days.")

    start_dt = datetime(start_date.year, start_date.month, start_date.day, tzinfo=timezone.utc)
    if end_date == today:
        end_dt = datetime.now(timezone.utc)
    else:
        next_day = end_date + timedelta(days=1)
        end_dt = datetime(next_day.year, next_day.month, next_day.day, tzinfo=timezone.utc)

    if start_dt >= end_dt:
        raise ValueError("Selected date range does not include any exportable time.")
    return start_date, end_date, start_dt, end_dt


def iter_windows(start_dt: datetime, end_dt: datetime) -> List[Tuple[datetime, datetime]]:
    windows: List[Tuple[datetime, datetime]] = []
    cursor = start_dt
    while cursor < end_dt:
        next_dt = min(cursor + timedelta(hours=24), end_dt)
        windows.append((cursor, next_dt))
        cursor = next_dt
    return windows


def build_headers(token: str) -> dict:
    return {
        "accept": "application/json",
        "Authorization": f"Bearer {token}",
    }


def request_with_backoff(
    method: str,
    url: str,
    *,
    max_retries: int = 5,
    backoff_base: float = 1.0,
    max_backoff: float = 30.0,
    **kwargs,
) -> requests.Response:
    """Send an HTTP request and retry on rate limits/server errors with exponential backoff."""
    attempt = 0
    while True:
        response = requests.request(method, url, **kwargs)
        status = response.status_code
        if status == 429 or 500 <= status < 600:
            if attempt >= max_retries:
                response.raise_for_status()
            response.close()
            delay = min(backoff_base * (2 ** attempt) + random.random() * 0.5, max_backoff)
            time.sleep(delay)
            attempt += 1
            continue
        response.raise_for_status()
        return response


def post_report(base_url: str, token: str, start_dt: datetime, end_dt: datetime) -> dict:
    url = f"{base_url.rstrip('/')}/reports/raw"
    payload = {
        "start": to_iso_z(start_dt),
        "end": to_iso_z(end_dt),
        "event": "Chat-Transcript",
        "format": "csv",
    }
    headers = build_headers(token)
    headers["Content-Type"] = "application/json"
    response = request_with_backoff(
        "post", url, json=payload, headers=headers, timeout=30
    )
    return response.json()


def get_report(base_url: str, token: str, report_id: str) -> dict:
    url = f"{base_url.rstrip('/')}/reports/raw/{report_id}"
    response = request_with_backoff(
        "get", url, headers=build_headers(token), timeout=30
    )
    return response.json()


def wait_for_report(
    base_url: str,
    token: str,
    report_id: str,
    max_attempts: int = 40,
    interval_seconds: int = 5,
) -> dict:
    for _ in range(max_attempts):
        report = get_report(base_url, token, report_id)
        status = (report.get("status") or "").upper()
        if status == "COMPLETED":
            return report
        if status == "FAILED":
            raise RuntimeError(f"Report {report_id} failed.")
        time.sleep(interval_seconds)
    raise TimeoutError(f"Report {report_id} did not complete in time.")


def download_file(url: str, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    response = request_with_backoff("get", url, stream=True, timeout=60)
    try:
        with dest_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    handle.write(chunk)
    finally:
        response.close()


def normalize_name(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def find_conversation_key(fieldnames: list) -> Optional[str]:
    if not fieldnames:
        return None
    normalized_map = {normalize_name(name): name for name in fieldnames}
    for candidate in ("conversationid", "conversation_id", "conversation id"):
        norm = normalize_name(candidate)
        if norm in normalized_map:
            return normalized_map[norm]
    for norm_name, original in normalized_map.items():
        if "conversation" in norm_name and "id" in norm_name:
            return original
    return None


def decode_bytes_auto(data: bytes) -> Tuple[str, str]:
    encodings = [
        "utf-8",
        "utf-8-sig",
        "utf-16",
        "utf-16-le",
        "utf-16-be",
        "latin-1",
    ]
    for encoding in encodings:
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("unknown", data, 0, 1, "Unable to decode CSV bytes")


def unwrap_zip(data: bytes) -> bytes:
    while data.startswith(b"PK\x03\x04") and zipfile.is_zipfile(BytesIO(data)):
        with zipfile.ZipFile(BytesIO(data)) as zf:
            entries = zf.namelist()
            if not entries:
                break
            with zf.open(entries[0]) as handle:
                data = handle.read()
    return data


def sanitize_csv_text(text: str) -> str:
    lines = text.splitlines()
    if lines and lines[0].strip().startswith("sep="):
        return "\n".join(lines[1:])
    return text


def read_csv_rows_from_bytes(data: bytes) -> Tuple[List[dict], List[str]]:
    data = unwrap_zip(data)
    text, _ = decode_bytes_auto(data)
    text = sanitize_csv_text(text)
    reader = csv.DictReader(StringIO(text, newline=""))
    return list(reader), reader.fieldnames or []


def append_filtered_csv(
    source_path: Path,
    dest_path: Path,
    included_ids: Set[str],
    max_conversations: int,
) -> Tuple[int, int, str]:
    rows_written = 0
    rows_skipped = 0
    data = unwrap_zip(source_path.read_bytes())
    text, encoding_used = decode_bytes_auto(data)
    text = sanitize_csv_text(text)
    reader = csv.DictReader(StringIO(text, newline=""))
    if not reader.fieldnames:
        return rows_written, rows_skipped, encoding_used
    conv_key = find_conversation_key(reader.fieldnames)
    if not conv_key:
        raise ValueError(
            f"conversation_id column not found in report (fields: {reader.fieldnames})"
        )
    dest_exists = dest_path.exists()
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with dest_path.open("a", encoding="utf-8", newline="") as out_handle:
        writer = csv.DictWriter(out_handle, fieldnames=reader.fieldnames)
        if not dest_exists:
            writer.writeheader()
        for row in reader:
            conv_id = (row.get(conv_key) or "").strip()
            if not conv_id:
                rows_skipped += 1
                continue
            if conv_id in included_ids:
                writer.writerow(row)
                rows_written += 1
                continue
            if len(included_ids) < max_conversations:
                included_ids.add(conv_id)
                writer.writerow(row)
                rows_written += 1
            else:
                rows_skipped += 1
    return rows_written, rows_skipped, encoding_used


def run_export(config: dict) -> dict:
    token = config["access_token"].strip()
    if not token:
        raise ValueError("Access token is required.")
    base_url = config["reports_base_url"].strip()
    if not base_url:
        raise ValueError("Reports API base URL is required.")

    start_date, end_date, start_dt, end_dt = resolve_export_range(config)
    max_conversations = min(int(config["max_conversations"]), 1000)
    windows = iter_windows(start_dt, end_dt)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = EXPORT_DIR / f"run_{timestamp}"
    raw_dir = run_dir / "raw"
    output_path = run_dir / "chat_transcripts_filtered.csv"
    summary_path = run_dir / "summary.json"

    included_ids: Set[str] = set()
    interval = float(config.get("request_interval", DEFAULT_CONFIG["request_interval"]))
    totals = {
        "windows": len(windows),
        "reports_requested": 0,
        "reports_completed": 0,
        "files_downloaded": 0,
        "rows_written": 0,
        "rows_skipped": 0,
        "unique_conversations": 0,
        "output_path": str(output_path),
        "request_interval": interval,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "range_days": (end_date - start_date).days + 1,
        "start_utc": to_iso_z(start_dt),
        "end_utc": to_iso_z(end_dt),
    }
    encodings_used: Set[str] = set()

    progress = st.progress(0)
    status = st.empty()
    last_request_time: Optional[float] = None

    for index, (window_start, window_end) in enumerate(windows, start=1):
        if last_request_time is not None:
            elapsed = time.monotonic() - last_request_time
            if elapsed < interval:
                wait = interval - elapsed
                status.write(
                    f"Waiting {wait:.1f}s to respect {int(interval)}s interval between requests."
                )
                time.sleep(wait)
        start_request_time = time.monotonic()
        status.write(
            f"Requesting report {index}/{len(windows)} "
            f"for {to_iso_z(window_start)} to {to_iso_z(window_end)}"
        )
        report = post_report(base_url, token, window_start, window_end)
        report_id = report.get("id")
        if not report_id:
            raise RuntimeError("Report request did not return an id.")
        totals["reports_requested"] += 1

        last_request_time = start_request_time

        report_data = wait_for_report(base_url, token, report_id)
        totals["reports_completed"] += 1

        links = report_data.get("links", [])
        completed_links = [
            link for link in links if (link.get("status") or "").upper() == "COMPLETED"
        ]
        if not completed_links:
            status.write(f"No completed links found for report {report_id}.")
            continue

        for link_index, link_data in enumerate(completed_links, start=1):
            link_obj = link_data.get("link") or {}
            href = link_obj.get("href")
            if not href:
                status.write(f"Missing download link for report {report_id}.")
                continue
            filename = (
                f"chat_transcript_{index:03d}_{link_index:02d}_"
                f"{window_start.strftime('%Y%m%dT%H%M%S')}_"
                f"{window_end.strftime('%Y%m%dT%H%M%S')}.csv"
            )
            raw_path = raw_dir / filename
            status.write(f"Downloading {filename} ...")
            download_file(href, raw_path)
            totals["files_downloaded"] += 1

            written, skipped, encoding_used = append_filtered_csv(
                raw_path, output_path, included_ids, max_conversations
            )
            totals["rows_written"] += written
            totals["rows_skipped"] += skipped
            totals["unique_conversations"] = len(included_ids)
            encodings_used.add(encoding_used)

        progress.progress(index / len(windows))

    totals["encodings"] = sorted(encodings_used)
    run_dir.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(totals, handle, indent=2, sort_keys=True)

    progress.progress(1.0)
    status.write("Export complete.")
    totals["summary_path"] = str(summary_path)
    totals["run_dir"] = str(run_dir)
    return totals


def list_run_dirs() -> List[Path]:
    if not EXPORT_DIR.exists():
        return []
    return sorted(
        [entry for entry in EXPORT_DIR.iterdir() if entry.is_dir() and entry.name.startswith("run_")]
    )


def list_raw_csv_files(run_dir: Path) -> List[Path]:
    raw_dir = run_dir / "raw"
    if not raw_dir.exists():
        return []
    return sorted(p for p in raw_dir.iterdir() if p.is_file())


def read_csv_rows(path: Path) -> Tuple[List[dict], List[str]]:
    return read_csv_rows_from_bytes(path.read_bytes())


def extract_message_text(row: dict) -> str:
    candidates = [
        "message",
        "message_text",
        "message_parts",
        "body",
        "text",
        "content",
    ]
    for candidate in candidates:
        value = row.get(candidate)
        if value:
            return value
    return json.dumps(row, ensure_ascii=False)


def list_filtered_csv_paths() -> List[Path]:
    results = []
    for run_dir in list_run_dirs():
        candidate = run_dir / "chat_transcripts_filtered.csv"
        if candidate.exists():
            results.append(candidate)
    return results


def build_audit_jsonl_bytes(payload: dict) -> bytes:
    lines = [json.dumps(conversation, ensure_ascii=False) for conversation in payload.get("conversations") or []]
    if lines:
        return ("\n".join(lines) + "\n").encode("utf-8")
    return b""


def convert_run_to_audit_bundle(run_dir: Path) -> Optional[dict]:
    csv_path = run_dir / "chat_transcripts_filtered.csv"
    if not csv_path.exists():
        return None
    rows, _ = read_csv_rows(csv_path)
    if not rows:
        return None

    audit_json_path = run_dir / "audit_ready_conversations.json"
    audit_jsonl_path = run_dir / "audit_ready_conversations.jsonl"
    payload = write_audit_export(
        rows,
        dest_json_path=audit_json_path,
        dest_jsonl_path=audit_jsonl_path,
        source_name=csv_path.name,
        source_run=run_dir.name,
    )
    return {
        "json_path": audit_json_path,
        "jsonl_path": audit_jsonl_path,
        "summary": payload.get("summary") or {},
    }


def convert_run_to_json(run_dir: Path) -> Optional[Path]:
    raw_files = list_raw_csv_files(run_dir)
    if not raw_files:
        return None
    conversations: dict = {}
    conv_key: Optional[str] = None
    for raw_path in raw_files:
        rows, fieldnames = read_csv_rows(raw_path)
        if not fieldnames:
            continue
        file_conv_key = find_conversation_key(fieldnames)
        if not conv_key and file_conv_key:
            conv_key = file_conv_key
        if not conv_key:
            conv_key = file_conv_key
        if not conv_key:
            continue
        for row in rows:
            conv_id = (row.get(conv_key) or "").strip()
            if not conv_id:
                continue
            entry = conversations.setdefault(
                conv_id,
                {
                    "actor_first_name": None,
                    "start_timestamp": None,
                    "transcript_user": [],
                    "transcript_agent": [],
                },
            )
            actor_type_lower = (row.get("actor_type") or "").lower()
            if "agent" in actor_type_lower:
                entry["actor_first_name"] = (
                    row.get("actor_first_name")
                    or row.get("actor_name")
                    or entry["actor_first_name"]
                )
            timestamp = (
                row.get("created_time")
                or row.get("created_at")
                or row.get("timestamp")
                or row.get("start_time")
            )
            if timestamp:
                if not entry["start_timestamp"] or timestamp < entry["start_timestamp"]:
                    entry["start_timestamp"] = timestamp
            message = extract_message_text(row)
            actor_type = (row.get("actor_type") or "").lower()
            if "agent" in actor_type:
                entry["transcript_agent"].append(message)
            elif "user" in actor_type:
                entry["transcript_user"].append(message)
            else:
                entry["transcript_agent"].append(message)
    if not conversations:
        return None
    results = []
    for conv_id, entry in conversations.items():
        results.append(
            {
                "Conversation_id": conv_id,
                "Actor first name": entry["actor_first_name"] or "",
                "start timestamp": entry["start_timestamp"] or "",
                "transcript": {
                    "user": "\n".join(entry["transcript_user"]),
                    "Agnt": "\n".join(entry["transcript_agent"]),
                },
            }
        )
    payload = {
        "run": run_dir.name,
        "generated_at": to_iso_z(datetime.now(timezone.utc)),
        "conversations": results,
    }
    dest = run_dir / "conversations.json"
    with dest.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return dest


def list_conversation_json_paths() -> List[Path]:
    results = []
    for run_dir in list_run_dirs():
        candidate = run_dir / "conversations.json"
        if candidate.exists():
            results.append(candidate)
    return results


@st.cache_data
def load_conversations_from_path(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data.get("conversations") or data.get("data") or []


@st.cache_data
def load_conversations_from_bytes(data: bytes) -> List[dict]:
    data = json.loads(data.decode("utf-8"))
    return data.get("conversations") or data.get("data") or []


@st.cache_data
def load_csv_rows_from_path(path: Path) -> List[dict]:
    rows, _ = read_csv_rows(path)
    return rows


@st.cache_data
def load_csv_rows_from_bytes(data: bytes) -> List[dict]:
    rows, _ = read_csv_rows_from_bytes(data)
    return rows


def split_messages(block: str) -> List[str]:
    return [line.strip() for line in block.splitlines() if line.strip()]


HTML_BREAK_RE = re.compile(r"(?i)<br\s*/?>")
HTML_PARAGRAPH_RE = re.compile(r"(?i)</p\s*>")
HTML_TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"[ \t]+")
BLANK_LINES_RE = re.compile(r"\n{3,}")


def clean_text(value: str) -> str:
    if not value:
        return ""
    value = html.unescape(value)
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = HTML_BREAK_RE.sub("\n", value)
    value = HTML_PARAGRAPH_RE.sub("\n\n", value)
    value = HTML_TAG_RE.sub("", value)
    value = value.replace("\xa0", " ")
    value = "\n".join(WHITESPACE_RE.sub(" ", line).strip() for line in value.splitlines())
    value = BLANK_LINES_RE.sub("\n\n", value)
    return value.strip()


def parse_timestamp(value: str) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def format_timestamp(value: str) -> str:
    timestamp = parse_timestamp(value)
    if not timestamp:
        return value or "Unknown"
    return timestamp.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def parse_message_parts(raw_value: str) -> List[dict]:
    if not raw_value:
        return []
    try:
        parsed = json.loads(raw_value)
    except json.JSONDecodeError:
        text = clean_text(raw_value)
        return [{"text": {"content": text}}] if text else []
    if isinstance(parsed, list):
        return [part for part in parsed if isinstance(part, dict)]
    if isinstance(parsed, dict):
        return [parsed]
    text = clean_text(str(parsed))
    return [{"text": {"content": text}}] if text else []


def actor_display_name(row: dict) -> str:
    first_name = clean_text(row.get("actor_first_name") or "")
    last_name = clean_text(row.get("actor_last_name") or "")
    name = " ".join(part for part in [first_name, last_name] if part).strip()
    if name:
        return name
    actor_type = (row.get("actor_type") or "").lower()
    if actor_type == "user":
        return clean_text(row.get("actor_phone") or "") or "Customer"
    if actor_type == "agent":
        return clean_text(row.get("actor_email") or "") or "Agent"
    if actor_type == "system":
        return clean_text(row.get("actor_sub_entity") or "") or "System"
    return "Unknown"


def parse_structured_text(content: str) -> Tuple[str, List[dict]]:
    cleaned = clean_text(content)
    if not cleaned:
        return "", []
    if "action.url:" not in cleaned and "action.text:" not in cleaned and not cleaned.startswith("text:"):
        return cleaned, []

    body_lines: List[str] = []
    actions: List[dict] = []
    pending_action: Dict[str, str] = {}
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            body_lines.append("")
            continue
        if line.startswith("text:"):
            body_lines.append(line.split(":", 1)[1].strip())
            continue
        if line.startswith("mediaUrl:"):
            body_lines.append(f"Media: {line.split(':', 1)[1].strip()}")
            continue
        if line.startswith("type:") or line.startswith("action.type:"):
            continue
        if line.startswith("action.text:"):
            pending_action["label"] = line.split(":", 1)[1].strip()
            continue
        if line.startswith("action.url:"):
            pending_action["url"] = line.split(":", 1)[1].strip()
            if pending_action.get("label") or pending_action.get("url"):
                actions.append(
                    {
                        "label": pending_action.get("label") or "Open link",
                        "url": pending_action.get("url") or "",
                    }
                )
            pending_action = {}
            continue
        body_lines.append(line)
    body = "\n".join(body_lines).strip()
    body = BLANK_LINES_RE.sub("\n\n", body)
    return body, [item for item in actions if item.get("url")]


def message_preview(row: dict) -> str:
    for part in parse_message_parts(row.get("message_parts") or ""):
        if "text" in part:
            content, _ = parse_structured_text((part.get("text") or {}).get("content") or "")
            if content:
                first_line = next((line for line in content.splitlines() if line.strip()), "")
                if first_line:
                    return first_line[:120]
        if "image" in part:
            return "Image"
        if "file" in part:
            file_data = part.get("file") or {}
            return file_data.get("name") or "File attachment"
        if "url_button" in part:
            button = part.get("url_button") or {}
            return button.get("label") or "Link"
    detail = clean_text(row.get("detailed_message_type") or "")
    return detail or clean_text(row.get("message_type") or "") or "No preview"


def format_bytes(size: Any) -> str:
    try:
        value = float(size)
    except (TypeError, ValueError):
        return ""
    units = ["B", "KB", "MB", "GB", "TB"]
    unit_index = 0
    while value >= 1024 and unit_index < len(units) - 1:
        value /= 1024
        unit_index += 1
    if unit_index == 0:
        return f"{int(value)} {units[unit_index]}"
    return f"{value:.1f} {units[unit_index]}"


def build_csv_conversations(rows: List[dict]) -> List[dict]:
    grouped: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        conversation_id = (row.get("conversation_id") or "").strip()
        if conversation_id:
            grouped[conversation_id].append(row)

    conversations: List[dict] = []
    for conversation_id, conv_rows in grouped.items():
        ordered_rows = sorted(
            conv_rows,
            key=lambda row: (
                row.get("created_time") or "",
                row.get("message_id") or "",
            ),
        )
        user_names: Counter = Counter()
        user_phones: Counter = Counter()
        user_ids: Counter = Counter()
        agent_names: Counter = Counter()
        agent_emails: Counter = Counter()
        channels: Counter = Counter()
        sources: Counter = Counter()

        started_at = ""
        last_at = ""
        conversation_url = ""

        for row in ordered_rows:
            created_time = row.get("created_time") or ""
            if created_time and (not started_at or created_time < started_at):
                started_at = created_time
            if created_time and created_time >= last_at:
                last_at = created_time
            if row.get("conversation_url") and not conversation_url:
                conversation_url = row["conversation_url"]

            actor_type = (row.get("actor_type") or "").lower()
            actor_name = actor_display_name(row)
            if actor_type == "user":
                if actor_name and actor_name != "Customer":
                    user_names[actor_name] += 1
                if row.get("actor_phone"):
                    user_phones[clean_text(row["actor_phone"])] += 1
                if row.get("customer_id"):
                    user_ids[clean_text(row["customer_id"])] += 1
            elif actor_type == "agent":
                if actor_name and actor_name != "Agent":
                    agent_names[actor_name] += 1
                if row.get("actor_email"):
                    agent_emails[clean_text(row["actor_email"])] += 1

            if row.get("channel_name"):
                channels[clean_text(row["channel_name"])] += 1
            if row.get("message_source"):
                sources[clean_text(row["message_source"])] += 1

        counts_by_actor = Counter((row.get("actor_type") or "unknown").lower() for row in ordered_rows)
        counts_by_message_type = Counter((row.get("message_type") or "unknown").lower() for row in ordered_rows)

        business_name = user_names.most_common(1)[0][0] if user_names else "Unknown business"
        customer_phone = user_phones.most_common(1)[0][0] if user_phones else ""
        customer_id = user_ids.most_common(1)[0][0] if user_ids else ""
        preview = ""
        for row in reversed(ordered_rows):
            preview = message_preview(row)
            if preview:
                break

        search_blob = " ".join(
            [
                conversation_id,
                business_name,
                customer_phone,
                customer_id,
                " ".join(sorted(agent_names)),
                " ".join(sorted(channels)),
                preview,
            ]
        ).lower()

        conversations.append(
            {
                "conversation_id": conversation_id,
                "conversation_url": conversation_url,
                "business_name": business_name,
                "customer_phone": customer_phone,
                "customer_id": customer_id,
                "agent_names": sorted(agent_names),
                "agent_emails": sorted(agent_emails),
                "channels": sorted(channels),
                "sources": sorted(sources),
                "started_at": started_at,
                "last_at": last_at,
                "message_count": len(ordered_rows),
                "user_count": counts_by_actor.get("user", 0),
                "agent_count": counts_by_actor.get("agent", 0),
                "system_count": counts_by_actor.get("system", 0),
                "private_note_count": counts_by_message_type.get("private", 0),
                "preview": preview,
                "search_blob": search_blob,
                "rows": ordered_rows,
            }
        )

    conversations.sort(
        key=lambda conv: (
            conv.get("last_at") or "",
            conv.get("conversation_id") or "",
        ),
        reverse=True,
    )
    return conversations


def conversation_option_label(conv: dict) -> str:
    phone = conv.get("customer_phone") or "No phone"
    channel = ", ".join(conv.get("channels") or []) or "No channel"
    timestamp = format_timestamp(conv.get("last_at") or "")
    preview = conv.get("preview") or "No preview"
    preview = preview.replace("\n", " ")[:70]
    return (
        f"{conv.get('business_name') or 'Unknown business'}"
        f" | {phone}"
        f" | {conv.get('message_count', 0)} msgs"
        f" | {channel}"
        f" | {timestamp}"
        f" | {preview}"
    )


def render_message_parts(parts: List[dict], show_media_previews: bool) -> None:
    if not parts:
        st.write("_No message content_")
        return

    for part in parts:
        if "text" in part:
            body, actions = parse_structured_text((part.get("text") or {}).get("content") or "")
            if body:
                st.markdown(body)
            for action in actions:
                st.markdown(f"[{action['label']}]({action['url']})")
            continue

        if "image" in part:
            image_data = part.get("image") or {}
            image_url = image_data.get("url") or ""
            if show_media_previews and image_url:
                st.image(image_url, use_container_width=True)
            if image_url:
                st.markdown(f"[Open image]({image_url})")
            continue

        if "file" in part:
            file_data = part.get("file") or {}
            file_name = clean_text(file_data.get("name") or "Attachment")
            file_url = file_data.get("url") or ""
            content_type = clean_text(file_data.get("content_type") or "")
            file_size = format_bytes(file_data.get("file_size_in_bytes"))
            meta = " • ".join(item for item in [content_type, file_size] if item)
            st.markdown(f"**{file_name}**")
            if meta:
                st.caption(meta)
            if file_url:
                st.markdown(f"[Open file]({file_url})")
            continue

        if "url_button" in part:
            button = part.get("url_button") or {}
            label = clean_text(button.get("label") or "Open link")
            url = button.get("url") or ""
            if url:
                st.markdown(f"[{label}]({url})")
            continue

        st.code(json.dumps(part, ensure_ascii=False, indent=2), language="json")


def render_csv_timeline(conversation: dict, show_system_messages: bool, show_private_notes: bool, show_media_previews: bool) -> None:
    for row in conversation.get("rows") or []:
        actor_type = (row.get("actor_type") or "").lower()
        message_type = (row.get("message_type") or "").lower()

        if actor_type == "system" and not show_system_messages:
            continue
        if message_type == "private" and not show_private_notes:
            continue

        actor_name = actor_display_name(row)
        metadata = [
            actor_name,
            format_timestamp(row.get("created_time") or ""),
            clean_text(row.get("detailed_message_type") or ""),
            clean_text(row.get("message_source") or ""),
        ]
        if actor_type == "user" and row.get("actor_phone"):
            metadata.append(clean_text(row["actor_phone"]))
        if actor_type == "agent" and row.get("actor_email"):
            metadata.append(clean_text(row["actor_email"]))
        metadata_line = " • ".join(item for item in metadata if item)

        parts = parse_message_parts(row.get("message_parts") or "")
        if actor_type == "user":
            with st.chat_message("user"):
                st.caption(metadata_line)
                render_message_parts(parts, show_media_previews)
        elif actor_type == "agent":
            with st.chat_message("assistant"):
                st.caption(metadata_line)
                render_message_parts(parts, show_media_previews)
        else:
            with st.container(border=True):
                st.caption(metadata_line or "System message")
                render_message_parts(parts, show_media_previews)


def render_csv_viewer(rows: List[dict]) -> None:
    conversations = build_csv_conversations(rows)
    if not conversations:
        st.info("No conversation rows found in this CSV.")
        return

    all_channels = sorted({channel for conv in conversations for channel in conv.get("channels") or []})
    total_messages = sum(conv.get("message_count", 0) for conv in conversations)

    summary_cols = st.columns(4)
    summary_cols[0].metric("Conversations", len(conversations))
    summary_cols[1].metric("Messages", total_messages)
    summary_cols[2].metric("Channels", len(all_channels))
    summary_cols[3].metric(
        "With Agents",
        sum(1 for conv in conversations if conv.get("agent_count")),
    )

    left_col, right_col = st.columns([1.05, 2.2], gap="large")

    with left_col:
        search_query = st.text_input(
            "Search conversations",
            placeholder="Business name, phone, agent, conversation id",
            key="freshchat_csv_search",
        ).strip().lower()
        selected_channels = st.multiselect(
            "Channel filter",
            all_channels,
            key="freshchat_csv_channels",
        )
        sort_by = st.selectbox(
            "Sort by",
            ["Latest activity", "Oldest activity", "Most messages", "Business name"],
            key="freshchat_csv_sort",
        )
        show_system_messages = st.checkbox(
            "Show system messages",
            value=True,
            key="freshchat_csv_show_system",
        )
        show_private_notes = st.checkbox(
            "Show private notes",
            value=True,
            key="freshchat_csv_show_private",
        )
        show_media_previews = st.checkbox(
            "Show media previews",
            value=False,
            key="freshchat_csv_show_media",
        )

        filtered = conversations
        if search_query:
            filtered = [conv for conv in filtered if search_query in conv.get("search_blob", "")]
        if selected_channels:
            selected_set = set(selected_channels)
            filtered = [
                conv for conv in filtered if selected_set.intersection(conv.get("channels") or [])
            ]

        if sort_by == "Latest activity":
            filtered.sort(key=lambda conv: conv.get("last_at") or "", reverse=True)
        elif sort_by == "Oldest activity":
            filtered.sort(key=lambda conv: conv.get("started_at") or "")
        elif sort_by == "Most messages":
            filtered.sort(key=lambda conv: conv.get("message_count") or 0, reverse=True)
        else:
            filtered.sort(key=lambda conv: (conv.get("business_name") or "").lower())

        st.caption(f"{len(filtered)} conversations match the current filters.")
        if not filtered:
            st.info("No conversations match the current filters.")
            return

        selection = st.selectbox(
            "Conversation",
            filtered,
            format_func=conversation_option_label,
            key="freshchat_csv_selection",
        )

    with right_col:
        conversation = selection
        title_cols = st.columns([2, 1])
        with title_cols[0]:
            st.subheader(conversation.get("business_name") or "Unknown business")
            st.caption(
                " • ".join(
                    item
                    for item in [
                        conversation.get("customer_phone") or "",
                        ", ".join(conversation.get("channels") or []),
                        conversation.get("conversation_id") or "",
                    ]
                    if item
                )
            )
        with title_cols[1]:
            if conversation.get("conversation_url"):
                st.markdown(f"[Open in Freshchat]({conversation['conversation_url']})")

        metrics = st.columns(4)
        metrics[0].metric("Messages", conversation.get("message_count", 0))
        metrics[1].metric("Customer", conversation.get("user_count", 0))
        metrics[2].metric("Agent", conversation.get("agent_count", 0))
        metrics[3].metric("System", conversation.get("system_count", 0))

        st.markdown("**Conversation details**")
        st.write(
            {
                "Business name": conversation.get("business_name") or "",
                "Customer phone": conversation.get("customer_phone") or "",
                "Customer id": conversation.get("customer_id") or "",
                "Agents": conversation.get("agent_names") or [],
                "Agent emails": conversation.get("agent_emails") or [],
                "Channels": conversation.get("channels") or [],
                "Message sources": conversation.get("sources") or [],
                "Started at": format_timestamp(conversation.get("started_at") or ""),
                "Last activity": format_timestamp(conversation.get("last_at") or ""),
                "Preview": conversation.get("preview") or "",
            }
        )

        st.markdown("**Timeline**")
        render_csv_timeline(
            conversation,
            show_system_messages=show_system_messages,
            show_private_notes=show_private_notes,
            show_media_previews=show_media_previews,
        )


def show_conversation_chat(conv: dict) -> None:
    transcript = conv.get("transcript") or {}
    user_lines = split_messages(transcript.get("user", ""))
    agent_lines = split_messages(transcript.get("Agnt", transcript.get("agent", "")))
    st.markdown("**Transcript**")
    for line in user_lines:
        st.chat_message("user").write(line)
    for line in agent_lines:
        st.chat_message("assistant").write(line)


def main() -> None:
    st.set_page_config(page_title="Freshchat Export", layout="wide")
    st.title("Freshchat Export")
    st.caption(
        f"Exports Chat-Transcript data for a UTC date range up to {MAX_EXPORT_RANGE_DAYS} days "
        "(max 1000 conversations)."
    )

    config = load_config()
    init_session_state(config)
    today_utc = utc_today()
    earliest_utc = today_utc - timedelta(days=365)

    with st.sidebar:
        st.header("Settings")
        st.text_input(
            "Reports API base URL",
            key="reports_base_url",
            on_change=persist_config,
        )
        st.text_input(
            "Access token",
            type="password",
            key="access_token",
            on_change=persist_config,
        )
        st.date_input(
            "Start date (UTC)",
            min_value=earliest_utc,
            max_value=today_utc,
            key="start_date",
            on_change=persist_config,
        )
        st.date_input(
            "End date (UTC)",
            min_value=earliest_utc,
            max_value=today_utc,
            key="end_date",
            on_change=persist_config,
        )
        selected_start = parse_config_date(st.session_state.get("start_date"))
        selected_end = parse_config_date(st.session_state.get("end_date"))
        if selected_start and selected_end:
            if selected_start > selected_end:
                st.error("Start date must be on or before end date.")
            else:
                selected_days = (selected_end - selected_start).days + 1
                st.caption(
                    f"Selected range: {selected_days} day(s) inclusive. Maximum {MAX_EXPORT_RANGE_DAYS}."
                )
            if selected_start <= selected_end and selected_days > MAX_EXPORT_RANGE_DAYS:
                st.error(f"Date range cannot exceed {MAX_EXPORT_RANGE_DAYS} days.")
        st.number_input(
            "Max conversations",
            min_value=1,
            max_value=1000,
            key="max_conversations",
            on_change=persist_config,
        )
        st.number_input(
            "Minimum seconds between reports",
            min_value=10,
            max_value=300,
            step=5,
            key="request_interval",
            on_change=persist_config,
        )
        if st.button("Save settings"):
            persist_config()
            st.success("Settings saved.")

        st.caption(f"Settings file: {CONFIG_PATH}")
        st.caption(f"Export folder: {EXPORT_DIR}")
        st.warning("Access token is stored locally in plain text.")

    tabs = st.tabs(["Export", "Convert", "Audit Prep", "Viewer"])

    with tabs[0]:
        st.subheader("Run Export")
        st.write("Output folder name: Freshchat Export")
        st.write("Data source: Freshchat Reports API (Chat-Transcript).")
        st.write(f"Timezone: UTC. Date range is inclusive and capped at {MAX_EXPORT_RANGE_DAYS} days.")

        if st.button("Export conversations"):
            try:
                result = run_export(config_from_state())
            except Exception as exc:  # noqa: BLE001
                st.error(f"Export failed: {exc}")
            else:
                st.success("Export finished.")
                st.write(f"Run folder: {result['run_dir']}")
                st.write(f"Output CSV: {result['output_path']}")
                st.write(f"Summary JSON: {result['summary_path']}")
                st.write(
                    f"Date range: {result['start_date']} to {result['end_date']} UTC "
                    f"({result['range_days']} days)"
                )
                st.write(
                    f"Conversations: {result['unique_conversations']} | "
                    f"Rows written: {result['rows_written']} | "
                    f"Rows skipped: {result['rows_skipped']}"
                )
                try:
                    with Path(result["output_path"]).open("rb") as handle:
                        st.download_button(
                            "Download CSV",
                            data=handle,
                            file_name=Path(result["output_path"]).name,
                            mime="text/csv",
                        )
                except OSError:
                    st.warning("Unable to open output CSV for download.")

    with tabs[1]:
        st.subheader("Convert exports to JSON")
        run_dirs = list_run_dirs()
        run_names = [entry.name for entry in run_dirs]
        if not run_dirs:
            st.info("No exports available to convert yet.")
        else:
            selected_runs = st.multiselect(
                "Select exports to convert",
                run_names,
                default=run_names,
                help="Each run corresponds to a `run_<timestamp>` folder under Freshchat Export.",
            )
            if not selected_runs:
                st.info("Pick at least one run to convert.")
            elif st.button("Convert selected exports"):
                conversion_results = []
                with st.spinner("Converting selected exports..."):
                    for run_name in selected_runs:
                        run_dir = EXPORT_DIR / run_name
                        dest = convert_run_to_json(run_dir)
                        conversion_results.append((run_name, dest))
                for run_name, dest in conversion_results:
                    if dest and dest.exists():
                        st.success(f"{run_name} → {dest.name}")
                        try:
                            with dest.open("rb") as handle:
                                st.download_button(
                                    f"Download {dest.name}",
                                    data=handle,
                                    file_name=dest.name,
                                    mime="application/json",
                                )
                        except OSError:
                            st.warning(f"Could not open {dest.name} for download.")
                    else:
                        st.warning(f"No raw CSVs found for {run_name}, so nothing to convert.")

    with tabs[2]:
        st.subheader("Prepare audit-ready conversations")
        st.caption(
            "Build a normalized conversation bundle for support quality auditing. "
            "This preserves bot/agent/system separation and precomputes business-hour metrics."
        )

        uploaded_audit_csv = st.file_uploader(
            "Upload `chat_transcripts_filtered.csv`",
            type=["csv"],
            key="freshchat_audit_csv_uploader",
        )
        if uploaded_audit_csv:
            if st.button("Build audit bundle from upload"):
                with st.spinner("Transforming uploaded CSV..."):
                    uploaded_rows = load_csv_rows_from_bytes(uploaded_audit_csv.getvalue())
                    payload = build_audit_export(
                        uploaded_rows,
                        source_name=uploaded_audit_csv.name,
                        source_run="uploaded",
                    )
                summary = payload.get("summary") or {}
                st.success("Audit bundle ready.")
                st.write(summary)
                st.download_button(
                    "Download audit_ready_conversations.json",
                    data=json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"),
                    file_name="audit_ready_conversations.json",
                    mime="application/json",
                )
                st.download_button(
                    "Download audit_ready_conversations.jsonl",
                    data=build_audit_jsonl_bytes(payload),
                    file_name="audit_ready_conversations.jsonl",
                    mime="application/jsonl",
                )

        st.markdown("**Build from exported runs**")
        run_dirs = [path.parent for path in list_filtered_csv_paths()]
        run_names = [run_dir.name for run_dir in run_dirs]
        if not run_dirs:
            st.info("No filtered CSV exports are available yet.")
        else:
            selected_runs = st.multiselect(
                "Select exports to transform",
                run_names,
                default=run_names[-1:] if run_names else [],
                help="Each selected run writes `audit_ready_conversations.json` and `.jsonl` into the run folder.",
            )
            if selected_runs and st.button("Build audit bundles for selected runs"):
                conversion_results = []
                with st.spinner("Preparing audit-ready bundles..."):
                    for run_name in selected_runs:
                        conversion_results.append((run_name, convert_run_to_audit_bundle(EXPORT_DIR / run_name)))
                for run_name, result in conversion_results:
                    if not result:
                        st.warning(f"{run_name}: no filtered CSV found.")
                        continue
                    summary = result["summary"]
                    st.success(
                        f"{run_name} → {result['json_path'].name} / {result['jsonl_path'].name} "
                        f"({summary.get('conversation_count', 0)} conversations)"
                    )
                    st.write(summary)
                    try:
                        with Path(result["json_path"]).open("rb") as handle:
                            st.download_button(
                                f"Download {run_name} JSON",
                                data=handle,
                                file_name=Path(result["json_path"]).name,
                                mime="application/json",
                            )
                    except OSError:
                        st.warning(f"Could not open {result['json_path'].name} for download.")
                    try:
                        with Path(result["jsonl_path"]).open("rb") as handle:
                            st.download_button(
                                f"Download {run_name} JSONL",
                                data=handle,
                                file_name=Path(result["jsonl_path"]).name,
                                mime="application/jsonl",
                            )
                    except OSError:
                        st.warning(f"Could not open {result['jsonl_path'].name} for download.")

    with tabs[3]:
        st.subheader("View exported conversations")
        viewer_mode = st.radio(
            "Viewer source",
            ["Filtered CSV", "Converted JSON"],
            horizontal=True,
        )

        if viewer_mode == "Filtered CSV":
            csv_paths = list_filtered_csv_paths()
            csv_options = {
                f"{path.parent.name} / {path.name}": path
                for path in csv_paths
            }
            uploaded_csv = st.file_uploader(
                "Upload `chat_transcripts_filtered.csv`",
                type=["csv"],
                key="freshchat_csv_uploader",
            )

            csv_rows: List[dict] = []
            if uploaded_csv:
                csv_rows = load_csv_rows_from_bytes(uploaded_csv.getvalue())
            elif csv_options:
                selected_csv = st.selectbox(
                    "Select existing filtered CSV",
                    list(csv_options.keys()),
                    index=len(csv_options) - 1,
                )
                selected_path = csv_options.get(selected_csv)
                if selected_path:
                    csv_rows = load_csv_rows_from_path(selected_path)

            if not csv_rows:
                st.info("Upload a filtered CSV or run an export first to preview conversations.")
            else:
                render_csv_viewer(csv_rows)
        else:
            conversation_paths = list_conversation_json_paths()
            uploaded = st.file_uploader(
                "Upload `conversations.json`",
                type="json",
                key="freshchat_json_uploader",
            )
            conversation_options = {path.name: path for path in conversation_paths}
            selected_source = None
            if conversation_options:
                selected_source = st.selectbox(
                    "Select existing export",
                    list(conversation_options.keys()),
                    index=len(conversation_options) - 1,
                )
            conversations = []
            if uploaded:
                conversations = load_conversations_from_bytes(uploaded.getvalue())
            elif selected_source:
                path = conversation_options.get(selected_source)
                if path:
                    conversations = load_conversations_from_path(path)
            if not conversations:
                st.info("Convert an export or upload a `conversations.json` to preview it.")
            else:
                conv_map = {
                    conv.get("Conversation_id") or conv.get("conversation_id") or f"conv_{idx}": conv
                    for idx, conv in enumerate(conversations, start=1)
                }
                selection = st.selectbox("Select conversation", list(conv_map.keys()))
                if selection:
                    conv = conv_map[selection]
                    st.markdown("**Conversation details**")
                    st.write(
                        {
                            "Conversation_id": conv.get("Conversation_id") or conv.get("conversation_id"),
                            "Actor first name": conv.get("Actor first name")
                            or conv.get("actor_first_name")
                            or "unknown",
                            "start timestamp": conv.get("start timestamp")
                            or conv.get("start_timestamp")
                            or "",
                        }
                    )
                    show_conversation_chat(conv)


if __name__ == "__main__":
    main()
