from __future__ import annotations

import html
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time as clock_time, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from zoneinfo import ZoneInfo


BUSINESS_TIMEZONE = "Asia/Kolkata"
BUSINESS_WINDOW_START = clock_time(hour=10, minute=0, second=0)
BUSINESS_WINDOW_END = clock_time(hour=19, minute=0, second=0)

BOT_DETAIL_TYPES = {"OUTBOUND_MESSAGE", "AWAY_MESSAGE"}
OPEN_DETAIL_TYPES = {
    "MESSAGE_TYPE_STATUS_CHANGE_ASSIGNED_TO_GROUP_BY_CHANNEL_GROUP_MAPPING",
    "STATUS_CHANGE_ASSIGNED",
    "STATUS_CHANGE_ASSIGNED_TO_GROUP",
    "STATUS_CHANGE_OPEN",
    "STATUS_CHANGE_OPEN_DUE_TO_CUSTOMER_RESPONSE",
    "STATUS_CHANGE_UNASSIGNED",
    "STATUS_CHANGE_WAITING_ON_CUSTOMER",
    "STATUS_CHANGE_WAITING_ON_INTERNAL_TEAMS",
}
RESOLVED_DETAIL_TYPES = {"STATUS_CHANGE_RESOLVED"}

HTML_BREAK_RE = re.compile(r"(?i)<br\s*/?>")
HTML_PARAGRAPH_RE = re.compile(r"(?i)</p\s*>")
HTML_TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"[ \t]+")
BLANK_LINES_RE = re.compile(r"\n{3,}")

REPORT_COLUMNS = [
    "Conversation ID",
    "First Response Time (Agent)",
    "Total Resolution Time (Bot+Agent)",
    "Agent Resolution Time",
    "User Total Waiting Time",
    "Agent Total Waiting Time",
    "Chat Label",
    "Bot CSAT Category",
    "Bot CSAT Reasoning",
    "Agent Factual Mistake",
    "Agent Policy Violation",
    "Agent Clarity/Promptness",
    "Still Open Chats",
    "Bot-Only Chats",
    "Bot + Agent Chats",
]


@dataclass
class VisibleTurn:
    side: str
    start_at: datetime
    end_at: datetime
    message_ids: List[str]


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


def to_local_timestamp(value: Optional[datetime], tz_name: str = BUSINESS_TIMEZONE) -> str:
    if not value:
        return ""
    return value.astimezone(ZoneInfo(tz_name)).isoformat()


def display_local_timestamp(value: Optional[datetime], tz_name: str = BUSINESS_TIMEZONE) -> str:
    if not value:
        return ""
    return value.astimezone(ZoneInfo(tz_name)).strftime("%Y-%m-%d %H:%M:%S %Z")


def seconds_to_hms(value: Optional[int]) -> str:
    if value is None:
        return ""
    seconds = max(int(value), 0)
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    remainder = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{remainder:02d}"


def parse_structured_text(content: str) -> Tuple[str, List[Dict[str, str]]]:
    cleaned = clean_text(content)
    if not cleaned:
        return "", []
    if "action.url:" not in cleaned and "action.text:" not in cleaned and not cleaned.startswith("text:"):
        return cleaned, []

    body_lines: List[str] = []
    actions: List[Dict[str, str]] = []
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
            actions.append(
                {
                    "label": pending_action.get("label") or "Open link",
                    "url": pending_action.get("url") or "",
                }
            )
            pending_action = {}
            continue
        body_lines.append(line)

    body = BLANK_LINES_RE.sub("\n\n", "\n".join(body_lines).strip())
    return body, [action for action in actions if action.get("url")]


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
    full_name = " ".join(part for part in [first_name, last_name] if part).strip()
    if full_name:
        return full_name

    actor_type = (row.get("actor_type") or "").lower()
    if actor_type == "user":
        return clean_text(row.get("actor_phone") or "") or "Customer"
    if actor_type == "agent":
        return clean_text(row.get("actor_email") or "") or "Agent"
    if actor_type == "system":
        return clean_text(row.get("actor_sub_entity") or "") or "System"
    return "Unknown"


def normalize_parts(parts: List[dict]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for part in parts:
        if "text" in part:
            body, actions = parse_structured_text((part.get("text") or {}).get("content") or "")
            if body:
                normalized.append({"kind": "text", "text": body})
            for action in actions:
                normalized.append({"kind": "link_button", **action})
            continue

        if "image" in part:
            image = part.get("image") or {}
            normalized.append({"kind": "image", "url": image.get("url") or ""})
            continue

        if "file" in part:
            file_payload = part.get("file") or {}
            normalized.append(
                {
                    "kind": "file",
                    "name": clean_text(file_payload.get("name") or ""),
                    "url": file_payload.get("url") or "",
                    "content_type": clean_text(file_payload.get("content_type") or ""),
                    "file_size_in_bytes": file_payload.get("file_size_in_bytes"),
                }
            )
            continue

        if "url_button" in part:
            button = part.get("url_button") or {}
            normalized.append(
                {
                    "kind": "link_button",
                    "label": clean_text(button.get("label") or "Open link"),
                    "url": button.get("url") or "",
                    "target": clean_text(button.get("target") or ""),
                }
            )
            continue

        normalized.append({"kind": "raw", "payload": part})
    return normalized


def text_from_parts(parts: Iterable[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for part in parts:
        kind = part.get("kind")
        if kind == "text":
            text = clean_text(part.get("text") or "")
            if text:
                lines.append(text)
        elif kind == "image":
            url = part.get("url") or ""
            lines.append(f"Image: {url}" if url else "Image attachment")
        elif kind == "file":
            name = clean_text(part.get("name") or "Attachment")
            url = part.get("url") or ""
            lines.append(f"File: {name} ({url})" if url else f"File: {name}")
        elif kind == "link_button":
            label = clean_text(part.get("label") or "Open link")
            url = part.get("url") or ""
            lines.append(f"{label}: {url}" if url else label)
        elif kind == "raw":
            lines.append(json.dumps(part.get("payload") or {}, ensure_ascii=False))
    return BLANK_LINES_RE.sub("\n\n", "\n".join(line for line in lines if line).strip())


def classify_event(row: dict) -> str:
    actor_type = (row.get("actor_type") or "").lower()
    message_type = (row.get("message_type") or "").lower()
    detailed_type = (row.get("detailed_message_type") or "").upper()

    if message_type == "private":
        return "private_note"
    if actor_type == "user" and message_type == "normal":
        return "customer_message"
    if actor_type == "agent" and message_type == "normal":
        return "agent_message"
    if detailed_type in BOT_DETAIL_TYPES:
        return "bot_message"
    return "system_event"


def business_seconds_between(
    start: Optional[datetime],
    end: Optional[datetime],
    *,
    tz_name: str = BUSINESS_TIMEZONE,
    window_start: clock_time = BUSINESS_WINDOW_START,
    window_end: clock_time = BUSINESS_WINDOW_END,
) -> int:
    if not start or not end or end <= start:
        return 0

    zone = ZoneInfo(tz_name)
    start_local = start.astimezone(zone)
    end_local = end.astimezone(zone)
    current_day = start_local.date()
    last_day = end_local.date()
    total_seconds = 0

    while current_day <= last_day:
        day_window_start = datetime.combine(current_day, window_start, tzinfo=zone)
        day_window_end = datetime.combine(current_day, window_end, tzinfo=zone)
        overlap_start = max(start_local, day_window_start)
        overlap_end = min(end_local, day_window_end)
        if overlap_end > overlap_start:
            total_seconds += int((overlap_end - overlap_start).total_seconds())
        current_day += timedelta(days=1)

    return total_seconds


def build_visible_turns(events: List[Dict[str, Any]]) -> List[VisibleTurn]:
    turns: List[VisibleTurn] = []
    for event in events:
        role = event.get("actor_role")
        if role not in {"customer", "agent", "bot"}:
            continue
        side = "customer" if role == "customer" else "support"
        created_at = event.get("created_at_dt")
        if not created_at:
            continue
        message_id = event.get("message_id") or ""
        if turns and turns[-1].side == side:
            turns[-1].end_at = created_at
            if message_id:
                turns[-1].message_ids.append(message_id)
            continue
        turns.append(
            VisibleTurn(
                side=side,
                start_at=created_at,
                end_at=created_at,
                message_ids=[message_id] if message_id else [],
            )
        )
    return turns


def compute_waiting_times(events: List[Dict[str, Any]]) -> Tuple[int, int]:
    user_waiting = 0
    agent_waiting = 0
    turns = build_visible_turns(events)
    for previous_turn, next_turn in zip(turns, turns[1:]):
        gap = business_seconds_between(previous_turn.end_at, next_turn.start_at)
        if gap <= 0:
            continue
        if previous_turn.side == "customer" and next_turn.side == "support":
            user_waiting += gap
        elif previous_turn.side == "support" and next_turn.side == "customer":
            agent_waiting += gap
    return user_waiting, agent_waiting


def format_event_for_markdown(event: Dict[str, Any]) -> str:
    timestamp = event.get("created_at_local_display") or ""
    role = (event.get("actor_role") or "system").upper()
    actor = event.get("display_actor") or role.title()
    detail = event.get("detailed_message_type") or ""
    lines = [f"[{timestamp}] {role} | {actor} | {detail}".rstrip(" |")]
    text = clean_text(event.get("text") or "")
    if text:
        lines.append(text)
    else:
        lines.append("(no text)")
    return "\n".join(lines)


def detect_still_open(events: List[Dict[str, Any]]) -> Tuple[bool, str]:
    last_status = ""
    resolved_seen = False
    for event in events:
        detail = (event.get("detailed_message_type") or "").upper()
        if detail in RESOLVED_DETAIL_TYPES:
            resolved_seen = True
            last_status = detail
        elif detail in OPEN_DETAIL_TYPES:
            last_status = detail
    if last_status in RESOLVED_DETAIL_TYPES:
        return False, last_status
    if last_status:
        return True, last_status
    return not resolved_seen, last_status


def extract_primary_issue(events: List[Dict[str, Any]]) -> str:
    for event in events:
        if event.get("actor_role") != "customer":
            continue
        text = clean_text(event.get("text") or "")
        if text:
            return text.splitlines()[0][:400]
    return ""


def group_rows_by_conversation(rows: List[dict]) -> Dict[str, List[dict]]:
    grouped: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        conversation_id = (row.get("conversation_id") or "").strip()
        if conversation_id:
            grouped[conversation_id].append(row)
    return grouped


def build_conversation_record(conversation_id: str, rows: List[dict]) -> Dict[str, Any]:
    ordered_rows = sorted(
        rows,
        key=lambda row: (
            row.get("created_time") or "",
            row.get("message_id") or "",
        ),
    )

    user_names: Counter = Counter()
    user_phones: Counter = Counter()
    user_ids: Counter = Counter()
    channels: Counter = Counter()
    agents: Dict[str, Dict[str, str]] = {}

    conversation_url = ""
    events: List[Dict[str, Any]] = []
    support_claims: List[Dict[str, Any]] = []

    for index, row in enumerate(ordered_rows, start=1):
        created_at_dt = parse_timestamp(row.get("created_time") or "")
        event_type = classify_event(row)
        actor_role = {
            "customer_message": "customer",
            "agent_message": "agent",
            "bot_message": "bot",
            "private_note": "private_note",
            "system_event": "system",
        }[event_type]

        display_actor = actor_display_name(row)
        raw_parts = parse_message_parts(row.get("message_parts") or "")
        normalized_parts = normalize_parts(raw_parts)
        text = text_from_parts(normalized_parts)

        if row.get("conversation_url") and not conversation_url:
            conversation_url = row["conversation_url"]
        if row.get("channel_name"):
            channels[clean_text(row["channel_name"])] += 1

        if actor_role == "customer":
            if display_actor and display_actor != "Customer":
                user_names[display_actor] += 1
            if row.get("actor_phone"):
                user_phones[clean_text(row["actor_phone"])] += 1
            if row.get("customer_id"):
                user_ids[clean_text(row["customer_id"])] += 1

        if (row.get("actor_type") or "").lower() == "agent":
            actor_id = clean_text(row.get("actor_id") or "")
            if actor_id and actor_id not in agents:
                agents[actor_id] = {
                    "actor_id": actor_id,
                    "name": display_actor,
                    "email": clean_text(row.get("actor_email") or ""),
                }

        event = {
            "sequence": index,
            "message_id": clean_text(row.get("message_id") or ""),
            "interaction_raw_id": clean_text(row.get("interaction_raw_id") or ""),
            "created_at_utc": row.get("created_time") or "",
            "created_at_local": to_local_timestamp(created_at_dt),
            "created_at_local_display": display_local_timestamp(created_at_dt),
            "created_at_dt": created_at_dt,
            "actor_role": actor_role,
            "event_type": event_type,
            "display_actor": display_actor,
            "actor_type_raw": clean_text(row.get("actor_type") or ""),
            "message_type_raw": clean_text(row.get("message_type") or ""),
            "detailed_message_type": clean_text(row.get("detailed_message_type") or ""),
            "message_source": clean_text(row.get("message_source") or ""),
            "actor_id": clean_text(row.get("actor_id") or ""),
            "actor_email": clean_text(row.get("actor_email") or ""),
            "actor_phone": clean_text(row.get("actor_phone") or ""),
            "reference_id": clean_text(row.get("reference_id") or ""),
            "channel_id": clean_text(row.get("channel_id") or ""),
            "channel_name": clean_text(row.get("channel_name") or ""),
            "text": text,
            "parts": normalized_parts,
            "is_customer_visible": actor_role in {"customer", "agent", "bot"},
            "is_private_note": actor_role == "private_note",
            "is_status_event": actor_role == "system",
        }
        events.append(event)

        if actor_role in {"agent", "bot"} and text:
            support_claims.append(
                {
                    "sequence": index,
                    "actor_role": actor_role,
                    "actor_name": display_actor,
                    "created_at_utc": event["created_at_utc"],
                    "created_at_local": event["created_at_local"],
                    "text": text,
                }
            )

    first_customer_message = next((event for event in events if event["actor_role"] == "customer"), None)
    first_agent_activity = next(
        (
            event
            for event in events
            if (event.get("actor_type_raw") or "").lower() == "agent"
        ),
        None,
    )
    first_agent_message = next((event for event in events if event["actor_role"] == "agent"), None)
    last_event = events[-1] if events else None

    user_waiting_seconds, agent_waiting_seconds = compute_waiting_times(events)
    still_open, last_status = detect_still_open(events)

    first_customer_dt = first_customer_message["created_at_dt"] if first_customer_message else None
    first_agent_activity_dt = first_agent_activity["created_at_dt"] if first_agent_activity else None
    first_agent_message_dt = first_agent_message["created_at_dt"] if first_agent_message else None
    last_event_dt = last_event["created_at_dt"] if last_event else None

    first_response_seconds = (
        business_seconds_between(first_customer_dt, first_agent_message_dt)
        if first_customer_dt and first_agent_message_dt
        else None
    )
    total_resolution_seconds = (
        business_seconds_between(first_customer_dt, last_event_dt)
        if first_customer_dt and last_event_dt
        else None
    )
    agent_resolution_seconds = (
        business_seconds_between(first_agent_activity_dt, last_event_dt)
        if first_agent_activity_dt and last_event_dt
        else None
    )

    has_bot = any(event["actor_role"] == "bot" for event in events)
    has_agent = any(event["actor_role"] == "agent" for event in events)

    business_name = user_names.most_common(1)[0][0] if user_names else "Unknown business"
    customer_phone = user_phones.most_common(1)[0][0] if user_phones else ""
    customer_id = user_ids.most_common(1)[0][0] if user_ids else ""
    primary_channel = channels.most_common(1)[0][0] if channels else ""

    transcript_lines = [
        f"- Conversation ID: {conversation_id}",
        f"- Business Name: {business_name}",
        f"- Customer Phone: {customer_phone}",
        f"- Customer ID: {customer_id}",
        f"- Primary Channel: {primary_channel}",
        f"- Started At: {display_local_timestamp(first_customer_dt)}",
        f"- Last Activity: {display_local_timestamp(last_event_dt)}",
        "",
        "## Timeline",
    ]
    for event in events:
        transcript_lines.append(format_event_for_markdown(event))
        transcript_lines.append("")
    transcript_markdown = "\n".join(line for line in transcript_lines).strip()

    return {
        "conversation_id": conversation_id,
        "conversation_url": conversation_url,
        "customer": {
            "business_name": business_name,
            "phone": customer_phone,
            "customer_id": customer_id,
        },
        "agents": sorted(agents.values(), key=lambda agent: (agent.get("name") or "", agent.get("actor_id") or "")),
        "channels": sorted(channels),
        "primary_channel": primary_channel,
        "messages": [
            {key: value for key, value in event.items() if key != "created_at_dt"}
            for event in events
        ],
        "support_claims": support_claims,
        "metrics": {
            "business_timezone": BUSINESS_TIMEZONE,
            "business_window_local": {
                "start": BUSINESS_WINDOW_START.isoformat(),
                "end": BUSINESS_WINDOW_END.isoformat(),
            },
            "first_customer_message_at_utc": first_customer_message["created_at_utc"] if first_customer_message else "",
            "first_customer_message_at_local": to_local_timestamp(first_customer_dt),
            "first_agent_activity_at_utc": first_agent_activity["created_at_utc"] if first_agent_activity else "",
            "first_agent_activity_at_local": to_local_timestamp(first_agent_activity_dt),
            "first_agent_message_at_utc": first_agent_message["created_at_utc"] if first_agent_message else "",
            "first_agent_message_at_local": to_local_timestamp(first_agent_message_dt),
            "last_event_at_utc": last_event["created_at_utc"] if last_event else "",
            "last_event_at_local": to_local_timestamp(last_event_dt),
            "first_response_time_agent_business_seconds": first_response_seconds,
            "first_response_time_agent_hms": seconds_to_hms(first_response_seconds),
            "total_resolution_time_business_seconds": total_resolution_seconds,
            "total_resolution_time_hms": seconds_to_hms(total_resolution_seconds),
            "agent_resolution_time_business_seconds": agent_resolution_seconds,
            "agent_resolution_time_hms": seconds_to_hms(agent_resolution_seconds),
            "user_total_waiting_business_seconds": user_waiting_seconds,
            "user_total_waiting_hms": seconds_to_hms(user_waiting_seconds),
            "agent_total_waiting_business_seconds": agent_waiting_seconds,
            "agent_total_waiting_hms": seconds_to_hms(agent_waiting_seconds),
        },
        "audit_flags": {
            "has_bot_messages": has_bot,
            "has_agent_messages": has_agent,
            "bot_only_chat": has_bot and not has_agent,
            "bot_plus_agent_chat": has_bot and has_agent,
            "still_open": still_open,
            "last_status_event": last_status,
        },
        "audit_prompt_seed": {
            "report_columns": REPORT_COLUMNS,
            "primary_customer_issue_text": extract_primary_issue(events),
            "channel_hint": primary_channel,
            "first_response_time_agent": seconds_to_hms(first_response_seconds),
            "total_resolution_time_bot_agent": seconds_to_hms(total_resolution_seconds),
            "agent_resolution_time": seconds_to_hms(agent_resolution_seconds),
            "user_total_waiting_time": seconds_to_hms(user_waiting_seconds),
            "agent_total_waiting_time": seconds_to_hms(agent_waiting_seconds),
            "chat_label": "",
            "bot_csat_category": "",
            "bot_csat_reasoning": "",
            "agent_factual_mistake": "",
            "agent_policy_violation": "",
            "agent_clarity_promptness": "",
            "still_open_chats": 1 if still_open else 0,
            "bot_only_chats": 1 if has_bot and not has_agent else 0,
            "bot_plus_agent_chats": 1 if has_bot and has_agent else 0,
        },
        "audit_input_markdown": transcript_markdown,
    }


def build_audit_export(
    rows: List[dict],
    *,
    source_name: str = "",
    source_run: str = "",
) -> Dict[str, Any]:
    grouped = group_rows_by_conversation(rows)
    conversations = [
        build_conversation_record(conversation_id, conversation_rows)
        for conversation_id, conversation_rows in sorted(grouped.items())
    ]

    summary = {
        "conversation_count": len(conversations),
        "message_count": sum(len(conversation["messages"]) for conversation in conversations),
        "still_open_count": sum(1 for conversation in conversations if conversation["audit_flags"]["still_open"]),
        "bot_only_count": sum(1 for conversation in conversations if conversation["audit_flags"]["bot_only_chat"]),
        "bot_plus_agent_count": sum(
            1 for conversation in conversations if conversation["audit_flags"]["bot_plus_agent_chat"]
        ),
    }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "source_name": source_name,
            "source_run": source_run,
            "business_timezone": BUSINESS_TIMEZONE,
            "business_window_local": {
                "start": BUSINESS_WINDOW_START.isoformat(),
                "end": BUSINESS_WINDOW_END.isoformat(),
            },
        },
        "summary": summary,
        "conversations": conversations,
    }


def write_audit_export(
    rows: List[dict],
    *,
    dest_json_path: Path,
    dest_jsonl_path: Path,
    source_name: str = "",
    source_run: str = "",
) -> Dict[str, Any]:
    payload = build_audit_export(rows, source_name=source_name, source_run=source_run)
    dest_json_path.parent.mkdir(parents=True, exist_ok=True)
    dest_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    with dest_jsonl_path.open("w", encoding="utf-8") as handle:
        for conversation in payload["conversations"]:
            handle.write(json.dumps(conversation, ensure_ascii=False))
            handle.write("\n")

    return payload
