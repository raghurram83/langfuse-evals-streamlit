## Freshchat Exporter Notes

- **Date range**: The exporter uses `Start date (UTC)` and `End date (UTC)` instead of a relative day count. The selected range is inclusive and capped at 30 days.
- **Throttling**: The exporter now enforces a minimum spacing between `/reports/raw` calls. Configure `Minimum seconds between reports` in the sidebar (default 60) so each daily window waits at least that long before the next request.
- **Conversion tab**: Converts `run_<timestamp>/raw` CSVs into a single `conversations.json` per run (agent-first transcripts). Use the download button to grab the JSON.
- **Audit Prep tab**: Converts a filtered CSV into `audit_ready_conversations.json` and `audit_ready_conversations.jsonl`. The audit bundle keeps a normalized event timeline, separates bot/agent/system/private-note events, and precomputes business-hour metrics for FRT, resolution time, and waiting time.
- **Viewer tab**: Supports both filtered CSV exports and `conversations.json`. The CSV viewer groups rows by `conversation_id`, adds filters for business name/phone/channel, and renders a timeline with actor details, business/customer metadata, and attachments.

Use `streamlit run freshchat_export.py` to run the exporter/viewer from a single UI.
