"""Telegram JSON cleaner.

This script trims Telegram's export JSON down to only the fields we care about:
`id`, `date`, `from`, `reply_to_message_id`, and `text`.

Usage
-----
python telegram_json_cleaner.py input.json [-o output.json]

If no output path is provided, the filtered result is printed to stdout.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, List, Sequence


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Extract selected fields from a Telegram export JSON file.")
	parser.add_argument("input", type=Path, help="Path to the Telegram export JSON file.")
	parser.add_argument(
		"-o",
		"--output",
		type=Path,
		help="Optional path to write the filtered JSON. Prints to stdout when omitted.",
	)
	return parser.parse_args()


def _stringify_text(text_field: Any) -> str:
	"""Telegram exports sometimes store text as str or as a list of segments.

	This helper flattens those variations into a plain string.
	"""

	if isinstance(text_field, str):
		return text_field

	if isinstance(text_field, Sequence):
		parts: List[str] = []
		for segment in text_field:  # type: ignore[assignment]
			if isinstance(segment, str):
				parts.append(segment)
			elif isinstance(segment, dict):
				parts.append(str(segment.get("text", "")))
			else:
				parts.append(str(segment))
		return "".join(parts)

	return "" if text_field is None else str(text_field)


def extract_messages(raw_messages: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
	filtered = []
	for message in raw_messages:
		filtered.append(
			{
				"id": message.get("id"),
				"date": message.get("date"),
				"from": message.get("from"),
				"reply_to_message_id": message.get("reply_to_message_id"),
				"text": _stringify_text(message.get("text")),
			}
		)
	return filtered


def main() -> None:
	args = parse_args()
	if not args.input.exists():
		raise FileNotFoundError(f"Input file not found: {args.input}")

	with args.input.open("r", encoding="utf-8") as src:
		payload = json.load(src)

	messages = payload.get("messages", [])
	if not isinstance(messages, list):
		raise ValueError("Expected 'messages' to be a list in the Telegram export JSON.")

	filtered = extract_messages(messages)

	output_text = json.dumps(filtered, ensure_ascii=False, indent=2)

	if args.output:
		args.output.parent.mkdir(parents=True, exist_ok=True)
		args.output.write_text(output_text, encoding="utf-8")
	else:
		print(output_text)


if __name__ == "__main__":
	main()

