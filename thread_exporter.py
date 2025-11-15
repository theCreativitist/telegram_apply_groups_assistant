"""Telegram thread exporter.

Reads the flattened Telegram export (produced by ``telegram_json_cleaner.py``) and
writes each conversation thread into its own plain-text file. Threads are
resolved via ``reply_to_message_id`` chains.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, MutableMapping, Optional, Mapping

Message = Dict[str, Any]

TOPIC_MAP = {
    8: "بورس استان سیسیل",
    10: "بورس استان ونتو",
    12: "بورس استان لمباردی",
    14: "بورس استان لاتزیو",
    16: "بورس استان پیومونت",
    18: "بورس استان ناپل",
    20: "بورس استان امیلیا-رومانیا",
    22: "بورس استان لیگوریا",
    27: "بورس استان توسکانی",
    35741: "بورس استان فرویلی - تریسته",
    38668: "بورس سایر استان‌ها",
}
DEFAULT_TOPIC = "متفرقه"



@dataclass
class ThreadArgs:
    input: Path
    output_dir: Path
    encoding: str
    clean: bool
    prefix: str


def parse_args() -> ThreadArgs:
    parser = argparse.ArgumentParser(
        description=(
            "Group Telegram replies by thread and export each thread as a readable "
            "text file."
        )
    )
    parser.add_argument(
        "input",
        type=Path,
        nargs="?",
        default=Path("extracted.json"),
        help="Path to the filtered messages JSON (default: extracted.json).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("out"),
        help="Directory to place the generated .txt files (default: out/).",
    )
    parser.add_argument(
        "--encoding",
        default="utf-8",
        help="File encoding for reading JSON and writing txt files (default: utf-8).",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove any existing output directory before writing new files.",
    )
    parser.add_argument(
        "--prefix",
        default="thread",
        help="Filename prefix for generated txt files (default: thread).",
    )
    args = parser.parse_args()
    return ThreadArgs(
        input=args.input,
        output_dir=args.output_dir,
        encoding=args.encoding,
        clean=args.clean,
        prefix=args.prefix,
    )


def load_messages(path: Path, encoding: str) -> List[Message]:
    with path.open("r", encoding=encoding) as src:
        data = json.load(src)
    if not isinstance(data, list):
        raise ValueError("Expected input JSON file to contain a list of messages.")
    return [msg for msg in data if isinstance(msg, dict)]


def build_indexes(
    messages: Iterable[Message],
) -> tuple[dict[int, Message], set[int], set[int]]:
    messages_by_id: dict[int, Message] = {}
    # All message IDs that have been replied to
    parent_ids: set[int] = set()
    # All message IDs that are replies to something
    child_ids: set[int] = set()

    for msg in messages:
        message_id = msg.get("id")
        if not isinstance(message_id, int):
            continue
        messages_by_id[message_id] = msg

        parent_id = msg.get("reply_to_message_id")
        if isinstance(parent_id, int):
            parent_ids.add(parent_id)
            child_ids.add(message_id)

    # A message is part of a thread if it has been replied to OR is a reply itself.
    included_ids = parent_ids.union(child_ids)

    return messages_by_id, included_ids, parent_ids


def find_thread_root(
    message_id: int, messages_by_id: MutableMapping[int, Message], cache: dict[int, int]
) -> int:
    if message_id in cache:
        return cache[message_id]

    visited: set[int] = set()
    current = message_id

    while True:
        message = messages_by_id.get(current)
        if message is None:
            break
        parent_id = message.get("reply_to_message_id")
        if not isinstance(parent_id, int):
            break
        if parent_id in visited:
            break
        visited.add(parent_id)
        if parent_id not in messages_by_id:
            break
        current = parent_id

    cache[message_id] = current
    return current


def parse_timestamp(value: Any) -> datetime:
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            pass
    return datetime.min


def collect_participants(messages: Iterable[Message]) -> List[str]:
    names = {msg.get("from") or "Unknown" for msg in messages}
    return sorted(names)


INVALID_FILENAME_CHARS = set('<>:"/\\|?*')


def slugify(text: str, fallback: str = "thread", max_length: int = 42) -> str:
    snippet = text.strip().splitlines()[0] if text else ""
    cleaned_chars: List[str] = []
    for ch in snippet:
        if ch in INVALID_FILENAME_CHARS or ord(ch) < 32:
            continue
        cleaned_chars.append(ch)
        if len(cleaned_chars) >= max_length:
            break
    slug = "".join(cleaned_chars).strip().replace(" ", "_")
    return slug or fallback


def get_thread_topic(
    thread_messages: Iterable[Message],
    messages_by_id: Mapping[int, Message],
    root_id: int,
) -> str:
    """Determine the topic for a given thread."""
    # First, check the direct parent of the root message.
    root_message = messages_by_id.get(root_id)
    if root_message:
        parent_id = root_message.get("reply_to_message_id")
        if parent_id in TOPIC_MAP:
            return TOPIC_MAP[parent_id]

    # If not found, check replies within the thread itself.
    for msg in thread_messages:
        reply_id = msg.get("reply_to_message_id")
        if reply_id in TOPIC_MAP:
            return TOPIC_MAP[reply_id]

    return DEFAULT_TOPIC


def render_thread(
    root_id: int, messages: list[Message], messages_by_id: dict[int, Message]
) -> str:
    lines: list[str] = []

    if root_id not in messages_by_id:
        lines.append("( root message not found )")

    for message in messages:
        sender = message.get("from") or "Unknown"
        header = f"{sender}:"
        lines.append(header)
        body = (message.get("text") or "").strip()
        lines.append(body if body else "<no text>")
            
    date_str = messages[0].get("date") or "?"

    return "\n".join(lines).rstrip() + "\n", date_str


def build_reply_index(messages: Iterable[Message]) -> dict[int, list[Message]]:
    """Build an index to quickly find direct replies to a message."""
    replies_to: dict[int, list[Message]] = {}
    for msg in messages:
        parent_id = msg.get("reply_to_message_id")
        if isinstance(parent_id, int):
            if parent_id not in replies_to:
                replies_to[parent_id] = []
            replies_to[parent_id].append(msg)
    return replies_to


def find_thread_messages(
    root_message: Message, replies_to: dict[int, list[Message]]
) -> list[Message]:
    """Traverse a thread downwards from a root message."""
    thread_messages = [root_message]
    queue = [root_message["id"]]
    visited = {root_message["id"]}

    while queue:
        current_id = queue.pop(0)
        if current_id in replies_to:
            for reply in replies_to[current_id]:
                reply_id = reply.get("id")
                if reply_id and reply_id not in visited:
                    thread_messages.append(reply)
                    visited.add(reply_id)
                    queue.append(reply_id)
    return thread_messages


def export_threads(args: ThreadArgs) -> int:
    messages = load_messages(args.input, args.encoding)
    messages_by_id, _, _ = build_indexes(messages)
    replies_to = build_reply_index(messages)

    # Identify root messages: direct replies to a topic ID.
    root_messages = [
        msg
        for msg in messages
        if msg.get("reply_to_message_id") in TOPIC_MAP
    ]

    if not root_messages:
        print("No topic-based threads were found. Nothing to do.")
        return 0

    if args.clean and args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    total_files = 0
    for root_message in root_messages:
        root_id = root_message["id"]
        topic_id = root_message["reply_to_message_id"]
        topic_name = TOPIC_MAP.get(topic_id, DEFAULT_TOPIC)

        thread_messages = find_thread_messages(root_message, replies_to)

        # A valid thread must have at least two messages (a root and a reply).
        if len(thread_messages) < 2:
            continue

        sorted_messages = sorted(
            thread_messages,
            key=lambda item: (parse_timestamp(item.get("date")), item.get("id", 0)),
        )

        topic_dir = args.output_dir / topic_name
        topic_dir.mkdir(parents=True, exist_ok=True)

        content, date_str = render_thread(root_id, sorted_messages, messages_by_id)
        slug_source = root_message.get("text") or ""
        slug = slugify(slug_source)
        date_str = date_str.replace(':', '-').replace('T', '_')
        filename = f"{args.prefix}_{date_str}_{slug}.txt"
        destination = topic_dir / filename
        destination.write_text(content, encoding=args.encoding)
        total_files += 1

    return total_files


def main() -> None:
    args = parse_args()
    total = export_threads(args)
    if total:
        print(f"Exported {total} thread file(s) to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
