# Telegram JSON Cleaner

A lightweight helper script that trims Telegram export files down to a few useful fields.

## Usage

```cmd
python telegram_json_cleaner.py <path-to-export.json> [--output filtered.json]
```

- When `--output` is provided, the filtered JSON list is written to that file (directories are created as needed).
- Without `--output`, the script prints the filtered array to stdout.

## Output format

Each entry in the resulting list contains only:

- `id`
- `date`
- `from`
- `reply_to_message_id`
- `text` (normalized string; Telegram's segmented text arrays are flattened)

## Exporting threads as text files

Once you have a filtered JSON (for example `extracted.json`), you can turn each
reply thread into a readable `.txt` transcript:

```cmd
python thread_exporter.py extracted.json --output-dir out --clean
```

- `--output-dir` controls where the thread files are written (defaults to `out/`).
- `--clean` wipes the target directory before writing, which keeps stale thread
	dumps from older runs out of the way.
- Each output file contains a chronological log of one thread, including message
	metadata (ID, date, sender, reply target) for quick tracing.

## Development quickstart

```cmd
cd telegram_json_cleaner
python -m py_compile telegram_json_cleaner.py
python telegram_json_cleaner.py sample.json
```

The repo ships with a tiny `sample.json` you can use to verify behavior.
