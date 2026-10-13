#!/bin/bash
# Single entry: local Qt touch terminal; only the current state camera is opened.
#pkill -TERM -f '[.]venv/bin/python main[.]py'
cd "$(dirname "$0")"
exec .venv/bin/python main.py "$@"
