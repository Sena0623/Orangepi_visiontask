#!/bin/bash
# Start both fixed physical-port camera pipelines.
# xhci-hcd.7.auto -> ring/Hough/YOLO; fd880000.usb -> QR.
# pkill -TERM -f '[.]venv/bin/python dual_app[.]py'
cd "$(dirname "$0")"
exec .venv/bin/python dual_app.py "$@"
