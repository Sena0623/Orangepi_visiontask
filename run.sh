#!/bin/bash
# 用法: ./run.sh [--cam 3 --width 320 --height 240 --fps 20 --port 5000]
#              [--views both|yolo|hough]   # 调试图: 默认 both (Hough + YOLO)
cd "$(dirname "$0")"
exec .venv/bin/python app.py "$@"
