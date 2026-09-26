#!/bin/bash
# cam_demo 数据集采集 (独立于 app.py; 两者共用摄像头, 同一时间只能跑一个)
# 用法: ./capture.sh [--cam 3 --width 320 --height 240 --port 5001 --dir datasets]
#                   [--save-format raw|q95|png] [--jpeg-quality 95]
#                   [--preview-fps 15] [--burst-interval 1.0] [--burst-max 0]
cd "$(dirname "$0")"
exec .venv/bin/python capture.py "$@"
