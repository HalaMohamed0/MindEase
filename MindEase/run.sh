#!/usr/bin/env bash
# Install dependencies and start MindEase (macOS / Linux).
set -e
cd "$(dirname "$0")"
python3 -m pip install -r requirements.txt
python3 website/app.py
