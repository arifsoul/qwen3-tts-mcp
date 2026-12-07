#!/bin/bash
# Idempotent: install xclip+xvfb, start virtual display, set DISPLAY
command -v xclip >/dev/null && command -v Xvfb >/dev/null || { apt-get update -qq; apt-get install -y -qq xclip xvfb; }
pgrep Xvfb >/dev/null || (nohup Xvfb :99 -screen 0 1024x768x24 >/dev/null 2>&1 &)
grep -q 'DISPLAY=:99' ~/.bashrc || echo 'export DISPLAY=:99' >> ~/.bashrc
export DISPLAY=:99
