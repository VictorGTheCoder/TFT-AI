#!/bin/sh
set -eu
exec /usr/bin/python3 /etc/tft-ai-ci/repair-ownership.py /etc/tft-ai-ci/storage.json
