#!/bin/sh
# Synthetic geometry tests: no model, no data.
cd "$(dirname "$0")/.." && python3 -m pytest -q tests
