#!/bin/bash
cd "$(dirname "$0")"
export PATH="$HOME/.venv/bin:$PATH"
exec "$HOME/.venv/bin/python" -m so101_dashboard
