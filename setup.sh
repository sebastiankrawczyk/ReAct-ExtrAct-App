#!/bin/bash
# From the repository root: a venv in .venv (created if missing) with the pinned requirements.
#   bash setup.sh                  the UI and ReAct-ExtrAct pipeline
#   bash setup.sh --with-docling   also install Docling to parse PDFs locally (recommended)
set -e
docling=0
for arg in "$@"; do
  case "$arg" in
    --with-docling) docling=1 ;;
    -h|--help) echo "usage: bash setup.sh [--with-docling]"; exit 0 ;;
    *) echo "setup.sh: unknown option: $arg" >&2; echo "usage: bash setup.sh [--with-docling]" >&2; exit 2 ;;
  esac
done
[ -d .venv ] || uv venv -p 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
if [ "$docling" = 1 ]; then
  uv pip install --python .venv/bin/python 'docling>=2.154,<3'
fi
