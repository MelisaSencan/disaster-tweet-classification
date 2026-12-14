#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."
exec npm --prefix frontend run dev -- "$@"
