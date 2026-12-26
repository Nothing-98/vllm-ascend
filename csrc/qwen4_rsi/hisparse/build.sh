#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p lib
for name in hnd gather29 mirror29 prep29 tail29; do
    bash "src/$name.sh"
done
