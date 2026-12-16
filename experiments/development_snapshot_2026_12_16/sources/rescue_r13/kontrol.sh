#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
bash run.sh --test
bash run.sh --audit
bash run.sh --plan --resume-from blind-c826c5a0dca7
