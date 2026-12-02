#!/usr/bin/env bash
# 本地构建演示入口。
# -P：不把 cwd/脚本目录注入 sys.path（防止误载同名模块）；
# 显式 PYTHONPATH 只指向本仓库代码。不用 -I，因为 -I 隐含 -E 会
# 连 PYTHONPATH 一起忽略。
set -euo pipefail
cd "$(dirname "$0")"
PYTHONPATH="$PWD" exec python3 -P -m mab.demo "$@"
