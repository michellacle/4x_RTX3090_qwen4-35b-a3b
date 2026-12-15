#!/usr/bin/env bash
# serve.sh — manual (non-systemd) use of Qwen4-35B-A3B on 4x RTX 3090, with benchmark.
#
# usage: serve.sh <start|stop|restart|status|logs|bench> [name]
#
#   start    start the current profile; servers keep running after Ctrl-C
#            (backgrounded by daemon.sh). For boot-persistent serving use the
#            systemd unit instead (install.sh systemd).
#   stop     stop the profile's servers
#   restart  stop + start
#   status   unit + servers + health + GPUs + RAM
#   logs     tail -f the server log (default: first server of the profile)
#   bench    quick benchmark (bench.py) against every port of the profile
#
# env: PROFILE [general], FORCE [0], and anything daemon.sh accepts.
#
# Examples:
#   ./serve.sh start
#   ./serve.sh bench
#   PROFILE=long1m ./serve.sh start
#   FORCE=1 ./serve.sh start        # bypass busy-GPU guard — never while training
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
sub=${1:-status}
[ $# -gt 0 ] && shift

case "$sub" in
  start | stop | restart | status)
    exec bash "$HERE/daemon.sh" "$sub"
    ;;
  logs)
    name=${1:-}
    if [ -z "$name" ]; then
      case "${PROFILE:-general}" in
        tp2x2) name=qwen4-w4a16-a ;;
        *) name=qwen4-w4a16 ;;
      esac
    fi
    exec tail -f "$HERE/logs/$name.log"
    ;;
  bench)
    ports=()
    case "${PROFILE:-general}" in
      tp2x2)
        ports+=("${PORT_A:-8020}" "${PORT_B:-8021}") ;;
      *)
        ports+=("${PORT:-8020}") ;;
    esac
    rc=0
    for p in "${ports[@]}"; do
      echo "=============================================================="
      echo " bench on 127.0.0.1:$p (profile ${PROFILE:-general})"
      echo "=============================================================="
      python3 "$HERE/bench.py" --port "$p" || rc=1
    done
    exit "$rc"
    ;;
  *)
    echo "usage: serve.sh <start|stop|restart|status|logs|bench> [name]"; exit 2 ;;
esac
