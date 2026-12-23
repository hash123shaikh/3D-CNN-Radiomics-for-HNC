#!/bin/bash
# Protocol v2: starts v2_queue.py if it is not running and training is unfinished. Called from cron every 15 minutes,
# so the queue also comes back after a reboot. Does nothing when work/v2/STOP exists or the queue is alive (its file
# lock is held). It never stops any process.
HERE="$(cd "$(dirname "$0")" && pwd)"; W="$HERE/../work"; PY="${PY:-$HOME/anaconda3/envs/hnc3d/bin/python}"
[ -e "$W/v2/STOP" ] && exit 0
tail -n 1 "$W/v2_queue.log" 2>/dev/null | grep -q "ALL DONE" && exit 0
flock -n "$W/v2/queue.lock" true || exit 0
cd "$HERE" || exit 1
echo "$(date '+%F %T') watchdog: queue was not running, starting it" >> "$W/v2_queue.log"
PYTHONNOUSERSITE=1 setsid nohup nice -n 10 "$PY" v2_queue.py >> "$W/v2_queue.log" 2>&1 < /dev/null &
