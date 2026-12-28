#!/bin/sh
# Starts the game; diagnostics go to hcr_test.log.
cd "$(dirname "$0")" || exit 1
export LD_LIBRARY_PATH=/lib:/config/lib:/customer/lib:/mnt/SDCARD/.tmp_update/lib:/mnt/SDCARD/miyoo/lib:$LD_LIBRARY_PATH
LOG="hcr_test.log"

{
    echo "== device"
    uname -a
    cat /tmp/deviceModel /mnt/SDCARD/.tmp_update/onionVersion/version.txt 2>/dev/null
    echo
    grep -E "Hardware|BogoMIPS|Features" /proc/cpuinfo
    cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null
    echo "== memory before"
    cat /proc/meminfo
    cat /proc/swaps
    ls -l *.apk
    cat /sys/class/graphics/fb0/modes /sys/class/graphics/fb0/virtual_size 2>/dev/null
    echo "== run"
} > "$LOG" 2>&1

# Keep the log on the card even if the console has to be switched off.
( while :; do sleep 30; sync; done ) &
SYNC_PID=$!

# Finds the APK by content, whatever its name.
./hillclimb_wrapper . --data userdata --stats 600 >> "$LOG" 2>&1
echo "== exit code $?" >> "$LOG"

kill $SYNC_PID 2>/dev/null
dmesg 2>/dev/null | grep -iE "out of memory|oom|killed process" | tail -5 >> "$LOG"
sync
if [ -e /sys/class/gpio/gpio48/value ]; then
    echo 1 > /sys/class/gpio/gpio48/value
fi
