#!/bin/sh
# 从局域网路由器的 HTTP Date 头设置系统时间（不依赖 UDP 123 / 外网 NTP）
# 路由器 IP 变化时修改 ROUTER_URL
ROUTER_URL=http://192.168.10.1/

for i in $(seq 20); do
    d=$(curl -sI -m 3 "$ROUTER_URL" | tr -d '\r' | sed -n 's/^[Dd]ate: //p')
    if [ -n "$d" ] && date -u -s "$d" >/dev/null 2>&1; then
        hwclock -w >/dev/null 2>&1 || true
        echo "system time set from router: $d"
        exit 0
    fi
    sleep 3
done

echo "router Date unavailable, keep current time" >&2
exit 0
