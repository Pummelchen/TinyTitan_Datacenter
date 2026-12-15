#!/bin/bash
PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
LOG=/var/log/tinytitan-ring.log
exec >>"$LOG" 2>&1
echo "[$(date '+%F %T')] node1: applying TB ring"
for i in $(seq 1 180); do
  /sbin/ifconfig en2 >/dev/null 2>&1 && /sbin/ifconfig en3 >/dev/null 2>&1 && break
  sleep 1
done
/sbin/ifconfig en2 inet 10.44.41.1 netmask 255.255.255.252 mtu 9000 up || true
/sbin/ifconfig en3 inet 10.44.12.1 netmask 255.255.255.252 mtu 9000 up || true
/sbin/ifconfig lo0 alias 10.44.0.1 netmask 255.255.255.255 2>/dev/null || true
/usr/sbin/sysctl -w net.inet.ip.forwarding=1 || true
/usr/sbin/sysctl -w net.inet.ip.check_interface=0 || true
/usr/sbin/sysctl -w net.inet.tcp.tso=1 || true
/usr/sbin/sysctl -w net.inet.tcp.path_mtu_discovery=0 || true
/sbin/route -n add -host 10.44.0.2 10.44.12.2 2>/dev/null || true
/sbin/route -n add -host 10.44.0.4 10.44.41.2 2>/dev/null || true
/sbin/route -n add -host 10.44.0.3 10.44.12.2 2>/dev/null || true
/sbin/route -n add -net 10.44.23.0 -netmask 255.255.255.252 10.44.12.2 2>/dev/null || true
/sbin/route -n add -net 10.44.34.0 -netmask 255.255.255.252 10.44.41.2 2>/dev/null || true
echo "[$(date '+%F %T')] node1: done"
