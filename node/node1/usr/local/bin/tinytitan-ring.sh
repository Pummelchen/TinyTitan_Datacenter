#!/bin/bash
PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
LOG=/var/log/tinytitan-ring.log
exec >>"$LOG" 2>&1
LOCK=/var/run/tinytitan-ring.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  exit 0
fi
trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT
NODE=node1
RANK=0
NEXT_IP=10.44.12.1
PREV_IP=10.44.41.1
NEXT_RANK=1
PREV_RANK=3
TTDD_BIN=/Users/node1/Downloads/TTDD/mistral-run/ttdd
echo "[$(date '+%F %T')] $NODE: applying TB ring (auto-detect)"
for i in $(seq 1 180); do
  /sbin/ifconfig en2 >/dev/null 2>&1 && /sbin/ifconfig en3 >/dev/null 2>&1 && break
  sleep 1
done
/sbin/ifconfig en2 mtu 9000 up 2>/dev/null || true
/sbin/ifconfig en3 mtu 9000 up 2>/dev/null || true
DETECT=""
for attempt in $(seq 1 12); do
  if DETECT=$("$TTDD_BIN" tb4-detect --rank "$RANK" --timeout-ms 8000 2>/dev/null) && [ -n "$DETECT" ]; then
    break
  fi
  DETECT=""
  sleep 1
done
PEER_EN2=$(printf '%s\n' "$DETECT" | awk '$1=="en2"{print $2}')
PEER_EN3=$(printf '%s\n' "$DETECT" | awk '$1=="en3"{print $2}')
EN2_IP=""
EN3_IP=""
assign_ip() {
  if [ "$1" = "$NEXT_RANK" ]; then echo "$NEXT_IP"; elif [ "$1" = "$PREV_RANK" ]; then echo "$PREV_IP"; fi
}
if [ -n "$PEER_EN2" ] && [ -n "$PEER_EN3" ]; then
  EN2_IP=$(assign_ip "$PEER_EN2")
  EN3_IP=$(assign_ip "$PEER_EN3")
fi
if [ -z "$EN2_IP" ] || [ -z "$EN3_IP" ]; then
  echo "[$(date '+%F %T')] $NODE: auto-detect failed (en2=${PEER_EN2:-?} en3=${PEER_EN3:-?}); using static fallback"
  EN2_IP="$PREV_IP"
  EN3_IP="$NEXT_IP"
else
  echo "[$(date '+%F %T')] $NODE: detected en2->rank$PEER_EN2, en3->rank$PEER_EN3 (en2=$EN2_IP en3=$EN3_IP)"
fi
/sbin/ifconfig en2 down 2>/dev/null || true
/sbin/ifconfig en3 down 2>/dev/null || true
sleep 1
for net in 10.44.12.0 10.44.23.0 10.44.34.0 10.44.41.0; do
  /sbin/route -n delete -net "$net" -netmask 255.255.255.252 2>/dev/null || true
done
for host in 10.44.0.1 10.44.0.2 10.44.0.3 10.44.0.4; do
  /sbin/route -n delete -host "$host" 2>/dev/null || true
done
/sbin/ifconfig en2 inet "$EN2_IP" netmask 255.255.255.252 mtu 9000 up || true
/sbin/ifconfig en3 inet "$EN3_IP" netmask 255.255.255.252 mtu 9000 up || true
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
echo "[$(date '+%F %T')] $NODE: done"
