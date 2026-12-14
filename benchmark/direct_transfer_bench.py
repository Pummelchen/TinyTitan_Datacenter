#!/usr/bin/env python3
import argparse
import json
import subprocess
import time

BYTES = 1024 * 1024 * 1024


def main():
    parser = argparse.ArgumentParser(description="Time one direct 1 GiB node-to-node transfer")
    parser.add_argument("--protocol", choices=["rsync", "sftp"], required=True)
    parser.add_argument("--source", type=int, choices=range(1, 5), required=True)
    parser.add_argument("--destination", type=int, choices=range(1, 5), required=True)
    parser.add_argument("--network", choices=["ring", "lan", "direct"], default="ring")
    parser.add_argument("--destination-address")
    args = parser.parse_args()
    if args.source == args.destination:
        parser.error("source and destination must differ")

    source = f"/Users/node{args.source}/Downloads/TTDD/benchmarks/transfer-source-1g.bin"
    destination = f"/Users/node{args.destination}/Downloads/TTDD/benchmarks/transfer-destination-1g.bin"
    if args.destination_address:
        destination_host = args.destination_address
    elif args.network == "ring":
        destination_host = f"10.44.0.{args.destination}"
    elif args.network == "direct":
        parser.error("--destination-address is required for direct links")
    else:
        destination_host = f"node{args.destination}.local"
    host = f"node{args.destination}@{destination_host}"
    known_hosts = f"/Users/node{args.source}/Downloads/TTDD/config/known_hosts"
    ssh_options = (
        f"-o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes -o UserKnownHostsFile={known_hosts}"
    )
    if args.protocol == "rsync":
        command = (
            f"rsync -a --inplace --timeout=55 --contimeout=10 -e 'ssh {ssh_options}' {source} {host}:{destination}"
        )
    else:
        command = f"printf 'put {source} {destination}\\n' | sftp -b - {ssh_options} {host}"

    started = time.perf_counter()
    status = "ok"
    diagnostic = ""
    try:
        result = subprocess.run(
            ["ssh", f"node{args.source}@node{args.source}.local", command],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        diagnostic = (result.stdout + result.stderr)[-4000:]
        if result.returncode != 0:
            status = "failed"
    except subprocess.TimeoutExpired as error:
        status = "timeout"
        diagnostic = str(error)
    seconds = time.perf_counter() - started
    report = {
        "protocol": args.protocol,
        "source": f"node{args.source}",
        "destination": f"node{args.destination}",
        "network": args.network,
        "endpoint": host,
        "bytes": BYTES,
        "seconds": seconds,
        "mib_per_second": BYTES / seconds / (1024 * 1024),
        "gbit_per_second": BYTES * 8 / seconds / 1_000_000_000,
        "status": status,
        "diagnostic": diagnostic,
    }
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if status == "ok" else 1)


if __name__ == "__main__":
    main()
