#!/usr/bin/env python3
import argparse
import json
import pathlib
import shlex
import subprocess
import time

TOPOLOGY_PATH = pathlib.Path(__file__).resolve().parent / "topology.json"


def load_topology():
    with TOPOLOGY_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def destination_link_address(topology, source_index, destination_index):
    """Return the destination's Thunderbolt address on the link shared with source."""
    nodes = topology["nodes"]
    source_node = f"node{source_index}"
    destination_node = f"node{destination_index}"
    if source_node not in nodes or destination_node not in nodes:
        raise ValueError(f"topology has no {source_node} or {destination_node}")
    source_prefixes = {
        address.rsplit(".", 1)[0]
        for key in ("tb_previous", "tb_next")
        for address in [nodes[source_node].get(key)]
        if address
    }
    matches = [
        address
        for key in ("tb_previous", "tb_next")
        for address in [nodes[destination_node].get(key)]
        if address and address.rsplit(".", 1)[0] in source_prefixes
    ]
    matches = list(dict.fromkeys(matches))
    if len(matches) != 1:
        raise ValueError(
            f"topology has no unique direct link between {source_node} and {destination_node}"
        )
    return matches[0]


def metadata_command(path):
    quoted = shlex.quote(path)
    return (
        f"printf 'SHA256='; shasum -a 256 {quoted} && "
        f"printf 'SIZE=' && stat -f %z {quoted}"
    )


def parse_metadata(output):
    values = {}
    for line in output.splitlines():
        key, separator, value = line.strip().partition("=")
        if separator and key in ("SHA256", "SIZE"):
            values[key] = value.split()[0] if value.split() else ""
    if "SHA256" not in values or "SIZE" not in values:
        raise ValueError(f"could not parse metadata: {output!r}")
    if len(values["SHA256"]) != 64 or any(c not in "0123456789abcdef" for c in values["SHA256"]):
        raise ValueError(f"invalid SHA-256 in metadata: {values['SHA256']!r}")
    return values["SHA256"], int(values["SIZE"])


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

    source_local = f"node{args.source}@node{args.source}.local"
    source_path = f"/Users/node{args.source}/Downloads/TTDD/benchmarks/transfer-source-1g.bin"
    destination_path = (
        f"/Users/node{args.destination}/Downloads/TTDD/benchmarks/transfer-destination-1g.bin"
    )
    if args.network in ("ring", "direct"):
        topology = load_topology()
        try:
            link_address = destination_link_address(topology, args.source, args.destination)
        except ValueError as error:
            parser.error(str(error))
        if args.destination_address and args.destination_address != link_address:
            parser.error(
                f"--destination-address {args.destination_address} is not the {args.network} "
                f"link address {link_address} for node{args.destination}"
            )
        destination_host = link_address
    elif args.destination_address:
        destination_host = args.destination_address
    else:
        destination_host = f"node{args.destination}.local"
    host = f"node{args.destination}@{destination_host}"
    known_hosts = f"/Users/node{args.source}/Downloads/TTDD/config/known_hosts"
    ssh_options = (
        f"-o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes "
        f"-o UserKnownHostsFile={known_hosts}"
    )
    if args.protocol == "rsync":
        command = (
            f"rsync -a --ignore-times --inplace --timeout=55 --contimeout=10 "
            f"-e 'ssh {ssh_options}' {shlex.quote(source_path)} "
            f"{shlex.quote(host + ':' + destination_path)}"
        )
    else:
        command = (
            f"printf 'put %s %s\\n' {shlex.quote(source_path)} "
            f"{shlex.quote(destination_path)} | sftp -b - {ssh_options} {shlex.quote(host)}"
        )

    status = "ok"
    diagnostic = ""
    source_sha = source_bytes = None
    destination_sha = destination_bytes = None
    verified = False

    def remote(script, timeout):
        return subprocess.run(
            ["ssh", source_local, script],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    try:
        source_result = remote(metadata_command(source_path), timeout=30)
        if source_result.returncode != 0:
            raise RuntimeError(
                f"source metadata failed ({source_result.returncode}): "
                f"{(source_result.stdout + source_result.stderr)[-1000:]}"
            )
        source_sha, source_bytes = parse_metadata(source_result.stdout)
    except (subprocess.TimeoutExpired, OSError, ValueError, RuntimeError) as error:
        status = "source_failed"
        diagnostic = str(error)

    started = None
    if status == "ok":
        started = time.perf_counter()
        try:
            result = remote(command, timeout=60)
            diagnostic = (result.stdout + result.stderr)[-4000:]
            if result.returncode != 0:
                status = "failed"
        except subprocess.TimeoutExpired as error:
            status = "timeout"
            diagnostic = str(error)
        seconds = time.perf_counter() - started
    else:
        seconds = 0.0

    if status == "ok":
        try:
            destination_metadata = metadata_command(destination_path)
            destination_ssh = (
                f"ssh {ssh_options} {shlex.quote(host)} {shlex.quote(destination_metadata)}"
            )
            destination_result = remote(destination_ssh, timeout=30)
            if destination_result.returncode != 0:
                raise RuntimeError(
                    f"destination metadata failed ({destination_result.returncode}): "
                    f"{(destination_result.stdout + destination_result.stderr)[-1000:]}"
                )
            destination_sha, destination_bytes = parse_metadata(destination_result.stdout)
        except (subprocess.TimeoutExpired, OSError, ValueError, RuntimeError) as error:
            status = "verification_failed"
            diagnostic = f"{diagnostic}\n{error}".strip()

    if status == "ok":
        verified = (
            source_bytes is not None
            and source_bytes > 0
            and source_bytes == destination_bytes
            and source_sha == destination_sha
        )
        if not verified:
            status = "verification_failed"
            diagnostic = (
                f"{diagnostic}\n"
                f"source size={source_bytes} sha256={source_sha}; "
                f"destination size={destination_bytes} sha256={destination_sha}"
            ).strip()

    measured_bytes = source_bytes if verified else 0
    throughput_bytes = measured_bytes if status == "ok" and seconds > 0 else 0
    report = {
        "protocol": args.protocol,
        "source": f"node{args.source}",
        "destination": f"node{args.destination}",
        "network": args.network,
        "endpoint": host,
        "bytes": measured_bytes,
        "expected_bytes": 1024 * 1024 * 1024,
        "source_bytes": source_bytes,
        "destination_bytes": destination_bytes,
        "source_sha256": source_sha,
        "destination_sha256": destination_sha,
        "verified": verified,
        "seconds": seconds,
        "mib_per_second": throughput_bytes / seconds / (1024 * 1024) if seconds > 0 else 0.0,
        "gbit_per_second": throughput_bytes * 8 / seconds / 1_000_000_000 if seconds > 0 else 0.0,
        "status": status,
        "diagnostic": diagnostic,
    }
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if status == "ok" else 1)


if __name__ == "__main__":
    main()
