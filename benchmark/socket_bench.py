#!/usr/bin/env python3
import argparse
import json
import socket
import statistics
import struct
import time
from datetime import datetime, timezone

HEADER = struct.Struct("!Q")


def receive_exact(connection, size, buffer):
    view = memoryview(buffer)[:size]
    received = 0
    while received < size:
        count = connection.recv_into(view[received:])
        if count == 0:
            raise ConnectionError("peer closed the connection")
        received += count
    return view


def serve(port, bind):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((bind, port))
        listener.listen(1)
        connection, _ = listener.accept()
        with connection:
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            while True:
                header = receive_exact(connection, HEADER.size, bytearray(HEADER.size))
                size = HEADER.unpack(header)[0]
                if size == 0:
                    return
                payload = receive_exact(connection, size, bytearray(size))
                connection.sendall(HEADER.pack(size))
                connection.sendall(payload)


def run(host, port, bind, sizes, iterations):
    records = []
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if bind:
            connection.bind((bind, 0))
        connection.connect((host, port))
        for size in sizes:
            payload = bytes(size)
            for _ in range(min(20, iterations)):
                connection.sendall(HEADER.pack(size) + payload)
                receive_exact(connection, HEADER.size, bytearray(HEADER.size))
                receive_exact(connection, size, bytearray(size))
            samples = []
            for _ in range(iterations):
                start = time.perf_counter_ns()
                connection.sendall(HEADER.pack(size) + payload)
                receive_exact(connection, HEADER.size, bytearray(HEADER.size))
                receive_exact(connection, size, bytearray(size))
                samples.append((time.perf_counter_ns() - start) / 1_000)
            ordered = sorted(samples)
            records.append(
                {
                    "payload_bytes": size,
                    "iterations": iterations,
                    "rtt_us_median": statistics.median(samples),
                    "rtt_us_p95": ordered[int(0.95 * (len(ordered) - 1))],
                    "rtt_us_min": ordered[0],
                    "rtt_us_max": ordered[-1],
                }
            )
        connection.sendall(HEADER.pack(0))
    return {"server": host, "client_bind": bind, "transport": "TCP_NODELAY echo", "sizes": records}


def main():
    parser = argparse.ArgumentParser(description="Measure TTDD Thunderbolt request/reply costs")
    subparsers = parser.add_subparsers(dest="mode", required=True)
    server = subparsers.add_parser("server")
    server.add_argument("--bind", required=True)
    server.add_argument("--port", type=int, required=True)
    client = subparsers.add_parser("client")
    client.add_argument("--host", required=True)
    client.add_argument("--bind", default="")
    client.add_argument("--port", type=int, required=True)
    client.add_argument("--sizes", default="64,5120,10240,20480,102400,1048576")
    client.add_argument("--iterations", type=int, default=200)
    args = parser.parse_args()
    if args.mode == "server":
        serve(args.port, args.bind)
    else:
        sizes = [int(value) for value in args.sizes.split(",")]
        started = datetime.now(timezone.utc).isoformat()
        result = run(args.host, args.port, args.bind, sizes, args.iterations)
        result["started_utc"] = started
        result["finished_utc"] = datetime.now(timezone.utc).isoformat()
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
