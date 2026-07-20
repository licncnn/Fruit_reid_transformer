import argparse
import os
import socket
import sys
import time
from pathlib import Path

import paramiko


def log_line(handle, message):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    handle.write(f"[{timestamp}] {message}\n")
    handle.flush()
    print(message, flush=True)


def human_size(num_bytes):
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(num_bytes)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.2f}{unit}"
        value /= 1024


def main():
    parser = argparse.ArgumentParser(description="Resumable SFTP upload with progress logging.")
    parser.add_argument("--host", required=True)
    parser.add_argument("--user", required=True)
    parser.add_argument("--local", required=True)
    parser.add_argument("--remote", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument("--chunk-mb", type=int, default=8)
    parser.add_argument("--progress-seconds", type=int, default=10)
    args = parser.parse_args()

    password = os.environ.get("LEOPARD_SFTP_PASSWORD")
    if not password:
        raise RuntimeError("LEOPARD_SFTP_PASSWORD is not set")

    local_path = Path(args.local)
    if not local_path.exists():
        raise FileNotFoundError(local_path)

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    local_size = local_path.stat().st_size

    with log_path.open("a", encoding="utf-8") as log:
        log_line(log, f"local={local_path}")
        log_line(log, f"remote={args.user}@{args.host}:{args.remote}")
        log_line(log, f"local_size={local_size} ({human_size(local_size)})")

        transport = None
        sftp = None
        try:
            transport = paramiko.Transport((args.host, args.port))
            transport.banner_timeout = 30
            transport.auth_timeout = 30
            transport.sock.settimeout(30)
            transport.connect(username=args.user, password=password)
            transport.set_keepalive(30)
            sftp = paramiko.SFTPClient.from_transport(transport)

            remote_dir = os.path.dirname(args.remote)
            if remote_dir:
                try:
                    sftp.stat(remote_dir)
                except FileNotFoundError:
                    # Create nested directories one segment at a time.
                    current = ""
                    for part in remote_dir.strip("/").split("/"):
                        current += "/" + part
                        try:
                            sftp.stat(current)
                        except FileNotFoundError:
                            sftp.mkdir(current)

            try:
                remote_size = sftp.stat(args.remote).st_size
            except FileNotFoundError:
                remote_size = 0

            if remote_size > local_size:
                raise RuntimeError(
                    f"remote file is larger than local file: remote={remote_size}, local={local_size}"
                )
            if remote_size == local_size:
                log_line(log, "remote file already complete; skipping upload")
                return

            chunk_size = args.chunk_mb * 1024 * 1024
            started_at = time.time()
            last_progress = 0
            uploaded = remote_size
            log_line(log, f"resume_from={remote_size} ({human_size(remote_size)})")

            with local_path.open("rb") as local_file, sftp.file(args.remote, "ab") as remote_file:
                local_file.seek(remote_size)
                while True:
                    chunk = local_file.read(chunk_size)
                    if not chunk:
                        break
                    remote_file.write(chunk)
                    uploaded += len(chunk)

                    now = time.time()
                    if now - last_progress >= args.progress_seconds:
                        elapsed = max(now - started_at, 1e-6)
                        delta = uploaded - remote_size
                        speed = delta / elapsed
                        remaining = max(local_size - uploaded, 0)
                        eta = remaining / speed if speed > 0 else 0
                        percent = uploaded * 100.0 / local_size
                        log_line(
                            log,
                            "progress="
                            f"{percent:.2f}% "
                            f"{human_size(uploaded)}/{human_size(local_size)} "
                            f"speed={human_size(speed)}/s eta={eta / 60:.1f}min",
                        )

                        # Flush remote data periodically so the remote size reflects real progress.
                        remote_file.flush()
                        last_progress = now

                remote_file.flush()

            final_size = sftp.stat(args.remote).st_size
            log_line(log, f"final_remote_size={final_size} ({human_size(final_size)})")
            if final_size != local_size:
                raise RuntimeError(f"size mismatch: remote={final_size}, local={local_size}")

            log_line(log, "upload_complete")
        except (paramiko.SSHException, socket.error, OSError) as exc:
            log_line(log, f"upload_failed={type(exc).__name__}: {exc}")
            raise
        finally:
            if sftp is not None:
                sftp.close()
            if transport is not None:
                transport.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
