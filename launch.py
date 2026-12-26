r"""
Unified single-command launcher for Market Intelligence AI (Backend + Frontend).

Starts FastAPI (backend) and Next.js (frontend) together in one process group,
wires NEXT_PUBLIC_API_URL / NEXT_PUBLIC_WS_URL automatically, waits for both
endpoints to report healthy, streams prefixed logs, and stops both cleanly on exit.

Usage:
    python launch.py
    .\start.bat
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Dict, Optional, Sequence

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
FRONTEND_DIR = ROOT_DIR / "frontend"


def resolve_python_executable() -> str:
    """Prefer the backend virtualenv Python interpreter when present."""
    candidates = [
        BACKEND_DIR / ".venv" / "Scripts" / "python.exe",
        BACKEND_DIR / ".venv" / "bin" / "python",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def resolve_npm_executable() -> str:
    """Resolve npm binary safely across Windows (.cmd) and POSIX."""
    for name in ("npm.cmd", "npm"):
        resolved = shutil.which(name)
        if resolved:
            return resolved
    raise FileNotFoundError("npm executable was not found on PATH. Install Node.js 18+ first.")


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def is_port_in_use(host: str, port: int) -> bool:
    """Return True if a TCP service is already listening on IPv4 or IPv6 loopback."""
    hosts = [host]
    if host in ("127.0.0.1", "localhost"):
        hosts = ["127.0.0.1", "::1"]
    for candidate in hosts:
        family = socket.AF_INET6 if ":" in candidate else socket.AF_INET
        try:
            with socket.socket(family, socket.SOCK_STREAM) as sock:
                sock.settimeout(0.5)
                if sock.connect_ex((candidate, port)) == 0:
                    return True
        except OSError:
            continue
    return False


def _stream_output(name: str, pipe, stop_event: threading.Event) -> None:
    """Forward child stdout/stderr lines with a consistent service prefix."""
    try:
        for raw_line in iter(pipe.readline, ""):
            if not raw_line:
                break
            line = raw_line.rstrip("\r\n")
            if line:
                try:
                    print(f"[{name}] {line}", flush=True)
                except UnicodeEncodeError:
                    # Keep draining Next output on legacy Windows consoles.
                    print(f"[{name}] {line}".encode("ascii", "backslashreplace").decode(), flush=True)
            if stop_event.is_set():
                break
    except ValueError:
        pass
    finally:
        try:
            pipe.close()
        except Exception:
            pass


def _terminate_tree(proc: subprocess.Popen[str]) -> None:
    """Terminate a child process and its full descendant process tree."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def _get_listening_processes(port: int) -> list[dict[str, object]]:
    """Inspect processes currently listening on the given TCP port."""
    if os.name == "nt":
        ps_cmd = (
            f"$pids = Get-NetTCPConnection -LocalPort {int(port)} -State Listen "
            "-ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique; "
            "if ($pids) { "
            "$items = foreach ($p in $pids) { "
            "Get-CimInstance Win32_Process -Filter \"ProcessId=$p\" "
            "| Select-Object ProcessId, Name, CommandLine "
            "}; "
            "@($items) | ConvertTo-Json -Compress "
            "}"
        )
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            check=False,
        )
        raw = (res.stdout or "").strip()
        if not raw:
            return []
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else [parsed]

    lsof_exe = shutil.which("lsof")
    if not lsof_exe:
        return []
    res = subprocess.run(
        [lsof_exe, f"-tiTCP:{int(port)}", "-sTCP:LISTEN"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    items: list[dict[str, object]] = []
    for tok in (res.stdout or "").split():
        try:
            pid = int(tok)
        except ValueError:
            continue
        ps_res = subprocess.run(
            ["ps", "-p", str(pid), "-o", "comm=,args="],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        line = (ps_res.stdout or "").strip()
        parts = line.split(None, 1)
        items.append({
            "ProcessId": pid,
            "Name": parts[0] if parts else "",
            "CommandLine": parts[1] if len(parts) > 1 else line,
        })
    return items


def _is_workspace_service(proc_info: dict[str, object], kind: str) -> bool:
    """Return True only when the listening process clearly belongs to this app."""
    name = str(proc_info.get("Name") or "").lower()
    cmd = str(proc_info.get("CommandLine") or "").lower()
    if kind == "backend":
        return ("uvicorn" in cmd and "main:app" in cmd) or (str(BACKEND_DIR).lower() in cmd and "python" in name)
    return (
        str(FRONTEND_DIR).lower() in cmd
        or "start-server.js" in cmd
        or "next-server" in cmd
    ) and ("node" in name or "next" in cmd)


def _free_existing_workspace_port(port: int, kind: str) -> bool:
    """Stop any stale workspace backend/frontend instance holding `port`."""
    try:
        owners = _get_listening_processes(port)
    except Exception as exc:
        print(f"[launcher] Could not inspect listener on port {port} ({kind}): {exc}", file=sys.stderr)
        return False

    stopped_any = False
    for owner in owners:
        pid = int(owner.get("ProcessId") or 0)
        if pid <= 0 or pid == os.getpid():
            continue
        if not _is_workspace_service(owner, kind):
            print(
                f"Error: Port {port} ({kind}) is held by an unrelated process "
                f"PID {pid} ({owner.get('Name')}). Stop it or choose a different port.",
                file=sys.stderr,
            )
            return False
        print(f"[launcher] Stopping previous {kind} instance (PID {pid}) on port {port}...", flush=True)
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            os.kill(pid, signal.SIGTERM)
        stopped_any = True

    if not stopped_any:
        return not is_port_in_use("127.0.0.1", port)

    deadline = time.monotonic() + 6.0
    while time.monotonic() < deadline:
        if not is_port_in_use("127.0.0.1", port):
            return True
        time.sleep(0.2)
    return not is_port_in_use("127.0.0.1", port)


def _http_ready(url: str, timeout: float = 20.0) -> bool:
    """Check directly (without OS/env proxy) whether an endpoint returns 2xx/3xx."""
    try:
        with _NO_PROXY_OPENER.open(url, timeout=timeout) as resp:
            return 200 <= int(resp.status) < 400
    except Exception:
        return False


def build_commands(
    backend_port: int,
    frontend_port: int,
    mode: str,
) -> tuple[Sequence[str], Sequence[str], Dict[str, str]]:
    """Build deterministic backend and frontend commands plus shared frontend env."""
    py_exe = resolve_python_executable()
    npm_exe = resolve_npm_executable()

    backend_cmd = [
        py_exe,
        "-m",
        "uvicorn",
        "main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(backend_port),
    ]
    if mode == "dev":
        frontend_cmd = [npm_exe, "run", "dev", "--", "--port", str(frontend_port)]
    else:
        # `output: "standalone"` uses the generated server.js, which reads PORT
        # and HOSTNAME from the environment instead of accepting Next CLI flags.
        frontend_cmd = [npm_exe, "run", "start"]

    frontend_env = os.environ.copy()
    frontend_env["NEXT_PUBLIC_API_URL"] = f"http://127.0.0.1:{backend_port}"
    frontend_env["NEXT_PUBLIC_WS_URL"] = f"ws://127.0.0.1:{backend_port}"
    frontend_env["PORT"] = str(frontend_port)
    frontend_env["HOSTNAME"] = "127.0.0.1"
    return backend_cmd, frontend_cmd, frontend_env


def run_unified(
    backend_port: int = 8000,
    frontend_port: int = 3000,
    mode: str = "dev",
    open_browser: bool = False,
    replace_existing: bool = True,
) -> int:
    """Launch backend and frontend together, monitor health, and clean up on exit."""
    if not BACKEND_DIR.is_dir() or not FRONTEND_DIR.is_dir():
        print("Error: Run launch.py from the project root containing backend/ and frontend/.", file=sys.stderr)
        return 1

    busy = []
    for port, kind in ((backend_port, "backend"), (frontend_port, "frontend")):
        if is_port_in_use("127.0.0.1", port):
            if replace_existing and _free_existing_workspace_port(port, kind):
                continue
            if is_port_in_use("127.0.0.1", port):
                busy.append(f"127.0.0.1:{port} ({kind})")
    if busy:
        print(
            f"Error: Port(s) already in use: {', '.join(busy)}. "
            "Stop existing servers first or choose --backend-port / --frontend-port.",
            file=sys.stderr,
        )
        return 1

    backend_cmd, frontend_cmd, frontend_env = build_commands(backend_port, frontend_port, mode)
    backend_env = os.environ.copy()
    backend_env.setdefault("PYTHONUNBUFFERED", "1")

    print("=" * 60, flush=True)
    print("Market Intelligence AI — Unified Launch", flush=True)
    print(f"Dashboard : http://localhost:{frontend_port}", flush=True)
    print(f"Backend   : http://127.0.0.1:{backend_port}", flush=True)
    print(f"API Docs  : http://127.0.0.1:{backend_port}/docs", flush=True)
    print(f"Mode      : {mode} (Press Ctrl+C to stop both services)", flush=True)
    print("=" * 60, flush=True)

    stop_event = threading.Event()
    procs: list[tuple[str, subprocess.Popen[str]]] = []

    def _handle_sig(_signum: int, _frame: Optional[object]) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    try:
        backend_proc = subprocess.Popen(
            backend_cmd,
            cwd=str(BACKEND_DIR),
            env=backend_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        procs.append(("backend", backend_proc))

        frontend_proc = subprocess.Popen(
            frontend_cmd,
            cwd=str(FRONTEND_DIR),
            env=frontend_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        procs.append(("frontend", frontend_proc))

        threads = [
            threading.Thread(target=_stream_output, args=(label, proc.stdout, stop_event), daemon=True)
            for label, proc in procs
            if proc.stdout is not None
        ]
        for t in threads:
            t.start()

        announced_ready = False
        backend_health_url = f"http://127.0.0.1:{backend_port}/health"
        frontend_url = f"http://localhost:{frontend_port}/"
        print("[launcher] Waiting for backend and frontend initialization...", flush=True)

        while not stop_event.is_set():
            for label, proc in procs:
                rc = proc.poll()
                if rc is not None:
                    print(f"[launcher] {label} exited with code {rc}; shutting down remaining service.", flush=True)
                    stop_event.set()
                    return rc

            if (
                not announced_ready
                and is_port_in_use("127.0.0.1", backend_port)
                and is_port_in_use("127.0.0.1", frontend_port)
                and _http_ready(backend_health_url, timeout=3.0)
                and _http_ready(frontend_url, timeout=35.0)
            ):
                announced_ready = True
                print(
                    f"[launcher] READY -> Open http://localhost:{frontend_port} "
                    f"(API http://127.0.0.1:{backend_port})",
                    flush=True,
                )
                if open_browser:
                    webbrowser.open(frontend_url)

            time.sleep(0.5)
        return 0
    finally:
        stop_event.set()
        for _, proc in reversed(procs):
            _terminate_tree(proc)
        print("[launcher] Both backend and frontend stopped.", flush=True)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch Backend + Frontend with one command.")
    parser.add_argument("--backend-port", type=int, default=8000, help="FastAPI port (default: 8000)")
    parser.add_argument("--frontend-port", type=int, default=3000, help="Next.js port (default: 3000)")
    parser.add_argument("--mode", choices=("dev", "prod"), default="dev", help="Next.js mode (default: dev)")
    parser.add_argument("--open", action="store_true", help="Open dashboard in browser once ready")
    parser.add_argument(
        "--no-replace",
        action="store_true",
        help="Fail instead of stopping existing backend/frontend instances on those ports",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    ns = parse_args()
    raise SystemExit(
        run_unified(
            backend_port=ns.backend_port,
            frontend_port=ns.frontend_port,
            mode=ns.mode,
            open_browser=ns.open,
            replace_existing=not ns.no_replace,
        )
    )
