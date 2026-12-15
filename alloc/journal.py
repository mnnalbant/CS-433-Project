"""
The persistent, team-wide spend journal of the allocation study.

One JSON document (journal.json) in a directory that every machine and session of the team shares (e.g. a Google
Drive folder). It records, for every training job: its reservation, every attempt (host, pid, start step, progress
seen, charged FLOPs, exit status, logs), restarts, and the reconciliation of its checkpoint; plus probes, external
spend recorded by hand, and evaluation/data-prep resource use (never charged to the training budget).

Safety properties
  * Atomic writes: write a temp file in the same directory, fsync, os.replace; the previous revision is kept as
    journal.prev.json and every mutation is appended to events.jsonl (audit trail).
  * One writer at a time: a short critical section guarded by an O_CREAT|O_EXCL lock file (stale after 120 s), and
    a long-lived LEASE for the duration of a training job (heartbeat; expires after lease_ttl_seconds). A second
    launcher (another notebook, a rerun cell, a teammate) is refused while a live lease exists.
    Limitation: O_EXCL and rename are atomic on local disks; on network/FUSE filesystems (Google Drive) they are
    best-effort across machines, so the team must still agree to run ONE launcher at a time. The revision counter
    detects lost updates (a write whose base revision is stale is refused).
  * Conservative charging: an attempt is charged its whole remaining reservation (+1 in-flight step) the moment it
    starts; the charge is lowered to the measured work only when the work can be established (clean exit with a
    terminal checkpoint, or progress evidence from the heartbeat after a crash).
"""

import os
import json
import time
import uuid
import socket
import shutil
from contextlib import contextmanager
from datetime import datetime, timezone

JOURNAL_VERSION = 1
LOCK_STALE_SECONDS = 120


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def host_id():
    return f"{socket.gethostname()}:{os.getpid()}"


class JournalError(RuntimeError):
    pass


class Journal:
    def __init__(self, directory):
        self.dir = os.path.abspath(directory)
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, "journal.json")
        self.prev_path = os.path.join(self.dir, "journal.prev.json")
        self.events_path = os.path.join(self.dir, "events.jsonl")
        self.lock_path = os.path.join(self.dir, "journal.lock")

    # ------------------------------------------------------------------ io
    def exists(self):
        return os.path.exists(self.path)

    def read(self):
        if not self.exists():
            raise JournalError(f"No journal at {self.path}: run `python -m alloc.plan --init-journal {self.dir}` first")
        with open(self.path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _write(self, data):
        tmp = f"{self.path}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, sort_keys=False)
            f.flush()
            os.fsync(f.fileno())
        if self.exists():
            shutil.copy2(self.path, self.prev_path)
        os.replace(tmp, self.path)
        try:  # make the rename durable where the filesystem supports it
            fd = os.open(self.dir, os.O_RDONLY)
            os.fsync(fd)
            os.close(fd)
        except OSError:
            pass

    def event(self, kind, **info):
        rec = {"at": now_iso(), "host": host_id(), "event": kind, **info}
        with open(self.events_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())

    # ------------------------------------------------------------------ locking
    @contextmanager
    def lock(self, timeout=60):
        t0 = time.time()
        while True:
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, json.dumps({"holder": host_id(), "at": time.time()}).encode())
                os.close(fd)
                break
            except FileExistsError:
                try:
                    age = time.time() - os.path.getmtime(self.lock_path)
                except FileNotFoundError:
                    continue
                if age > LOCK_STALE_SECONDS:
                    self.event("stale_lock_broken", age_seconds=round(age))
                    try:
                        os.remove(self.lock_path)
                    except FileNotFoundError:
                        pass
                    continue
                if time.time() - t0 > timeout:
                    raise JournalError(f"Journal lock {self.lock_path} is held (age {age:.0f}s). Another launcher is writing.")
                time.sleep(0.5)
        try:
            yield
        finally:
            try:
                os.remove(self.lock_path)
            except FileNotFoundError:
                pass

    @contextmanager
    def transaction(self):
        """Read-modify-write under the lock; refuses lost updates (revision check)."""
        with self.lock():
            data = self.read()
            base_rev = data["revision"]
            yield data
            on_disk = self.read()
            if on_disk["revision"] != base_rev:
                raise JournalError(f"Journal changed underneath us (rev {base_rev} -> {on_disk['revision']}): concurrent writer")
            data["revision"] = base_rev + 1
            data["updated_at"] = now_iso()
            self._write(data)

    # ------------------------------------------------------------------ creation
    def create(self, header):
        with self.lock():
            if self.exists():
                raise JournalError(f"Journal already exists at {self.path}")
            data = {"journal_version": JOURNAL_VERSION, "revision": 0, "created_at": now_iso(), "updated_at": now_iso(),
                    **header, "topology": None, "frozen": {}, "jobs": {}, "probes": [], "external": [],
                    "resources": [], "lease": None, "winner": None}
            self._write(data)
        self.event("journal_created", header={k: header[k] for k in header if k != "plan"})
        return data


# ---------------------------------------------------------------------- lease helpers (operate on journal dicts)

def lease_live(data, now=None):
    lease = data.get("lease")
    if not lease:
        return False
    now = time.time() if now is None else now
    return now - float(lease["heartbeat"]) < float(lease["ttl"])


def take_lease(data, holder, job_id, ttl):
    if lease_live(data) and data["lease"]["holder"] != holder:
        l = data["lease"]
        raise JournalError(f"Another launcher holds the lease: {l['host']} running {l['job']} (heartbeat "
                           f"{time.time() - l['heartbeat']:.0f}s ago, ttl {l['ttl']}s). Refusing to start a second writer.")
    data["lease"] = {"holder": holder, "host": host_id(), "job": job_id, "acquired": time.time(),
                     "heartbeat": time.time(), "ttl": ttl}


def drop_lease(data, holder):
    if data.get("lease") and data["lease"]["holder"] == holder:
        data["lease"] = None
