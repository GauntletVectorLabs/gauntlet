"""Durable job queue for the gate, selected by URL.

    sqlite:///gate.db          one node: API and workers share a file (relative path)
    sqlite:////var/lib/gate.db the same, absolute path
    redis://host:6379/0        many nodes: API pods and worker pods share a Redis

Both backends give the same guarantees, the classic "at-least-once with leases" contract:

  * enqueue is durable once it returns: the job and its uploaded tarball are stored together.
  * claim hands a job to exactly one worker and starts a *lease* (visibility timeout). A live
    worker extends the lease with heartbeat(); a dead worker's lease expires and reap() puts the
    job back (or, after max_attempts claims, moves it to the dead-letter state).
  * complete() and fail() only succeed for the current lease holder, so a slow worker whose
    lease was reclaimed cannot overwrite the result of the worker that took over.
  * fail(retry=True) requeues with exponential backoff until max_attempts, then dead-letters.

Job states: queued -> running -> done, or -> dead (retries exhausted). A dead job still gets
a report (QUARANTINE, reason dead-letter), written by the worker that dead-lettered it.

The queue also keeps monotonic counters for /metrics (jobs by decision, SLA misses, a duration
histogram) in the same transaction as complete(), so counts survive restarts and purges and
every API replica reports the same cluster-wide numbers.

SQLite backend: WAL journal (readers never block the writer), BEGIN IMMEDIATE for every state
change (takes the write lock up front, so two workers cannot both read "queued" and both
claim), a busy timeout so contending processes wait instead of failing. Safe for many
processes on one host; not for network filesystems.

Redis backend (needs redis-py and Redis >= 6.2): the reliable-queue pattern. Each state change
is one Lua script, which Redis runs atomically:

    pending (list) --LMOVE--> processing (list) + leases (zset: id -> lease expiry)
    complete:   remove from processing and leases, store the report, bump counters
    reap:       expired leases -> back to pending, or to dead after max_attempts
    fail:       delayed (zset: id -> retry time) -> pending when due

Scripts compute job keys from ids, so Redis Cluster is not supported (use a single primary,
optionally with replicas or Sentinel). Job hashes expire `result_ttl_s` after completion.
"""

import json
import os
import sqlite3
import threading
import time

DURATION_BUCKETS = (0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0)
DEFAULT_QUEUE_URL = "sqlite:///gauntlet-gate.db"
FINAL = ("done", "dead")


class Job:
    """A claimed job: what a worker needs to run it."""

    __slots__ = ("id", "payload", "attempts", "max_attempts", "submitted_at")

    def __init__(self, id, payload, attempts, max_attempts, submitted_at):
        self.id, self.payload, self.attempts = id, payload, int(attempts)
        self.max_attempts, self.submitted_at = int(max_attempts), float(submitted_at)

    def __repr__(self):
        return "Job({}, attempt {}/{})".format(self.id, self.attempts, self.max_attempts)


def redact_url(url):
    """Drop credentials from a URL before it is logged or shown."""
    if "@" in url and "://" in url:
        scheme, rest = url.split("://", 1)
        return "{}://***@{}".format(scheme, rest.rsplit("@", 1)[1])
    return url


def open_queue(url=None, **kwargs):
    url = url or os.environ.get("GAUNTLET_GATE_QUEUE") or DEFAULT_QUEUE_URL
    if url.startswith("sqlite:///"):
        path = url[len("sqlite:///"):]
        if not path or path == ":memory:":
            raise ValueError("sqlite queue needs a file path (several processes share it)")
        return SQLiteQueue(path, **kwargs)
    if url.startswith(("redis://", "rediss://", "unix://")):
        return RedisQueue(url, **kwargs)
    raise ValueError("unsupported queue URL {!r}: use sqlite:///path.db or redis://host:6379/0".format(
        redact_url(url)))


def _buckets_for(duration_s):
    return [str(b) for b in DURATION_BUCKETS if duration_s <= b] + ["+Inf"]


# ============================================================================ SQLite

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id            TEXT PRIMARY KEY,
    status        TEXT NOT NULL,
    payload       TEXT NOT NULL,
    attempts      INTEGER NOT NULL DEFAULT 0,
    max_attempts  INTEGER NOT NULL,
    available_at  REAL NOT NULL,
    submitted_at  REAL NOT NULL,
    started_at    REAL,
    finished_at   REAL,
    lease_owner   TEXT,
    lease_expires REAL,
    decision      TEXT,
    report        TEXT,
    last_error    TEXT
);
CREATE INDEX IF NOT EXISTS jobs_ready ON jobs(status, submitted_at);
CREATE INDEX IF NOT EXISTS jobs_lease ON jobs(status, lease_expires);
CREATE TABLE IF NOT EXISTS blobs (job_id TEXT PRIMARY KEY, data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS counters (name TEXT PRIMARY KEY, value REAL NOT NULL);
"""

_COLUMNS = ("id", "status", "payload", "attempts", "max_attempts", "available_at", "submitted_at", "started_at",
            "finished_at", "lease_owner", "lease_expires", "decision", "report", "last_error")


class SQLiteQueue:
    backend = "sqlite"

    def __init__(self, path, max_attempts=3, clock=time.time, busy_timeout_s=30.0):
        self.path = os.path.abspath(path)
        self.max_attempts = int(max_attempts)
        self.clock = clock
        self.busy_timeout_s = busy_timeout_s
        self._local = threading.local()
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        c = self._conn()
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript(_SCHEMA)

    @property
    def url(self):
        return "sqlite:///" + self.path

    def _conn(self):
        # One connection per thread (and per process: connections never cross a fork/spawn).
        c = getattr(self._local, "conn", None)
        if c is None or getattr(self._local, "pid", None) != os.getpid():
            c = sqlite3.connect(self.path, timeout=self.busy_timeout_s, isolation_level=None,
                                check_same_thread=False)
            c.execute("PRAGMA synchronous=NORMAL")
            c.execute("PRAGMA busy_timeout={}".format(int(self.busy_timeout_s * 1000)))
            self._local.conn, self._local.pid = c, os.getpid()
        return c

    class _Tx:
        def __init__(self, conn):
            self.c = conn

        def __enter__(self):
            self.c.execute("BEGIN IMMEDIATE")
            return self.c

        def __exit__(self, exc_type, exc, tb):
            self.c.execute("COMMIT" if exc_type is None else "ROLLBACK")
            return False

    def _tx(self):
        return self._Tx(self._conn())

    @staticmethod
    def _bump(c, name, by=1):
        c.execute("INSERT OR IGNORE INTO counters(name, value) VALUES (?, 0)", (name,))
        c.execute("UPDATE counters SET value = value + ? WHERE name = ?", (by, name))

    def _observe(self, c, decision, duration_s, sla_met):
        self._bump(c, "jobs:" + decision)
        if not sla_met:
            self._bump(c, "sla_miss")
        self._bump(c, "duration_sum", float(duration_s))
        self._bump(c, "duration_count")
        for le in _buckets_for(duration_s):
            self._bump(c, "duration_le:" + le)

    # ------------------------------------------------------------------ producer side

    def enqueue(self, payload, blob=None, job_id=None, max_attempts=None):
        """Store a job. Re-enqueueing an existing job_id is a no-op (idempotent webhooks)."""
        from .report import new_job_id

        job_id = job_id or new_job_id()
        now = self.clock()
        with self._tx() as c:
            if c.execute("SELECT 1 FROM jobs WHERE id = ?", (job_id,)).fetchone():
                return job_id
            c.execute("INSERT INTO jobs(id, status, payload, attempts, max_attempts, available_at, submitted_at) "
                      "VALUES (?, 'queued', ?, 0, ?, ?, ?)",
                      (job_id, json.dumps(payload), int(max_attempts or self.max_attempts), now, now))
            if blob is not None:
                c.execute("INSERT INTO blobs(job_id, data) VALUES (?, ?)", (job_id, sqlite3.Binary(blob)))
        return job_id

    # ------------------------------------------------------------------ worker side

    def claim(self, worker_id, lease_s):
        now = self.clock()
        c = self._conn()
        # Cheap read first, so idle workers do not take the write lock on every poll.
        if c.execute("SELECT 1 FROM jobs WHERE status = 'queued' AND available_at <= ? LIMIT 1",
                     (now,)).fetchone() is None:
            return None
        with self._tx() as c:
            row = c.execute("SELECT id, payload, attempts, max_attempts, submitted_at FROM jobs "
                            "WHERE status = 'queued' AND available_at <= ? ORDER BY submitted_at LIMIT 1",
                            (now,)).fetchone()
            if row is None:
                return None
            c.execute("UPDATE jobs SET status = 'running', attempts = attempts + 1, lease_owner = ?, "
                      "lease_expires = ?, started_at = ? WHERE id = ?", (worker_id, now + lease_s, now, row[0]))
        return Job(row[0], json.loads(row[1]), row[2] + 1, row[3], row[4])

    def heartbeat(self, job_id, worker_id, lease_s):
        with self._tx() as c:
            cur = c.execute("UPDATE jobs SET lease_expires = ? WHERE id = ? AND status = 'running' AND "
                            "lease_owner = ?", (self.clock() + lease_s, job_id, worker_id))
            return cur.rowcount == 1

    def get_blob(self, job_id):
        row = self._conn().execute("SELECT data FROM blobs WHERE job_id = ?", (job_id,)).fetchone()
        return bytes(row[0]) if row else None

    def complete(self, job_id, worker_id, report, decision=None, duration_s=0.0, sla_met=True):
        """Finish a running job. decision=None (fan-out jobs) records no metrics."""
        with self._tx() as c:
            cur = c.execute("UPDATE jobs SET status = 'done', decision = ?, report = ?, finished_at = ?, "
                            "lease_owner = NULL, lease_expires = NULL WHERE id = ? AND status = 'running' "
                            "AND lease_owner = ?", (decision, json.dumps(report), self.clock(), job_id, worker_id))
            if cur.rowcount != 1:
                return False
            c.execute("DELETE FROM blobs WHERE job_id = ?", (job_id,))
            if decision:
                self._observe(c, decision, duration_s, sla_met)
        return True

    def fail(self, job_id, worker_id, error, retry=True, backoff_s=None):
        """Give a job back after an infrastructure error. Returns 'queued', 'dead' or None (lease lost)."""
        now = self.clock()
        with self._tx() as c:
            row = c.execute("SELECT attempts, max_attempts FROM jobs WHERE id = ? AND status = 'running' AND "
                            "lease_owner = ?", (job_id, worker_id)).fetchone()
            if row is None:
                return None
            attempts, max_attempts = row
            if retry and attempts < max_attempts:
                delay = backoff_s if backoff_s is not None else min(30.0, 2.0 ** attempts)
                c.execute("UPDATE jobs SET status = 'queued', available_at = ?, lease_owner = NULL, "
                          "lease_expires = NULL, last_error = ? WHERE id = ?", (now + delay, str(error)[:500], job_id))
                return "queued"
            c.execute("UPDATE jobs SET status = 'dead', finished_at = ?, lease_owner = NULL, lease_expires = NULL, "
                      "last_error = ? WHERE id = ?", (now, str(error)[:500], job_id))
            self._bump(c, "dead_letter")
            return "dead"

    def reap(self):
        """Requeue jobs whose lease expired; dead-letter those out of attempts. Returns dead Jobs."""
        now = self.clock()
        c = self._conn()
        if c.execute("SELECT 1 FROM jobs WHERE status = 'running' AND lease_expires < ? LIMIT 1",
                     (now,)).fetchone() is None:
            return []
        dead = []
        with self._tx() as c:
            rows = c.execute("SELECT id, payload, attempts, max_attempts, submitted_at FROM jobs "
                             "WHERE status = 'running' AND lease_expires < ?", (now,)).fetchall()
            for jid, payload, attempts, max_attempts, submitted_at in rows:
                if attempts >= max_attempts:
                    c.execute("UPDATE jobs SET status = 'dead', finished_at = ?, lease_owner = NULL, "
                              "lease_expires = NULL, last_error = ? WHERE id = ?",
                              (now, "lease expired after {} attempt(s): the worker was lost".format(attempts), jid))
                    self._bump(c, "dead_letter")
                    dead.append(Job(jid, json.loads(payload), attempts, max_attempts, submitted_at))
                else:
                    c.execute("UPDATE jobs SET status = 'queued', available_at = ?, lease_owner = NULL, "
                              "lease_expires = NULL, last_error = ? WHERE id = ?",
                              (now, "lease expired: the worker was lost", jid))
        return dead

    def attach_report(self, job_id, report, decision, duration_s=0.0, sla_met=True):
        """Store the QUARANTINE report of a dead-lettered job (once). decision=None: no metrics."""
        with self._tx() as c:
            cur = c.execute("UPDATE jobs SET decision = ?, report = ? WHERE id = ? AND status = 'dead' AND "
                            "report IS NULL", (decision, json.dumps(report), job_id))
            if cur.rowcount != 1:
                return False
            c.execute("DELETE FROM blobs WHERE job_id = ?", (job_id,))
            if decision:
                self._observe(c, decision, duration_s, sla_met)
        return True

    # ------------------------------------------------------------------ reads

    def get(self, job_id):
        row = self._conn().execute("SELECT {} FROM jobs WHERE id = ?".format(", ".join(_COLUMNS)),
                                   (job_id,)).fetchone()
        if row is None:
            return None
        job = dict(zip(_COLUMNS, row))
        job["payload"] = json.loads(job["payload"])
        job["report"] = json.loads(job["report"]) if job["report"] else None
        return job

    def stats(self):
        now = self.clock()
        c = self._conn()
        counts = dict(c.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall())
        delayed = c.execute("SELECT COUNT(*) FROM jobs WHERE status = 'queued' AND available_at > ?",
                            (now,)).fetchone()[0]
        return {"queued": counts.get("queued", 0), "delayed": delayed, "running": counts.get("running", 0),
                "done": counts.get("done", 0), "dead": counts.get("dead", 0)}

    def metrics(self):
        counters = dict(self._conn().execute("SELECT name, value FROM counters").fetchall())
        return _metrics_from_counters(counters, self.stats())

    def ping(self):
        self._conn().execute("SELECT 1").fetchone()
        return True

    def wait_for_work(self, timeout):
        time.sleep(timeout)

    def promote_delayed(self):
        return 0  # delayed jobs are rows with available_at in the future; claim() sees them when due

    def purge(self, older_than_s):
        """Delete finished jobs older than the retention window. Counters are kept."""
        cutoff = self.clock() - older_than_s
        with self._tx() as c:
            ids = [r[0] for r in c.execute("SELECT id FROM jobs WHERE status IN ('done', 'dead') AND "
                                           "finished_at < ?", (cutoff,)).fetchall()]
            for jid in ids:
                c.execute("DELETE FROM blobs WHERE job_id = ?", (jid,))
                c.execute("DELETE FROM jobs WHERE id = ?", (jid,))
        return len(ids)

    def close(self):
        c = getattr(self._local, "conn", None)
        if c is not None:
            c.close()
            self._local.conn = None


def _metrics_from_counters(counters, stats):
    decisions = {d: int(counters.get("jobs:" + d, 0)) for d in ("PASS", "FAIL", "QUARANTINE")}
    buckets = [(le, int(counters.get("duration_le:" + le, 0))) for le in [str(b) for b in DURATION_BUCKETS] + ["+Inf"]]
    return {
        "jobs": decisions,
        "dead_letter": int(counters.get("dead_letter", 0)),
        "sla_miss": int(counters.get("sla_miss", 0)),
        "duration_buckets": buckets,
        "duration_sum": float(counters.get("duration_sum", 0.0)),
        "duration_count": int(counters.get("duration_count", 0)),
        "queue_depth": int(stats["queued"]),
        "delayed": int(stats["delayed"]),
        "running": int(stats["running"]),
    }


# ============================================================================ Redis

_LUA_ENQUEUE = """
if redis.call('EXISTS', KEYS[1]) == 1 then return 0 end
redis.call('HSET', KEYS[1], 'status', 'queued', 'payload', ARGV[2], 'attempts', 0, 'max_attempts', ARGV[3],
           'submitted_at', ARGV[4], 'has_blob', ARGV[5])
redis.call('LPUSH', KEYS[2], ARGV[1])
redis.call('LPUSH', KEYS[3], '1')
redis.call('LTRIM', KEYS[3], 0, 99)
return 1
"""

_LUA_CLAIM = """
local id = redis.call('LMOVE', KEYS[1], KEYS[2], 'RIGHT', 'LEFT')
if not id then return false end
local jk = ARGV[4] .. 'job:' .. id
if redis.call('EXISTS', jk) == 0 then
  redis.call('LREM', KEYS[2], 1, id)
  return false
end
local attempts = redis.call('HINCRBY', jk, 'attempts', 1)
redis.call('HSET', jk, 'status', 'running', 'lease_owner', ARGV[3], 'started_at', ARGV[1])
redis.call('ZADD', KEYS[3], tonumber(ARGV[1]) + tonumber(ARGV[2]), id)
return {id, redis.call('HGET', jk, 'payload'), tostring(attempts), redis.call('HGET', jk, 'max_attempts'),
        redis.call('HGET', jk, 'submitted_at')}
"""

_LUA_HEARTBEAT = """
if redis.call('HGET', KEYS[1], 'status') ~= 'running' or redis.call('HGET', KEYS[1], 'lease_owner') ~= ARGV[2] then
  return 0
end
redis.call('ZADD', KEYS[2], 'XX', ARGV[3], ARGV[1])
return 1
"""

_LUA_COMPLETE = """
if redis.call('HGET', KEYS[1], 'status') ~= 'running' or redis.call('HGET', KEYS[1], 'lease_owner') ~= ARGV[2] then
  return 0
end
redis.call('HSET', KEYS[1], 'status', 'done', 'report', ARGV[4], 'finished_at', ARGV[5], 'lease_owner', '')
if ARGV[3] ~= '' then redis.call('HSET', KEYS[1], 'decision', ARGV[3]) end
redis.call('ZREM', KEYS[2], ARGV[1])
redis.call('LREM', KEYS[3], 0, ARGV[1])
redis.call('DEL', KEYS[4])
redis.call('EXPIRE', KEYS[1], ARGV[6])
if ARGV[3] ~= '' then
  redis.call('HINCRBY', KEYS[5], 'jobs:' .. ARGV[3], 1)
  if ARGV[7] == '1' then redis.call('HINCRBY', KEYS[5], 'sla_miss', 1) end
  redis.call('HINCRBYFLOAT', KEYS[5], 'duration_sum', ARGV[8])
  redis.call('HINCRBY', KEYS[5], 'duration_count', 1)
  for i = 9, #ARGV do redis.call('HINCRBY', KEYS[5], 'duration_le:' .. ARGV[i], 1) end
end
redis.call('LPUSH', KEYS[6], '1')
redis.call('EXPIRE', KEYS[6], 600)
return 1
"""

_LUA_FAIL = """
if redis.call('HGET', KEYS[1], 'status') ~= 'running' or redis.call('HGET', KEYS[1], 'lease_owner') ~= ARGV[2] then
  return false
end
redis.call('ZREM', KEYS[2], ARGV[1])
redis.call('LREM', KEYS[3], 0, ARGV[1])
local attempts = tonumber(redis.call('HGET', KEYS[1], 'attempts') or '0')
local maxa = tonumber(redis.call('HGET', KEYS[1], 'max_attempts') or '1')
if ARGV[5] == '1' and attempts < maxa then
  redis.call('HSET', KEYS[1], 'status', 'queued', 'lease_owner', '', 'last_error', ARGV[3])
  redis.call('ZADD', KEYS[4], tonumber(ARGV[4]) + math.min(30, 2 ^ attempts), ARGV[1])
  return 'queued'
end
redis.call('HSET', KEYS[1], 'status', 'dead', 'lease_owner', '', 'last_error', ARGV[3], 'finished_at', ARGV[4])
redis.call('LPUSH', KEYS[5], ARGV[1])
redis.call('LTRIM', KEYS[5], 0, 9999)
redis.call('HINCRBY', KEYS[6], 'dead_letter', 1)
return 'dead'
"""

_LUA_REAP = """
local ids = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', ARGV[1], 'LIMIT', 0, 100)
local dead = {}
for _, id in ipairs(ids) do
  redis.call('ZREM', KEYS[1], id)
  redis.call('LREM', KEYS[2], 0, id)
  local jk = ARGV[2] .. 'job:' .. id
  local attempts = tonumber(redis.call('HGET', jk, 'attempts') or '0')
  local maxa = tonumber(redis.call('HGET', jk, 'max_attempts') or '1')
  if attempts >= maxa then
    redis.call('HSET', jk, 'status', 'dead', 'lease_owner', '', 'finished_at', ARGV[1],
               'last_error', 'lease expired after ' .. attempts .. ' attempt(s): the worker was lost')
    redis.call('LPUSH', KEYS[4], id)
    redis.call('LTRIM', KEYS[4], 0, 9999)
    redis.call('HINCRBY', KEYS[5], 'dead_letter', 1)
    table.insert(dead, id)
  else
    redis.call('HSET', jk, 'status', 'queued', 'lease_owner', '', 'last_error', 'lease expired: the worker was lost')
    redis.call('RPUSH', KEYS[3], id)
  end
end
return dead
"""

_LUA_PROMOTE = """
local ids = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', ARGV[1], 'LIMIT', 0, 100)
for _, id in ipairs(ids) do
  redis.call('ZREM', KEYS[1], id)
  redis.call('RPUSH', KEYS[2], id)
end
if #ids > 0 then redis.call('LPUSH', KEYS[3], '1') redis.call('LTRIM', KEYS[3], 0, 99) end
return #ids
"""

_LUA_ATTACH = """
if redis.call('HGET', KEYS[1], 'status') ~= 'dead' or redis.call('HEXISTS', KEYS[1], 'report') == 1 then return 0 end
redis.call('HSET', KEYS[1], 'report', ARGV[1])
redis.call('EXPIRE', KEYS[1], ARGV[3])
redis.call('DEL', KEYS[2])
if ARGV[2] ~= '' then
  redis.call('HSET', KEYS[1], 'decision', ARGV[2])
  redis.call('HINCRBY', KEYS[3], 'jobs:' .. ARGV[2], 1)
  if ARGV[4] == '1' then redis.call('HINCRBY', KEYS[3], 'sla_miss', 1) end
  redis.call('HINCRBYFLOAT', KEYS[3], 'duration_sum', ARGV[5])
  redis.call('HINCRBY', KEYS[3], 'duration_count', 1)
  for i = 6, #ARGV do redis.call('HINCRBY', KEYS[3], 'duration_le:' .. ARGV[i], 1) end
end
redis.call('LPUSH', KEYS[4], '1')
redis.call('EXPIRE', KEYS[4], 600)
return 1
"""


class RedisQueue:
    backend = "redis"

    def __init__(self, url, max_attempts=3, clock=time.time, prefix=None, result_ttl_s=7 * 86400,
                 blob_ttl_s=86400):
        try:
            import redis
        except ImportError:
            raise RuntimeError("the redis:// queue needs redis-py: pip install 'gauntlet-agent[gate]' (or redis)")
        from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

        parts = urlsplit(url)
        query = dict(parse_qsl(parts.query))
        prefix = prefix or query.pop("prefix", None) or "gauntlet:gate:"
        clean = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))
        self._url = redact_url(clean)
        self.r = redis.Redis.from_url(clean, socket_timeout=30, socket_connect_timeout=5, health_check_interval=30)
        self.p = prefix
        self.max_attempts = int(max_attempts)
        self.clock = clock
        self.result_ttl_s, self.blob_ttl_s = int(result_ttl_s), int(blob_ttl_s)
        reg = self.r.register_script
        self._enqueue, self._claim, self._heartbeat = reg(_LUA_ENQUEUE), reg(_LUA_CLAIM), reg(_LUA_HEARTBEAT)
        self._complete, self._fail, self._reap = reg(_LUA_COMPLETE), reg(_LUA_FAIL), reg(_LUA_REAP)
        self._promote, self._attach = reg(_LUA_PROMOTE), reg(_LUA_ATTACH)

    @property
    def url(self):
        return self._url

    def k(self, name):
        return self.p + name

    def _job(self, job_id):
        return self.k("job:" + job_id)

    @staticmethod
    def _s(v):
        return v.decode() if isinstance(v, bytes) else v

    def enqueue(self, payload, blob=None, job_id=None, max_attempts=None):
        from .report import new_job_id

        job_id = job_id or new_job_id()
        if blob is not None:  # stored first; an orphaned blob just expires
            self.r.set(self.k("blob:" + job_id), blob, ex=self.blob_ttl_s)
        self._enqueue(keys=[self._job(job_id), self.k("pending"), self.k("wakeup")],
                      args=[job_id, json.dumps(payload), int(max_attempts or self.max_attempts), repr(self.clock()),
                            "1" if blob is not None else "0"])
        return job_id

    def claim(self, worker_id, lease_s):
        self.promote_delayed()
        res = self._claim(keys=[self.k("pending"), self.k("processing"), self.k("leases")],
                          args=[repr(self.clock()), repr(float(lease_s)), worker_id, self.p])
        if not res:
            return None
        jid, payload, attempts, max_attempts, submitted = [self._s(x) for x in res]
        return Job(jid, json.loads(payload), int(attempts), int(max_attempts), float(submitted))

    def heartbeat(self, job_id, worker_id, lease_s):
        return bool(self._heartbeat(keys=[self._job(job_id), self.k("leases")],
                                    args=[job_id, worker_id, repr(self.clock() + lease_s)]))

    def get_blob(self, job_id):
        return self.r.get(self.k("blob:" + job_id))

    def complete(self, job_id, worker_id, report, decision=None, duration_s=0.0, sla_met=True):
        args = [job_id, worker_id, decision or "", json.dumps(report), repr(self.clock()), self.result_ttl_s,
                "0" if sla_met else "1", repr(float(duration_s))] + (_buckets_for(duration_s) if decision else [])
        return bool(self._complete(keys=[self._job(job_id), self.k("leases"), self.k("processing"),
                                         self.k("blob:" + job_id), self.k("metrics"), self.k("done:" + job_id)],
                                   args=args))

    def fail(self, job_id, worker_id, error, retry=True, backoff_s=None):
        res = self._fail(keys=[self._job(job_id), self.k("leases"), self.k("processing"), self.k("delayed"),
                               self.k("dead"), self.k("metrics")],
                         args=[job_id, worker_id, str(error)[:500], repr(self.clock()), "1" if retry else "0"])
        return self._s(res) if res else None

    def reap(self):
        ids = self._reap(keys=[self.k("leases"), self.k("processing"), self.k("pending"), self.k("dead"),
                               self.k("metrics")], args=[repr(self.clock()), self.p])
        dead = []
        for jid in ids or []:
            job = self.get(self._s(jid))
            if job:
                dead.append(Job(job["id"], job["payload"], job["attempts"], job["max_attempts"], job["submitted_at"]))
        return dead

    def promote_delayed(self):
        return int(self._promote(keys=[self.k("delayed"), self.k("pending"), self.k("wakeup")],
                                 args=[repr(self.clock())]) or 0)

    def attach_report(self, job_id, report, decision, duration_s=0.0, sla_met=True):
        return bool(self._attach(keys=[self._job(job_id), self.k("blob:" + job_id), self.k("metrics"),
                                       self.k("done:" + job_id)],
                                 args=[json.dumps(report), decision or "", self.result_ttl_s, "0" if sla_met else "1",
                                       repr(float(duration_s))] + (_buckets_for(duration_s) if decision else [])))

    def get(self, job_id):
        raw = self.r.hgetall(self._job(job_id))
        if not raw:
            return None
        h = {self._s(k): self._s(v) for k, v in raw.items()}

        def num(key, cast=float):
            v = h.get(key)
            return cast(v) if v not in (None, "") else None

        return {
            "id": job_id, "status": h.get("status"), "payload": json.loads(h.get("payload") or "{}"),
            "attempts": num("attempts", int) or 0, "max_attempts": num("max_attempts", int) or self.max_attempts,
            "available_at": None, "submitted_at": num("submitted_at"), "started_at": num("started_at"),
            "finished_at": num("finished_at"), "lease_owner": h.get("lease_owner") or None, "lease_expires": None,
            "decision": h.get("decision") or None, "report": json.loads(h["report"]) if h.get("report") else None,
            "last_error": h.get("last_error") or None,
        }

    def stats(self):
        pipe = self.r.pipeline()
        pipe.llen(self.k("pending"))
        pipe.zcard(self.k("delayed"))
        pipe.llen(self.k("processing"))
        pipe.llen(self.k("dead"))
        pending, delayed, running, dead = pipe.execute()
        return {"queued": int(pending) + int(delayed), "delayed": int(delayed), "running": int(running),
                "done": None, "dead": int(dead)}

    def metrics(self):
        counters = {self._s(k): float(self._s(v)) for k, v in self.r.hgetall(self.k("metrics")).items()}
        return _metrics_from_counters(counters, self.stats())

    def ping(self):
        return bool(self.r.ping())

    def wait_for_work(self, timeout):
        # Block until an enqueue (or a promoted retry) pushes a wakeup token, or the timeout.
        self.r.blpop([self.k("wakeup")], timeout=max(0.01, float(timeout)))

    def purge(self, older_than_s):
        return 0  # job hashes expire on their own (result_ttl_s)

    def close(self):
        self.r.close()
