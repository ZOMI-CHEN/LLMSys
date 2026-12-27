"""Run with Python 3.9+. Two local databases model independent commit domains."""
import sqlite3
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory


def publish(db, expected, uri):
    with db:
        return db.execute(
            """UPDATE task SET rev=rev+1, report=?
               WHERE id='T42' AND rev=? AND corpus='v1'""",
            (uri, expected)).rowcount


def deliver(service, key, uri):
    # The toy destination owns both the unique key and the durable effect.
    with service:
        service.execute("INSERT INTO inbox VALUES (?,?) ON CONFLICT(k) DO NOTHING",
                        (key, uri))
        saved = service.execute("SELECT uri FROM inbox WHERE k=?", (key,)).fetchone()
        if saved != (uri,):
            raise ValueError("operation key reused with a different payload")
        return key


def workspace_handoff(directory):
    """Model a volume snapshot with ordinary files, independently of the event log."""
    source, snapshot, clone = (directory / s for s in ("node-A", "S73", "node-B"))
    manuals = directory / "manuals"
    manuals.mkdir()
    for version in ("v1", "v2"):
        (manuals / version).write_text("Manual " + version)
    source.mkdir()
    (source / "draft.md").write_text("T42 based on r7")
    (source / "clip.bin").write_bytes(b"sample frames")
    (source / "extract.py").write_text("# frame selection")
    # A symlink stands in for the remote mount. Only workspace files are snapshotted.
    (source / "external").symlink_to(manuals, target_is_directory=True)
    shutil.copytree(source, snapshot, ignore=shutil.ignore_patterns("external"))
    event = {"step": 73, "snapshot": snapshot.name, "manual": "v1", "base": 7}
    shutil.copytree(directory / event["snapshot"], clone)
    assert not (clone / "external").exists()
    assert (clone / "clip.bin").read_bytes() == b"sample frames"
    assert (clone / "extract.py").is_file()
    (clone / "external").symlink_to(manuals, target_is_directory=True)
    original = clone / "external" / event["manual"]
    assert original.read_text() == "Manual v1"
    assert original.read_text() != (clone / "external" / "v2").read_text()
    assert (clone / "draft.md").read_text() == f"T42 based on r{event['base']}"
    (clone / "draft.md").write_text("T42 merged with r8")
    assert (snapshot / "draft.md").read_text() == "T42 based on r7"
    print("S73 restored, external mount excluded, v1 reopened, clone isolated")


def test(directory):
    state = directory / "state.db"
    dest = directory / "destination.db"
    a = sqlite3.connect(state)
    b = sqlite3.connect(state)
    service = sqlite3.connect(dest)
    with a:
        a.executescript("""
        CREATE TABLE task(id TEXT PRIMARY KEY, rev INTEGER, corpus TEXT, report TEXT);
        INSERT INTO task VALUES ('T42',7,'v1','r7');
        CREATE TABLE checkpoint(step INTEGER PRIMARY KEY, result INTEGER);
        CREATE TABLE event(step INTEGER PRIMARY KEY, delta INTEGER);
        CREATE TABLE intent(k TEXT PRIMARY KEY, uri TEXT, receipt TEXT);
        """)
        # Non-repeatable outputs are persisted. Restore by folding the suffix.
        value = 0
        for i in range(1, 74):
            value += i
            a.execute("INSERT INTO event VALUES (?,?)", (i, i))
            if i % 10 == 0:
                a.execute("INSERT INTO checkpoint VALUES (?,?)", (i, value))
    service.execute("CREATE TABLE inbox(k TEXT PRIMARY KEY, uri TEXT)")
    old = a.execute("SELECT rev FROM task").fetchone()[0]
    a.close()  # A disappears while B commits the next report.
    assert publish(b, old, "r8") == 1
    a = sqlite3.connect(state)
    assert publish(a, old, "stale") == 0
    assert a.execute("SELECT rev,report FROM task").fetchone() == (8, "r8")
    base, restored = a.execute("SELECT * FROM checkpoint ORDER BY step DESC LIMIT 1").fetchone()
    for i, delta in a.execute("SELECT * FROM event WHERE step>? ORDER BY step", (base,)):
        restored += delta
    assert (base, restored) == (70, sum(range(1, 74)))
    key = "T42/r8/notify/team"
    with a:
        a.execute("INSERT INTO intent VALUES (?, 'r8', NULL)", (key,))
    deliver(service, key, "r8")
    a.close()  # Simulated loss of the acknowledgement after destination commit.
    a = sqlite3.connect(state)
    pending = a.execute("SELECT k,uri FROM intent WHERE receipt IS NULL").fetchone()
    receipt = deliver(service, *pending)
    with a:
        a.execute("UPDATE intent SET receipt=? WHERE k=?", (receipt, key))
    assert service.execute("SELECT count(*) FROM inbox").fetchone()[0] == 1
    assert not a.execute("SELECT * FROM intent WHERE receipt IS NULL").fetchall()
    for conn in (a, b, service):
        conn.close()
    print("step 73 restored, stale update rejected, 2 deliveries -> 1 inbox row")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        workspace_handoff(Path(tmp))
        test(Path(tmp))
