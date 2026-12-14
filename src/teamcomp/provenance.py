"""Provenance of the final run: which code and inputs made a published number (T22, E62, E71).

scripts/final_run.py starts an attempt. Each attempt has a run id and a folder of its own,
outputs/runs/<run id>, which holds its manifest, every model result, the completion records, the
class tables of the hand check and the executed notebooks, so that no file of one attempt can be
read as a file of another (DR12). On real data the launcher first checks that replication/ is the
tagged tree, apart from the products of earlier attempts (DR34); any earlier attempt, or any input
changed since the freeze, needs TEAMCOMP_RERUN_REASON at the start, and the manifest records the
type of the attempt, the hash of every input and the interpreter (DR13). Notebooks 04 and 05 and
the class tables open only inside the active attempt (DR33). scripts/results_tables.py publishes
only if the manifest, every completion record and every file agree (verify), and it parses the
bytes whose digests it checked (DR08). The tag is resolved as a tag, never as a branch, and an
attempt that the run log names but whose folder or closing record is missing stops the next one
(FC2). The manifest records the embedding model actually in use, and every kernel and the
publisher check it (FC3). One publisher at a time holds the publication, and a thesis build reads
it under a shared lock that no publisher can take meanwhile (FC1).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

from teamcomp import numbers
from teamcomp.config import ROOT, is_synthetic

RUN_ID = "TEAMCOMP_RUN_ID"
REASON = "TEAMCOMP_RERUN_REASON"
UNRECORDED = "unrecorded"  # a run outside final_run.py, as in the tests on invented data
RUNS = "runs"  # outputs/runs/<run id>: one folder per attempt
MANIFEST = "run_manifest.json"  # written once at the start and never changed
STATUS = "run_status.json"  # started, completed or failed, and the run log at that point
RECEIPT = "publication.json"  # written last by scripts/results_tables.py
NOTEBOOKS = ("04_models", "05_robustness")
CLASSES = "classes"  # the completion record of the hand check's class tables (DR09)
COLUMN = "run id"
PUBLICATION_LOCK = ".publication.lock"  # held by the publisher alone, or shared by builds (FC1)
TERMINAL = ("completed", "failed")
STARTING = "starting"  # manifest written, start not yet logged (go/no-go, 29 Nov)
CLOSING = "closing"  # outcome decided, closing row not yet logged (second re-check, 29 Nov)
PARTIAL = ".partial"  # a file being written; renamed into place in one step
_written: list[str] = []


class ProvenanceError(RuntimeError):
    """The saved results do not come from one complete run; nothing is published."""


def digest_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def digest(path: Path) -> str:
    return digest_bytes(Path(path).read_bytes())


def run_id() -> str:
    return os.environ.get(RUN_ID, UNRECORDED)


def interpreter() -> dict[str, str]:
    """The Python that runs this process; the kernel's must match the launcher's (DR13)."""
    return {"executable": sys.executable, "version": sys.version.split()[0]}


def runs_folder() -> Path:
    return numbers.folder() / RUNS


def results_folder(identifier: str | None = None) -> Path:
    """Where one attempt's files go. A run outside final_run.py keeps the output folder."""
    identifier = identifier or run_id()
    if identifier == UNRECORDED:
        return numbers.folder()
    folder = runs_folder() / identifier
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_result(frame: pd.DataFrame | pd.Series, name: str) -> None:
    """Write one model result into the attempt's folder, with the run id in every row."""
    frame = frame.to_frame() if isinstance(frame, pd.Series) else frame
    frame.assign(**{COLUMN: run_id()}).to_csv(results_folder() / f"{name}.csv")
    _written.append(f"{name}.csv")


def complete(notebook: str, files: list[str] | None = None) -> None:
    """The completion record of one step: its run id, its interpreter and the digest of each file
    it wrote (the files saved by save_result unless named)."""
    folder = results_folder()
    names = list(dict.fromkeys(files if files is not None else _written))
    record = {
        "run id": run_id(),
        "notebook": notebook,
        "interpreter": interpreter(),
        "files": {name: digest(folder / name) for name in names},
    }
    (folder / f"complete_{notebook}.json").write_text(json.dumps(record, indent=2))
    if files is None:
        _written.clear()


def completed(step: str) -> dict[str, bytes]:
    """The files of an earlier step of this attempt, through its completion record: the record
    must carry this run id, and each file the digest it recorded. A file that merely survived in a
    folder is never read as a result of this attempt (DR12)."""
    folder = results_folder()
    path = folder / f"complete_{step}.json"
    if not path.exists():
        raise ProvenanceError(f"No completion record of {step} in this attempt.")
    record = json.loads(path.read_text())
    if record["run id"] != run_id():
        raise ProvenanceError(f"The record of {step} belongs to run {record['run id']}.")
    contents = {}
    for name, value in record["files"].items():
        content = (folder / name).read_bytes() if (folder / name).exists() else None
        if content is None or digest_bytes(content) != value:
            raise ProvenanceError(f"{name} changed after {step} completed.")
        contents[name] = content
    return contents


def git(*args: str) -> str:
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def tag_commit(tag: str) -> str:
    """The commit of the tag, resolved under refs/tags only: a branch of the same name is no tag
    (FC2)."""
    try:
        return git("rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}")
    except subprocess.CalledProcessError as error:
        raise ProvenanceError(f"There is no tag {tag}.") from error


@contextmanager
def publication_lock(shared: bool):
    """The publication's lock: exclusive for the publisher, shared for a thesis build, so that no
    file can change while TeX reads it and two publishers cannot interleave (FC1). Nobody waits: a
    held lock refuses at once."""
    path = numbers.folder() / PUBLICATION_LOCK
    with open(path, "a") as handle:
        try:
            fcntl.flock(handle, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError as error:
            busy = "a publication is being written" if shared else "another publisher or a build"
            raise ProvenanceError(f"The publication is locked: {busy} holds it.") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _manifests() -> dict[str, dict]:
    """The manifests of all attempts so far, by run id."""
    found = {}
    for path in sorted(runs_folder().glob(f"*/{MANIFEST}")):
        found[path.parent.name] = json.loads(path.read_text())
    return found


def _receipt() -> dict | None:
    path = numbers.folder() / RECEIPT
    return json.loads(path.read_text()) if path.exists() else None


def publication_problems() -> list[str]:
    """An unfinished publication, or published files that differ from their receipt; none if
    nothing was published yet."""
    receipt = _receipt()
    if receipt is None:
        return []
    if receipt.get("status") != "complete":
        return [f"the publication of run {receipt.get('run id')} did not complete"]
    folder = numbers.folder()
    return [
        name
        for name, value in receipt["files"].items()
        if not (folder / name).exists() or digest(folder / name) != value
    ]


def check_checkout(tag: str) -> dict[str, str]:
    """The analysis tree must be the tagged one (DR34).

    replication/ in the working tree must equal replication/ at the tag, committed or not, apart
    from the products of recorded attempts: their folders under outputs/runs, the published files
    as their receipt lists them, and the run log, which may only grow. Commits outside
    replication/ (the chapters, the planning) move HEAD but not the analysis, so they are allowed;
    the manifest records both commits.
    """
    tagged = tag_commit(tag)
    head = git("rev-parse", "HEAD")
    changed = git("diff", "--name-only", "--relative", tagged, "--", ".").splitlines()
    untracked = git("ls-files", "--others", "--exclude-standard", "--", ".").splitlines()
    attempts = set(_manifests())
    receipt = _receipt()
    published = {f"outputs/{name}" for name in (receipt or {}).get("files", {})}
    published |= {f"outputs/{RECEIPT}"} if receipt else set()
    unexpected = []
    for path in [p for p in changed + untracked if p]:
        parts = path.split("/")
        if path.startswith(f"outputs/{RUNS}/") and len(parts) > 2 and parts[2] in attempts:
            continue
        if path in published or path == "outputs/run_log.md":
            continue
        unexpected.append(path)
    if unexpected:
        raise ProvenanceError(f"replication/ differs from the tag {tag}: {sorted(unexpected)}")
    if "outputs/run_log.md" in changed:
        prefix = git("rev-parse", "--show-prefix")
        before = subprocess.run(
            ["git", "show", f"{tagged}:{prefix}outputs/run_log.md"],
            cwd=ROOT,
            capture_output=True,
            check=True,
        ).stdout
        if not (ROOT / "outputs" / "run_log.md").read_bytes().startswith(before):
            raise ProvenanceError("The run log lost rows it had at the tag.")
    return {"commit": head, "tag commit": tagged}


def _write_json(path: Path, content: dict) -> None:
    """Write in one step: a reader finds the old file, the new one, or none, never half of one."""
    partial = path.with_name(path.name + PARTIAL)
    partial.write_text(json.dumps(content, indent=2))
    os.replace(partial, path)


def _unstarted() -> list[str]:
    """Attempt folders that the run log never names and that hold nothing, or exactly the
    half-written manifest as a plain file: a start interrupted before its manifest was complete.
    Nothing in them ran. Any other content is left for a person to look at (re-check, 29 Nov)."""
    named, closed = _logged_attempts()
    if not runs_folder().exists():
        return []
    found = []
    for folder in sorted(runs_folder().iterdir()):
        if not folder.is_dir() or folder.is_symlink() or folder.name in named | closed:
            continue
        entries = list(folder.iterdir())
        half = folder / (MANIFEST + PARTIAL)
        if not entries or (entries == [half] and half.is_file() and not half.is_symlink()):
            found.append(folder.name)
    return found


def _log_state() -> dict[str, object]:
    from teamcomp import lock

    content = lock.RUN_LOG.read_bytes() if lock.RUN_LOG.exists() else b""
    return {"bytes": len(content), "sha256": digest_bytes(content)}


def _row(text: str) -> str:
    stamp = datetime.now().isoformat(timespec="minutes")
    return f"| {stamp} | {text} |\n"


def _append(line: str) -> None:
    from teamcomp import lock

    with lock.RUN_LOG.open("a") as log:
        log.write(line)


def _log(text: str) -> None:
    _append(_row(text))


def _log_problem(state: dict) -> str | None:
    """The run log must still begin with the bytes a status recorded (re-check, 29 Nov). After a
    pending record ("starting" or "closing"), nothing else may have written: what follows is
    nothing, a part of the announced row from its start, or exactly that row (second re-check)."""
    from teamcomp import lock

    recorded = state.get("log")
    if recorded is None:
        return None
    content = lock.RUN_LOG.read_bytes() if lock.RUN_LOG.exists() else b""
    size = recorded["bytes"]
    if len(content) < size or digest_bytes(content[:size]) != recorded["sha256"]:
        return "the run log differs from what its status recorded"
    if "row" in state and not state["row"].encode().startswith(content[size:]):
        return "the run log holds bytes after the pending row that nobody announced"
    return None


def _settle(state: dict) -> None:
    """Bring the log to the state a pending record announced: finish a row written in part, and
    write nothing twice. Refuses an edited log or bytes nobody announced (second re-check)."""
    from teamcomp import lock

    problem = _log_problem(state)
    if problem:
        raise ProvenanceError(problem)
    if "row" not in state:
        return
    content = lock.RUN_LOG.read_bytes() if lock.RUN_LOG.exists() else b""
    written = content[state["log"]["bytes"] :]
    row = state["row"].encode()
    if written != row:
        with lock.RUN_LOG.open("ab") as log:
            log.write(row[len(written) :])


def _logged_attempts() -> tuple[set[str], set[str]]:
    """The attempts the run log names (started or opening the lock), and those it closes."""
    from teamcomp import lock

    text = lock.RUN_LOG.read_text() if lock.RUN_LOG.exists() else ""
    named = set(re.findall(r"Attempt (\S+) started", text))
    named |= set(re.findall(r"Lock opened, attempt ([^,\s|]+)", text))
    closed = set(re.findall(r"Attempt (\S+) (?:completed|failed) \|", text))
    return named, closed


def _unaccounted(earlier: dict[str, dict]) -> list[str]:
    """Attempts that a new one may not pass over: named in the run log without their folder, or
    never closed in both their status and the run log (FC2). Deleting or moving a failed attempt's
    folder would otherwise erase the duty to give a reason."""
    named, closed = _logged_attempts()
    logged = named | closed  # a closed attempt keeps its folder too (re-check, 29 Nov)
    found = [f"{run}: its folder is missing" for run in sorted(logged - set(earlier))]
    for run, manifest in sorted(earlier.items()):
        if manifest.get("data") != "real":
            continue
        if status(run).get("status") not in TERMINAL or run not in closed:
            found.append(f"{run}: never closed")
    return found


def embedder_problem(manifest: dict) -> str | None:
    """The embedding model in use, against the one the attempt recorded at its start (FC3)."""
    from teamcomp import lock

    if lock.embedder() != manifest.get("embedder"):
        return f"embedding model {lock.embedder()} instead of {manifest.get('embedder')}"
    return None


def check_embedder(name: str) -> None:
    """Inside an attempt on real data, every embedding uses the recorded model (FC3)."""
    if is_synthetic() or run_id() == UNRECORDED:
        return
    recorded = active_manifest().get("embedder")
    if name != recorded:
        raise ProvenanceError(f"Embedding with {name}, but the attempt recorded {recorded}.")


def start_attempt(frozen: dict | None) -> str:
    """Record a new attempt before any notebook can see a label, and return its run id.

    frozen is the record in FROZEN (None on invented data). On real data: the tree is the tagged
    one; the run log still holds what the last attempt recorded; a publication of an earlier
    attempt matches its receipt and is copied into that attempt's folder before anything can
    replace it; any earlier attempt, or any input changed since the freeze, needs
    TEAMCOMP_RERUN_REASON now. The manifest names the type: first, technical retry on unchanged
    inputs, or change, with the changed files.
    """
    from teamcomp import lock

    real = not is_synthetic()
    earlier = _manifests()
    identifier = f"{datetime.now().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    record: dict[str, object] = {
        "run id": identifier,
        "data": "real" if real else "synthetic",
        "started": datetime.now().isoformat(timespec="seconds"),
        "earlier attempts": sorted(earlier),
        "interpreter": interpreter(),
        "embedder": lock.embedder(),  # the model in use, which every kernel must keep (FC3)
        "frozen embedder": (frozen or {}).get("embedder"),
    }
    if real:
        if frozen is None:
            raise ProvenanceError("The plan is not frozen.")
        unstarted = _unstarted()
        if unstarted:
            raise ProvenanceError(
                f"A start was interrupted before its record was complete: {unstarted}. Clear it "
                "with scripts/final_run.py --abandon <run id>."
            )
        identity = lock.identity_problems()
        if identity:
            raise ProvenanceError(f"Model, centres or pseudonyms do not hold: {identity}.")
        record |= {"tag": frozen["tag"], **check_checkout(frozen["tag"])}
        unaccounted = _unaccounted(earlier)
        if unaccounted:
            raise ProvenanceError(
                f"Earlier attempts are not accounted for: {unaccounted}. Restore a missing folder; "
                "close an attempt that never ended with scripts/final_run.py --abandon <run id>."
            )
        for run, manifest in sorted(earlier.items()):  # every checkpoint (re-check, 29 Nov)
            problem = _log_problem(status(run)) if manifest.get("data") == "real" else None
            if problem:
                raise ProvenanceError(f"The run log changed after attempt {run}: {problem}.")
        stale = publication_problems()
        if stale:
            raise ProvenanceError(f"The publication differs from its receipt: {stale}. Recover it.")
        receipt = _receipt()
        if receipt is not None and receipt["run id"] in earlier:
            kept = runs_folder() / receipt["run id"] / "published"
            kept.mkdir(exist_ok=True)
            for name in [*receipt["files"], RECEIPT]:
                (kept / name).write_bytes((numbers.folder() / name).read_bytes())
        current = lock.fingerprint()
        missing = sorted(  # a file the inventory no longer lists is missing too (second re-check)
            {k for k, v in current.items() if v == lock.MISSING}
            | (frozen["hashes"].keys() - current.keys())
        )
        if missing:  # a reason may explain a change, never a missing input (re-check, 29 Nov)
            raise ProvenanceError(f"Frozen inputs are missing: {missing}. Restore them first.")
        changed = lock.changed_files(frozen["hashes"], current)
        if frozen.get("embedder") != lock.embedder():
            changed.append(f"embedding model {lock.embedder()} instead of {frozen.get('embedder')}")
        reason = os.environ.get(REASON, "")
        if (earlier or changed) and not reason:
            why = "an earlier attempt exists" if earlier else f"changed since the freeze: {changed}"
            raise ProvenanceError(f"{why.capitalize()}. Set {REASON} before the attempt starts.")
        kind = (
            "first" if not earlier and not changed else "change" if changed else "technical retry"
        )
        record |= {
            "frozen record": digest(lock.FROZEN),
            "fingerprint": current,
            "changed since the freeze": changed,
            "type": kind,
            "reason": reason,
        }
    else:
        record |= {"tag": None, "commit": git("rev-parse", "HEAD"), "type": "invented data"}
    # The complete record comes first, then the log row, then the status that holds the log state
    # (go/no-go, 29 Nov). An interruption before the log row leaves an attempt "starting" with
    # its manifest, which --abandon closes; one after it leaves the same, named in the log.
    folder = runs_folder() / identifier
    folder.mkdir(parents=True)
    _write_json(folder / MANIFEST, record)
    if real:
        start_row = _row(
            f"Attempt {identifier} started ({kind}) | real | outputs/runs/{identifier} | "
            f"{reason or 'first run on the frozen state'}"
        )
        _write_json(folder / STATUS, {"status": STARTING, "log": _log_state(), "row": start_row})
        _append(start_row)
    _write_json(folder / STATUS, {"status": "started", **({"log": _log_state()} if real else {})})
    return identifier


def status(identifier: str) -> dict:
    path = runs_folder() / identifier / STATUS
    return json.loads(path.read_text()) if path.exists() else {}


def abandon(identifier: str) -> None:
    """Close a real attempt that never ended (the machine stopped, the process was killed) as
    failed, with the reason in TEAMCOMP_RERUN_REASON. Its files stay as evidence (FC2). A folder
    whose start was interrupted before its manifest was complete, and which the log never names,
    holds nothing that ran: it is removed, and the log says so (go/no-go, 29 Nov)."""
    reason = os.environ.get(REASON, "")
    if not reason:
        raise ProvenanceError(f"Set {REASON} to say why attempt {identifier} is abandoned.")
    if identifier in _unstarted():  # the row comes first, so a failed removal can be resumed
        _log(f"Start {identifier} removed before its record was complete | real | - | {reason}")
        folder = runs_folder() / identifier
        (folder / (MANIFEST + PARTIAL)).unlink(missing_ok=True)
        folder.rmdir()
        return
    path = runs_folder() / identifier / MANIFEST
    if not path.exists() or json.loads(path.read_text()).get("data") != "real":
        raise ProvenanceError(f"No attempt {identifier} on real data.")
    if status(identifier).get("status") in TERMINAL:
        raise ProvenanceError(f"Attempt {identifier} is already closed.")
    finish_attempt(identifier, "failed", f"abandoned: {reason}")  # a pending closing keeps its own


def _close_state(identifier: str, outcome: str, note: str) -> dict:
    """The closing as a pending record: outcome, note and the exact row, before it is written."""
    state = {"status": CLOSING, "outcome": outcome}
    state["ended"] = datetime.now().isoformat(timespec="seconds")
    if note:
        state["note"] = note
    row = f"Attempt {identifier} {outcome} | real | outputs/runs/{identifier} | {note or '-'}"
    return state | {"log": _log_state(), "row": _row(row)}


def finish_attempt(identifier: str, outcome: str, note: str = "") -> None:
    """Close an attempt as completed or failed; on real data the run log says so too. The
    manifest stays as it was written, so a receipt bound to it stays valid."""
    folder = runs_folder() / identifier
    manifest = json.loads((folder / MANIFEST).read_text())
    if manifest["data"] != "real":
        state = {"status": outcome, "ended": datetime.now().isoformat(timespec="seconds")}
        _write_json(folder / STATUS, state | ({"note": note} if note else {}))
        return
    # Every log row is announced in the status before it is written, and the next call settles
    # it: a row written in part is finished, a written one is not written again, an edit or a
    # foreign row stops (second re-check, 29 Nov). An interrupted closing keeps the outcome it
    # announced, so a "completed" is never followed by a "failed".
    current = status(identifier)
    try:
        _settle(current)
    except ProvenanceError as problem:
        raise ProvenanceError(f"Attempt {identifier} is not closed: {problem}.") from None
    if current.get("status") == CLOSING:
        pending = current
    else:
        pending = _close_state(identifier, outcome, note)
        _write_json(folder / STATUS, pending)
        _settle(pending)
    final = {k: pending[k] for k in ("ended", "note") if k in pending}
    _write_json(folder / STATUS, {"status": pending["outcome"], **final, "log": _log_state()})


def active_manifest() -> dict:
    """The manifest of the attempt this process belongs to; on real data nothing else may open
    the lock or publish (DR33)."""
    identifier = run_id()
    path = runs_folder() / identifier / MANIFEST
    if identifier == UNRECORDED or not path.exists():
        raise ProvenanceError(
            "No active attempt. Real results come only from scripts/final_run.py."
        )
    record = json.loads(path.read_text())
    if record.get("data") != "real" or status(identifier).get("status") != "started":
        raise ProvenanceError(f"Attempt {identifier} is not an open attempt on real data.")
    return record


def verify(names: list[str], extra: tuple[str, ...] = ()) -> tuple[str, dict[str, bytes]]:
    """The run id that every saved result shares, and the bytes of each file, or ProvenanceError.

    names are the result files of notebooks 04 and 05, extra the files of further completion
    records (the class tables). Every completion record must carry the run id and the
    interpreter of the attempt and list every file with the digest of the bytes returned here,
    which the caller parses instead of reading the file again (DR08). On real data the manifest
    must be the active attempt's: real data, the commit, the tag's commit and FROZEN as they are
    now, and no input changed since the attempt began (DR13).
    """
    from teamcomp import lock

    identifier = run_id()
    folder = results_folder(identifier)
    steps = [*NOTEBOOKS, *([CLASSES] if extra else [])]
    records = {}
    for step in steps:
        path = folder / f"complete_{step}.json"
        if not path.exists():
            raise ProvenanceError(f"No completion record of {step}.")
        records[step] = json.loads(path.read_text())
    ids = {record["run id"] for record in records.values()}
    if ids != {identifier}:
        raise ProvenanceError(f"The records come from runs {sorted(ids)}, not {identifier}.")
    manifest_path = folder / MANIFEST
    if not is_synthetic():
        manifest = active_manifest()
        if manifest["run id"] != identifier:
            raise ProvenanceError(f"The manifest names run {manifest['run id']}.")
        problems = []
        if manifest["commit"] != git("rev-parse", "HEAD"):
            problems.append("HEAD moved during the attempt")
        if manifest["tag commit"] != tag_commit(manifest["tag"]):
            problems.append("the tag moved")
        if manifest["frozen record"] != digest(lock.FROZEN):
            problems.append("FROZEN changed")
        model = embedder_problem(manifest)
        if model:
            problems.append(model)
        changed = lock.changed_files(manifest["fingerprint"], lock.fingerprint())
        if changed:
            problems.append(f"inputs changed during the attempt: {changed}")
        if problems:
            raise ProvenanceError("; ".join(problems))
    elif manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["run id"] != identifier:
            raise ProvenanceError(f"The manifest names run {manifest['run id']}.")
    else:
        manifest = None
    if manifest is not None:
        for step, record in records.items():
            if record.get("interpreter") != manifest["interpreter"]:
                raise ProvenanceError(f"{step} ran on another interpreter than the launcher.")
    listed = {name: d for record in records.values() for name, d in record["files"].items()}
    contents = {}
    for name in [*names, *extra]:
        if name not in listed:
            raise ProvenanceError(f"{name} is in no completion record.")
        path = folder / name
        content = path.read_bytes() if path.exists() else None
        if content is None or digest_bytes(content) != listed[name]:
            raise ProvenanceError(f"{name} changed after its step completed.")
        if name in names:
            found = set(pd.read_csv(_buffer(content), usecols=[COLUMN])[COLUMN].astype(str))
            if found != {identifier}:
                raise ProvenanceError(f"{name} holds rows of runs {sorted(found)}.")
        contents[name] = content
    return identifier, contents


def _buffer(content: bytes):
    import io

    return io.BytesIO(content)
