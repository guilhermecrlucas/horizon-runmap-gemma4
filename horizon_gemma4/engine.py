"""One owner for the tokenizer, the CUDA session, its weights, graph and caches.

open(), generate() and close() run on the same thread: the session enters
thread-local inference mode and its own CUDA stream. Only tokenize() and
status() may be called from other threads; neither touches the GPU.
"""

import os
import threading
import uuid
from contextlib import ExitStack

from .diagnostic import stage


class LogWriteError(OSError):
    """The serve log, whose rows are mandatory, could not be written."""


class Journal:
    """The `serve --log` file. Rows are mandatory, so the first failed write breaks it for good.

    print(row, file=journal, flush=True) reaches the destination as one write per row. After a
    failure nothing more is sent to the broken destination: the journal turns false, so
    composition.emit() skips the session's closing rows, Engine.record() refuses without writing,
    and close() releases the handle without flushing again. The owner retires the session.
    """

    def __init__(self, path=None, *, raw=None):
        self._raw = raw if raw is not None else open(path, "xb", buffering=0)  # noqa: SIM115
        self._pending = []
        self.error = None

    def __bool__(self):
        return self.error is None and not self.closed

    @property
    def closed(self):
        return self._raw.closed

    def _refuse(self):
        raise LogWriteError("The serve log failed earlier; nothing more is written to it.")

    def write(self, text):
        if self.error is not None:
            self._refuse()
        self._pending.append(text)
        return len(text)

    def flush(self):
        if self.error is not None:
            self._refuse()
        # Same bytes as the text-mode file it replaces: "\n" becomes the platform line separator.
        data, self._pending = "".join(self._pending).replace("\n", os.linesep).encode("utf-8"), []
        view = memoryview(data)
        try:
            while view:
                written = self._raw.write(view)
                if not written:
                    raise OSError("The serve log accepted no bytes.")
                view = view[written:]
        except OSError as exc:
            self.error = exc
            raise LogWriteError(f"The serve log could not be written ({type(exc).__name__}).") from exc

    def close(self):
        try:
            if self.error is None and self._pending and not self.closed:
                self.flush()
        finally:
            self._pending = []
            self._raw.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class Engine:
    def __init__(self, context, reserve_slots, variant, log_path=None):
        from .requests import VARIANTS

        if variant not in VARIANTS:
            raise ValueError("variant must be A or B")
        self.context, self.reserve_slots, self.variant = context, reserve_slots, variant
        self.log_path = log_path
        self.tokenizer = self.session = self.log = None
        self.identity = {}
        self.session_id = uuid.uuid4().hex
        self._stack = None
        self._lock = threading.Lock()
        self._owner = None

    def _check_owner(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError("The engine belongs to another thread")

    def open(self):
        from .composition import emit
        from .hardware import check
        from .paths import BIN, CACHE, SHA, check_native, model_path
        from .ram import current

        self._owner = threading.get_ident()
        self.session_id = uuid.uuid4().hex
        trace = current()
        CACHE.mkdir(parents=True, exist_ok=True)
        os.environ["CUDA_CACHE_PATH"] = str(CACHE / "cuda")
        (CACHE / "cuda").mkdir(exist_ok=True)
        check()
        manifest = check_native()
        model = model_path()
        trace.mark("dependencies_initialized")
        commit = (BIN / "commit.txt").read_text().strip() if (BIN / "commit.txt").exists() else "UNKNOWN"
        stack = ExitStack()
        try:
            if self.log_path:
                self.log = stack.enter_context(Journal(self.log_path))
            emit(self.log, dict(schema=1, phase="identity", commit=commit, manifest=manifest, model=SHA,
                                command="serve", variant=self.variant, session=self.session_id))
            from .session import Session
            from .text import Tokenizer

            self.tokenizer = Tokenizer(model)
            trace.mark("tokenizer_ready")
            self.session = Session(stack, self.context, False, self.log, reserve_slots=self.reserve_slots)
        except BaseException:
            self.tokenizer = self.session = None
            stack.close()
            raise
        self._stack = stack
        self.identity = dict(commit=commit, manifest=manifest, model_sha256=SHA,
                             created=int(os.stat(model).st_mtime))

    def tokenize(self, messages):
        with self._lock:
            return self.tokenizer.chat_messages(messages)

    def generate(self, ids, limit, emit, cancelled):
        from .composition import emit as record
        from .requests import generate

        self._check_owner()
        result = generate(self.session, ids, limit, self.tokenizer.stream(), emit,
                          variant=self.variant, cancelled=cancelled)
        # Telemetry carries counts and timings, never token IDs or text.
        stage("request_log")
        record(self.log, dict(phase="request", **{k: v for k, v in result.items() if k != "ids"}))
        return result

    def status(self):
        s = self.session
        return {"slots": getattr(s, "slots", "UNKNOWN"), "context": self.context,
                "compromised": bool(getattr(s, "compromised", False))}

    @property
    def log_failed(self):
        return getattr(self.log, "error", None) is not None

    def record(self, row):
        """Owner thread only, so session snapshots and request rows never interleave.

        Raises LogWriteError when the row cannot be written, without retrying a broken log.
        """
        from .composition import emit

        self._check_owner()
        if self.log is None:
            return
        if self.log_failed:
            raise LogWriteError("The serve log failed earlier; nothing more is written to it.")
        if not self.log.closed:
            emit(self.log, row)

    def close(self):
        if self._stack is None:
            return
        self._check_owner()
        stack, self._stack = self._stack, None
        try:
            stack.close()
        finally:
            self.session = None
