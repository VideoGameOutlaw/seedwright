"""A simulated file system with an explicit durability model.

Each file keeps its volatile contents and its last synced contents plus the
list of writes in between. Directory changes are queued separately. A power
loss decides, write by write and entry by entry, what had reached the disk:
kept, lost, or (for writes) torn at some byte. ``fsync`` on a file makes its
contents durable; only ``fsync`` on the directory makes its name durable.
"""

from __future__ import annotations

import errno
import io
import os
import posixpath
import stat
from dataclasses import dataclass, field
from typing import Any

from .errors import SimCrash
from .loop import SimLoop

FD_BASE = 1_000_000


@dataclass
class FsConfig:
    """What a power loss may destroy. Probabilities are decision biases."""

    lose: float = 0.5
    ordered_metadata: bool = False
    fsync_error: float = 0.0

    def __post_init__(self) -> None:
        for name in ("lose", "fsync_error"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"fs.{name} must be between 0 and 1")


@dataclass(eq=False)
class Inode:
    ident: int
    data: bytearray = field(default_factory=bytearray)
    durable: bytes = b""
    pending: list[tuple[str, int, bytes]] = field(default_factory=list)


@dataclass(eq=False)
class MetaOp:
    """A queued directory change: link, unlink or (atomic) rename. Two equal ones are still two."""

    kind: str
    path: str
    inode: Inode | None = None
    target: str = ""

    def touches(self, directory: str) -> bool:
        paths = [self.path] + ([self.target] if self.target else [])
        return any(posixpath.dirname(p) == directory for p in paths)

    def apply(self, table: dict[str, Inode]) -> None:
        if self.kind == "link" and self.inode is not None:
            table[self.path] = self.inode
        elif self.kind == "unlink":
            table.pop(self.path, None)
        elif self.kind == "rename" and self.inode is not None:
            table.pop(self.path, None)
            table[self.target] = self.inode


class SimFS:
    """The disk of one host."""

    def __init__(self, loop: SimLoop, host: str, config: FsConfig) -> None:
        self.loop = loop
        self.host = host
        self.config = config
        self.files: dict[str, Inode] = {}
        self.dirs: set[str] = {"/"}
        self._durable: dict[str, Inode] = {}
        self._meta: list[MetaOp] = []
        self._fds: dict[int, RawFile | str] = {}
        self._next_fd = FD_BASE
        self._next_inode = 0
        self.before_op: Any = None

    # -- helpers -----------------------------------------------------------------

    @staticmethod
    def norm(path: Any) -> str:
        text = os.fspath(path)
        if isinstance(text, bytes):
            text = text.decode()
        return posixpath.normpath(posixpath.join("/", text))

    def _op(self, name: str, path: str, write: bool) -> None:
        loop = self.loop
        loop.require_alive()
        loop.touch(f"fs:{self.host}:{path}", write)
        if write:
            loop.touch(f"fsdir:{self.host}", True)
            loop.emit("fs", self.host, op=name, path=path)
            if self.before_op is not None:
                self.before_op(self.host)
                loop.require_alive()

    def _need(self, path: str) -> Inode:
        inode = self.files.get(path)
        if inode is None:
            code = errno.EISDIR if path in self.dirs else errno.ENOENT
            raise OSError(code, os.strerror(code), path)
        return inode

    def _need_parent(self, path: str) -> None:
        if posixpath.dirname(path) not in self.dirs:
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)

    def preload(self, path: str, data: bytes) -> None:
        """Create a durable file (and its parents) before the simulation starts."""
        p = self.norm(path)
        parent = posixpath.dirname(p)
        while parent not in self.dirs:
            self.dirs.add(parent)
            parent = posixpath.dirname(parent)
        self._next_inode += 1
        inode = Inode(self._next_inode, bytearray(data), bytes(data))
        self.files[p] = self._durable[p] = inode

    # -- opening ------------------------------------------------------------------

    def open_raw(self, path: Any, flags: int) -> RawFile | str:
        p = self.norm(path)
        if p in self.dirs:
            if flags & (os.O_WRONLY | os.O_RDWR):
                raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), p)
            self._op("opendir", p, False)
            return p
        writing = bool(flags & (os.O_WRONLY | os.O_RDWR))
        create, trunc = bool(flags & os.O_CREAT), bool(flags & os.O_TRUNC)
        inode = self.files.get(p)
        if inode is not None and create and flags & os.O_EXCL:
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), p)
        if inode is None:
            if not create:
                self._op("open", p, False)
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), p)
            self._need_parent(p)
            self._op("create", p, True)
            self._next_inode += 1
            inode = Inode(self._next_inode)
            self.files[p] = inode
            self._meta.append(MetaOp("link", p, inode))
        else:
            self._op("open", p, False)
        if trunc and writing and inode.data:
            self._op("truncate", p, True)
            self._truncate(inode, 0)
        return RawFile(self, inode, p, flags)

    def new_fd(self, target: RawFile | str) -> int:
        self._next_fd += 1
        self._fds[self._next_fd] = target
        return self._next_fd

    def fd(self, number: int) -> RawFile | str:
        if number not in self._fds:
            raise OSError(errno.EBADF, os.strerror(errno.EBADF))
        return self._fds[number]

    def close_fd(self, number: int) -> None:
        self.fd(number)
        del self._fds[number]

    def open(self, file: Any, mode: str = "r", buffering: int = -1, encoding: str | None = None,
             errors: str | None = None, newline: str | None = None, closefd: bool = True,
             opener: Any = None) -> Any:
        """``builtins.open`` for this disk."""
        kinds = set(mode)
        if len(kinds & set("rwax")) != 1 or {"b", "t"} <= kinds or kinds - set("rwaxbt+") or len(kinds) != len(mode):
            raise ValueError(f"invalid mode: {mode!r}")
        binary, plus = "b" in kinds, "+" in kinds
        if binary and (encoding or errors or newline):
            raise ValueError("binary mode doesn't take encoding, errors or newline")
        base = os.O_RDWR if plus else (os.O_RDONLY if "r" in kinds else os.O_WRONLY)
        extra = {"r": 0, "w": os.O_CREAT | os.O_TRUNC, "a": os.O_CREAT | os.O_APPEND,
                 "x": os.O_CREAT | os.O_EXCL}[next(iter(kinds & set("rwax")))]
        if isinstance(file, int):
            raw: RawFile | str = self.fd(file)
        else:
            raw = self.open_raw(file, base | extra)
        if isinstance(raw, str):
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), raw)
        if "a" in kinds:
            raw.seek(0, os.SEEK_END)
        if buffering == 0:
            if not binary:
                raise ValueError("can't have unbuffered text I/O")
            return raw
        size = buffering if buffering > 1 else io.DEFAULT_BUFFER_SIZE
        buffered: Any
        if plus:
            buffered = io.BufferedRandom(raw, size)
        elif "r" in kinds:
            buffered = io.BufferedReader(raw, size)
        else:
            buffered = io.BufferedWriter(raw, size)
        if binary:
            return buffered
        return io.TextIOWrapper(buffered, encoding or "utf-8", errors, newline, buffering == 1)

    # -- data ----------------------------------------------------------------------

    def pwrite(self, inode: Inode, path: str, offset: int, data: bytes) -> None:
        self._op("write", path, True)
        if len(inode.data) < offset:
            inode.data.extend(bytes(offset - len(inode.data)))
        inode.data[offset : offset + len(data)] = data
        inode.pending.append(("write", offset, data))

    def truncate(self, inode: Inode, path: str, size: int) -> None:
        self._op("truncate", path, True)
        self._truncate(inode, size)

    def _truncate(self, inode: Inode, size: int) -> None:
        _resize(inode.data, size)
        inode.pending.append(("trunc", size, b""))

    def fsync(self, number: int) -> None:
        target = self.fd(number)
        if isinstance(target, str):
            self._op("fsync-dir", target, True)
            rest = []
            for op in self._meta:
                if op.touches(target):
                    op.apply(self._durable)
                else:
                    rest.append(op)
            self._meta = rest
            return
        inode = target.inode
        self._op("fsync", target.path, True)
        if self.config.fsync_error > 0 and self.loop.choose(f"eio:{self.host}", 2, self.config.fsync_error):
            # Like Linux: the dirty pages are dropped and later fsyncs succeed.
            inode.pending.clear()
            inode.data = bytearray(inode.durable)
            self.loop.emit("fs-error", self.host, path=target.path)
            raise OSError(errno.EIO, os.strerror(errno.EIO), target.path)
        inode.durable = bytes(inode.data)
        inode.pending.clear()

    # -- names -----------------------------------------------------------------------

    def rename(self, src: Any, dst: Any) -> None:
        a, b = self.norm(src), self.norm(dst)
        inode = self._need(a)
        self._need_parent(b)
        if b in self.dirs:
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), b)
        self._op("rename", f"{a} -> {b}", True)
        self.loop.touch(f"fs:{self.host}:{a}", True)
        self.loop.touch(f"fs:{self.host}:{b}", True)
        if a == b:
            return
        del self.files[a]
        self.files[b] = inode
        self._meta.append(MetaOp("rename", a, inode, b))

    def remove(self, path: Any) -> None:
        p = self.norm(path)
        self._need(p)
        self._op("unlink", p, True)
        del self.files[p]
        self._meta.append(MetaOp("unlink", p))

    def mkdir(self, path: Any, exist_ok: bool = False) -> None:
        p = self.norm(path)
        if p in self.dirs or p in self.files:
            if exist_ok and p in self.dirs:
                return
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), p)
        self._need_parent(p)
        self._op("mkdir", p, True)
        self.dirs.add(p)

    def makedirs(self, path: Any, exist_ok: bool = False) -> None:
        p = self.norm(path)
        if p in self.dirs and not exist_ok:
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), p)
        missing = []
        while p not in self.dirs:
            missing.append(p)
            p = posixpath.dirname(p)
        for d in reversed(missing):
            self.mkdir(d)

    def listdir(self, path: Any = ".") -> list[str]:
        p = self.norm(path)
        if p not in self.dirs:
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), p)
        self._op("listdir", p, False)
        self.loop.touch(f"fsdir:{self.host}", False)
        inside = [f for f in [*self.files, *self.dirs] if f != "/" and posixpath.dirname(f) == p]
        return sorted(posixpath.basename(f) for f in inside)

    def exists(self, path: Any) -> bool:
        p = self.norm(path)
        self._op("stat", p, False)
        return p in self.files or p in self.dirs

    def isfile(self, path: Any) -> bool:
        return self.exists(path) and self.norm(path) in self.files

    def isdir(self, path: Any) -> bool:
        return self.exists(path) and self.norm(path) in self.dirs

    def getsize(self, path: Any) -> int:
        p = self.norm(path)
        self._op("stat", p, False)
        return 0 if p in self.dirs else len(self._need(p).data)

    def stat(self, path: Any, **_: Any) -> os.stat_result:
        p = self.norm(path)
        self._op("stat", p, False)
        if p in self.dirs:
            return os.stat_result((stat.S_IFDIR | 0o755, 1, 0, 2, 0, 0, 0, 0, 0, 0))
        inode = self._need(p)
        return os.stat_result((stat.S_IFREG | 0o644, inode.ident, 0, 1, 0, 0, len(inode.data), 0, 0, 0))

    # -- crash ---------------------------------------------------------------------------

    def _lost(self, n: int) -> int:
        return self.loop.choose(f"disk:{self.host}", n, self.config.lose)

    def process_killed(self) -> None:
        """The process died but the kernel kept its page cache."""
        self._fds.clear()

    def power_loss(self) -> list[str]:
        """Apply a power loss; returns a description of what was destroyed."""
        notes: list[str] = []
        if self.config.ordered_metadata:
            keep = len(self._meta) - self._lost(len(self._meta) + 1)
            kept = self._meta[:keep]
        else:
            kept = [op for op in self._meta if not self._lost(2)]
        for op in self._meta:
            if op in kept:
                op.apply(self._durable)
            else:
                notes.append(f"lost {op.kind} {op.path}")
        self._meta.clear()
        seen: set[int] = set()
        for path, inode in sorted(self._durable.items()):
            if inode.ident in seen:
                continue
            seen.add(inode.ident)
            data = bytearray(inode.durable)
            for kind, offset, payload in inode.pending:
                fate = self._lost(3 if len(payload) > 1 else 2)
                if fate == 1:
                    notes.append(f"lost {kind} {path}@{offset}")
                    continue
                if kind == "trunc":
                    _resize(data, offset)
                    continue
                if fate == 2:
                    cut = 1 + self._lost(len(payload) - 1)
                    notes.append(f"torn write {path}@{offset} after {cut} of {len(payload)} bytes")
                    payload = payload[:cut]
                if len(data) < offset:
                    data.extend(bytes(offset - len(data)))
                data[offset : offset + len(payload)] = payload
            inode.durable = bytes(data)
            inode.data = data
            inode.pending.clear()
        self.files = dict(self._durable)
        self._fds.clear()
        return notes


def _resize(data: bytearray, size: int) -> None:
    if size < len(data):
        del data[size:]
    else:
        data.extend(bytes(size - len(data)))


class RawFile(io.RawIOBase):
    """An open file description; wrapped in the usual ``io`` buffers by ``open``."""

    def __init__(self, fs: SimFS, inode: Inode, path: str, flags: int) -> None:
        super().__init__()
        self.fs = fs
        self.inode = inode
        self.path = path
        self._pos = 0
        self._append = bool(flags & os.O_APPEND)
        self._w = bool(flags & (os.O_WRONLY | os.O_RDWR))
        self._r = not flags & os.O_WRONLY
        self._gen = fs.loop.gens.get(fs.host, 0)
        self._fd: int | None = None
        self.name = path

    def _stale(self) -> bool:
        return self.fs.loop.dead or self.fs.loop.gens.get(self.fs.host, 0) != self._gen

    def _check(self) -> None:
        if self._stale():
            raise SimCrash(self.fs.host)

    def fileno(self) -> int:
        if self._fd is None:
            self._fd = self.fs.new_fd(self)
        return self._fd

    def readable(self) -> bool:
        return self._r

    def writable(self) -> bool:
        return self._w

    def seekable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        self._check()
        self.fs._op("read", self.path, False)
        chunk = bytes(self.inode.data[self._pos : self._pos + len(buffer)])
        buffer[: len(chunk)] = chunk
        self._pos += len(chunk)
        return len(chunk)

    def write(self, data: Any, /) -> int:
        raw = bytes(data)
        if self._stale():
            # A buffer being flushed while a dead process is disposed of.
            return len(raw)
        if self._append:
            self._pos = len(self.inode.data)
        self.fs.pwrite(self.inode, self.path, self._pos, raw)
        self._pos += len(raw)
        return len(raw)

    def seek(self, offset: int, whence: int = os.SEEK_SET, /) -> int:
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self._pos, os.SEEK_END: len(self.inode.data)}[whence]
        if base + offset < 0:
            raise OSError(errno.EINVAL, os.strerror(errno.EINVAL))
        self._pos = base + offset
        return self._pos

    def tell(self) -> int:
        return self._pos

    def truncate(self, size: int | None = None, /) -> int:
        self._check()
        n = self._pos if size is None else size
        self.fs.truncate(self.inode, self.path, n)
        return n

    def close(self) -> None:
        if not self.closed:
            if self._fd is not None and self.fs._fds.get(self._fd) is self:
                del self.fs._fds[self._fd]
            super().close()
