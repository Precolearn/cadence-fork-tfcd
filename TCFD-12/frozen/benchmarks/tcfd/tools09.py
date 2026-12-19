"""TCFD 09 host tools, separate from Cadence state.

POSIX private root, UTF-8 text only, flat docs/ (read) and files/ (create,
list, read). Search returns *data*, never actions. Live search sends just the
explicit query to GitHub's public repository index. A replay callable takes
precedence even when online, so missing recordings cannot hit the network.
"""

import json
import os
import re
import stat
import unicodedata
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

Hit = dict[str, Any]
Search = Callable[[str], list[Hit]]
LIMIT = 128 * 1024
ENDPOINT = "https://api.github.com/search/repositories"
_REPO = re.compile(r"[\w.-]+/[\w.-]+", re.ASCII)
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
_NAME = re.compile(r"\w[\w .-]*\.(?:md|txt)", re.I)


def _query(query: str) -> str:
    if not isinstance(query, str) or not query.isprintable() or not 1 <= len(query.strip()) <= 256:
        raise ValueError("expected a short printable query")
    return query.strip()


def _line(text: str) -> str:
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())


def github_url(query: str) -> str:
    return ENDPOINT + "?" + urllib.parse.urlencode({"q": _query(query), "per_page": 3})


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def github_search(query: str) -> list[Hit]:
    """Public repository names and descriptions, without credentials or page fetches."""
    request = urllib.request.Request(
        github_url(query), headers={"User-Agent": "TCFD09", "Accept": "application/vnd.github+json"}
    )
    with urllib.request.build_opener(_NoRedirect).open(request, timeout=8) as response:
        payload = response.read(512 * 1024 + 1)
    if len(payload) > 512 * 1024:
        raise ValueError("search reply too large")
    data = json.loads(payload)
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError("unexpected GitHub reply")
    records = []
    for item in data["items"][:3]:
        if not isinstance(item, dict) or item.get("private", True):
            continue
        repo = item.get("full_name")
        if (
            not isinstance(repo, str)
            or not _REPO.fullmatch(repo)
            or {".", ".."}.intersection(repo.split("/"))
        ):
            raise ValueError("invalid repository name")
        description = item.get("description")
        text = _line(description)[:220] if isinstance(description, str) else ""
        records.append(
            dict(
                source="https://github.com/" + repo,
                line=1,
                text=repo + (" — " + text if text else ""),
            )
        )
    return records


def replay(recordings: dict[str, list[Hit]]) -> Search:
    """Replay an exact query only. Missing observations differ from empty results."""

    def recorded(query: str) -> list[Hit]:
        if query not in recordings:
            raise LookupError("query not recorded")
        return [dict(row) for row in recordings[query]]

    return recorded


def _valid(name: str) -> bool:
    return bool(
        isinstance(name, str)
        and _NAME.fullmatch(name)
        and ".." not in name
        and len(name.encode()) <= 200
    )


@contextmanager
def _folder(root: Path, area: str) -> Iterator[int]:
    # Traverse each parent with a pinned descriptor, even on subsequent calls.
    # Resolve neither user-controlled symlinks nor links replacing docs/ or files/.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for part in (*root.parts[1:], area):
            try:
                child = os.open(part, flags, dir_fd=fd)
            except FileNotFoundError:
                try:
                    os.mkdir(part, 0o700, dir_fd=fd)
                except FileExistsError:
                    pass
                child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _regular(info: os.stat_result) -> bool:
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= LIMIT


def _names(fd: int) -> list[str]:
    names = []
    for name in os.listdir(fd):
        if not _valid(name):
            continue
        try:
            if _regular(os.stat(name, dir_fd=fd, follow_symlinks=False)):
                names.append(name)
        except FileNotFoundError:
            continue
    return sorted(names)


def _read(fd: int, name: str) -> str:
    # Check again on the open file before reading. O_NONBLOCK prevents FIFO hangs.
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=fd), "rb") as stream:
        if not _regular(os.fstat(stream.fileno())):
            raise ValueError("expected a small regular file with exactly one link")
        data = stream.read(LIMIT + 1)
    text = data.decode("utf-8")
    if len(data) > LIMIT or _CONTROL.search(text):
        raise ValueError("expected small, plain UTF-8 file")
    return text


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _tokens(text: str) -> set[str]:
    # Preserve part numbers and intersect overlapping CJK bigrams for paraphrases.
    terms: set[str] = set()
    for piece in re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*|[\u3400-\u9fff]+", text):
        if piece.isascii() or len(piece) < 2:
            terms.add(piece)
        else:
            terms.update(piece[i : i + 2] for i in range(len(piece) - 1))
    return terms


class Tools:
    def __init__(self, root: Path, *, online: bool = False, search: Search | None = None) -> None:
        self.root = Path(os.path.abspath(root))
        self.online = online
        self.search = search
        for area in ("docs", "files"):
            with _folder(self.root, area):
                pass

    def lookup(self, query: str, *, broad: bool = False) -> list[Hit]:
        """Exact substring first. In broad mode include token overlaps for verification."""
        key = _fold(_query(query))
        terms = _tokens(key)

        rows: list[tuple[int, int, Hit]] = []
        with _folder(self.root, "docs") as fd:
            names = _names(fd)
            if len(names) > 128:
                raise ValueError("at most 128 indexed documents")
            for name in names:
                for number, line in enumerate(_read(fd, name).splitlines(), 1):
                    if not line.strip():
                        continue
                    text = _fold(line)
                    exact = key in text
                    score = len(_tokens(text) & terms) if broad else 0
                    if exact or score:
                        hit = dict(source="docs/" + name, text=line.strip(), line=number)
                        rows.append((int(exact), score, hit))
                        # Do not truncate away a potentially conflicting statement.
                        if len(rows) > 128:
                            raise ValueError("narrow the query to 128 matching lines")
        rows.sort(key=lambda row: (row[0], row[1]), reverse=True)
        return [row[2] for row in rows]

    def web(self, query: str) -> list[Hit]:
        query = _query(query)
        if self.search is not None:
            return self.search(query)
        if not self.online:
            raise PermissionError("live GitHub search disabled")
        return github_search(query)

    def read(self, name: str) -> str:
        if not _valid(name):
            raise ValueError("expected a simple .txt or .md name")
        with _folder(self.root, "files") as fd:
            return _read(fd, name)

    def write(self, name: str, text: str) -> None:
        """Create a new private file exclusively. Existing files are never updated."""
        if (
            not _valid(name)
            or not isinstance(text, str)
            or _CONTROL.search(text)
            or len(text.encode()) > LIMIT
        ):
            raise ValueError("expected a simple .txt or .md name and small UTF-8 text")
        flags = os.O_WRONLY | os.O_NOFOLLOW | os.O_CREAT | os.O_EXCL
        with (
            _folder(self.root, "files") as fd,
            os.fdopen(os.open(name, flags, 0o600, dir_fd=fd), "wb") as stream,
        ):
            stream.write(text.encode())

    def listing(self) -> list[str]:
        with _folder(self.root, "files") as fd:
            return _names(fd)
