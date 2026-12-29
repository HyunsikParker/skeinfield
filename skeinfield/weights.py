"""Fetch the two public, pinned checkpoints. Prediction itself stays offline."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import HTTPRedirectHandler, build_opener


@dataclass(frozen=True)
class Checkpoint:
    filename: str
    url: str
    size: int
    digest: str

    def verify(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing. Run 'skeinfield fetch' first.")
        if path.stat().st_size == self.size:
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() == self.digest:
                    return
        raise ValueError(f"wrong size or SHA-256 for {self.filename}")

    def fetch(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        final = directory / self.filename
        if final.exists():
            self.verify(final)
            return final
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
            temp = Path(stream.name)
        try:
            with (
                build_opener(_HttpsOnly).open(self.url, timeout=90) as response,
                temp.open("wb") as f,
            ):
                while part := response.read(1024**2):
                    if f.tell() + len(part) > self.size:
                        raise ValueError(f"unexpected size for {self.filename}")
                    f.write(part)
            self.verify(temp)
            # A second fetch may have finished in parallel. Don't replace its file.
            try:
                os.link(temp, final)
            except FileExistsError:
                self.verify(final)
            except OSError:
                # Some removable filesystems do not implement hard links.
                with final.open("xb") as out, temp.open("rb") as src:
                    shutil.copyfileobj(src, out, 1024**2)
                self.verify(final)
        finally:
            temp.unlink(missing_ok=True)
        return final


class _HttpsOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith("https://"):
            raise ValueError("checkpoint redirect requires HTTPS")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


M7 = Checkpoint(
    "m7.pth",
    "https://huggingface.co/scrollprize/surface_m7_nnunet/resolve/"
    "cd83ccf7e1d58b70bd9074a9a7e158cd2c894f20/fold_0/checkpoint_best.pth",
    820473701,
    "17465b77591b794638e671f1a9f79c4cf1e79821f302e6fc235e3725e5da7d7e",
)
V4 = Checkpoint(
    "v4.pth",
    "https://huggingface.co/domenicor046/reader-v4/resolve/"
    "56c942feb458384fc0c7848934f67f3c6d393aaf/reader-v4.pth",
    138383307,
    "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb",
)
