"""Fetch a pinned inference bundle from a private GitHub release."""

import os
from pathlib import Path
import re
import shutil
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import ZipFile

from src.inference import BUNDLE_FILES, file_digest


MAX_BUNDLE_BYTES = 32 * 1024 * 1024
FILES = (*BUNDLE_FILES, "manifest.json")


class HTTPSRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, request, file, code, msg, headers, newurl):
        if not newurl.startswith("https://"):
            raise ValueError("Bundle downloads require HTTPS.")
        return super().redirect_request(request, file, code, msg, headers, newurl)


def fetch_bundle(directory: Path):
    repo = os.environ.get("STORYLAB_BUNDLE_REPO", "")
    asset = os.environ.get("STORYLAB_BUNDLE_ASSET_ID", "")
    digest = os.environ.get("STORYLAB_BUNDLE_SHA256", "")
    token = os.environ.get("STORYLAB_BUNDLE_TOKEN", "")
    if (
        not re.fullmatch(r"[\w.-]+/[\w.-]+", repo)
        or not re.fullmatch(r"[0-9]+", asset)
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
        or not token
    ):
        raise ValueError("Configure the private bundle repository, asset ID, checksum, and read token.")

    request = Request(
        f"https://api.github.com/repos/{repo}/releases/assets/{asset}",
        headers={"Accept": "application/octet-stream", "User-Agent": "StoryLab"},
    )
    # Authorize the GitHub API request only. The redirect uses its own signed URL.
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    archive = directory / "bundle.zip"
    with build_opener(HTTPSRedirectHandler()).open(request, timeout=30) as response, archive.open("wb") as file:
        size = 0
        while chunk := response.read(128 * 1024):
            size += len(chunk)
            if size > MAX_BUNDLE_BYTES:
                raise ValueError("Bundle download exceeds the size limit.")
            file.write(chunk)
    if file_digest(archive) != digest:
        raise ValueError("Hosted bundle checksum mismatch.")

    with ZipFile(archive) as source:
        entries = source.infolist()
        if sorted(entry.filename for entry in entries) != sorted(FILES):
            raise ValueError("Bundle archive must contain the four expected files.")
        if sum(entry.file_size for entry in entries) > MAX_BUNDLE_BYTES:
            raise ValueError("Unpacked bundle exceeds the size limit.")
        for entry in entries:
            with source.open(entry) as item, (directory / entry.filename).open("xb") as output:
                shutil.copyfileobj(item, output)
