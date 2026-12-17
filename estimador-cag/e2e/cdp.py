"""What the tests ask Chromium directly, through the Chrome DevTools Protocol.

Playwright drives the page as a user would. These helpers are for what a user
does not do: look at the traffic, read the console, pretend to be a phone and
film the screen.
"""

import subprocess
import tempfile
from base64 import b64decode
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import imageio_ffmpeg
from playwright.sync_api import CDPSession

LAST_FRAME_SECONDS = 2.5
WIDTH = {".mp4": 1280, ".gif": 900}
# A GIF has 256 colours at most: it gets a palette of its own instead of the generic one.
FILTERS = {
    ".mp4": "fps=15,scale={width}:-2:flags=lanczos,format=yuv420p",
    ".gif": "fps=6,scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];"
    "[b][p]paletteuse=dither=none:diff_mode=rectangle",
}


class Recorder:
    """The frames Chromium paints between `start` and `stop`, each with its instant."""

    def __init__(self, cdp: CDPSession) -> None:
        self._cdp, self._frames = cdp, []
        cdp.on("Page.screencastFrame", self._keep)

    def _keep(self, event: dict) -> None:
        self._frames.append((event["metadata"]["timestamp"], event["data"]))
        # Chromium sends no more frames until this one is acknowledged.
        self._cdp.send("Page.screencastFrameAck", {"sessionId": event["sessionId"]})

    def __len__(self) -> int:
        return len(self._frames)

    @contextmanager
    def filming(self) -> Iterator[None]:
        self._cdp.send("Page.startScreencast", {"format": "png"})
        try:
            yield
        finally:
            self._cdp.send("Page.stopScreencast")

    def save(self, *paths: Path) -> None:
        """Write the film in the format of each path (.mp4 or .gif).

        Chromium only sends a frame when something changes, so each one lasts
        until the next: that is what the list for ffmpeg says.
        """
        times = [time for time, _ in self._frames]
        lasting = [b - a for a, b in zip(times, times[1:], strict=False)] + [LAST_FRAME_SECONDS]
        with tempfile.TemporaryDirectory() as folder:
            lines = []
            for number, ((_, data), seconds) in enumerate(zip(self._frames, lasting, strict=True)):
                name = f"{number:05}.png"
                (Path(folder) / name).write_bytes(b64decode(data))
                lines += [f"file {name}", f"duration {max(seconds, 0.001):.4f}"]
            (Path(folder) / "frames.txt").write_text("\n".join([*lines, f"file {name}"]))
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                kind = path.suffix
                subprocess.run(
                    [
                        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                        "-f", "concat", "-i", "frames.txt",
                        "-filter_complex", FILTERS[kind].format(width=WIDTH[kind]),
                        *(["-movflags", "+faststart", "-crf", "24"] if kind == ".mp4" else []),
                        str(path.resolve()),
                    ],
                    cwd=folder,
                    check=True,
                )  # fmt: skip


class Traffic:
    """Every address the page contacts, WebSockets included."""

    def __init__(self, cdp: CDPSession) -> None:
        self.urls: list[str] = []
        cdp.on("Network.requestWillBeSent", lambda event: self.urls.append(event["request"]["url"]))
        cdp.on("Network.webSocketCreated", lambda event: self.urls.append(event["url"]))
        cdp.send("Network.enable")

    @property
    def hosts(self) -> set[str]:
        """Hosts on the network; data: and blob: never leave the browser."""
        return {urlsplit(url).netloc for url in self.urls if not url.startswith(("data:", "blob:"))}


class Console:
    """The errors a developer would see in the console."""

    def __init__(self, cdp: CDPSession) -> None:
        self.errors: list[str] = []
        cdp.on("Runtime.exceptionThrown", lambda e: self.errors.append(e["exceptionDetails"]["text"]))
        cdp.on("Log.entryAdded", self._keep)
        cdp.send("Runtime.enable")
        cdp.send("Log.enable")

    def _keep(self, event: dict) -> None:
        if event["entry"]["level"] == "error":
            self.errors.append(f"{event['entry']['text']} {event['entry'].get('url', '')}")


def choose_files(cdp: CDPSession, selector: str, *paths: Path) -> None:
    """Give real files on disk to an <input type="file">, as the file dialog does."""
    # Held by reference: a node id dies if Streamlit repaints the form in between.
    found = cdp.send("Runtime.evaluate", {"expression": f"document.querySelector({selector!r})"})
    cdp.send(
        "DOM.setFileInputFiles",
        {"objectId": found["result"]["objectId"], "files": [str(p.resolve()) for p in paths]},
    )
