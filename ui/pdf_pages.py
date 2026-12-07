"""The pages of a PDF as PNGs. The chosen best_context passage is highlighted in yellow on the lines where the page's
own text layer has them (each found once, word for word); there is no box around it. A program
of its own (pypdfium2 + Pillow): pdfium is not thread-safe and may crash on a broken file, so it does not run inside
the app. No Streamlit here.
"""

import io
import json
import re
import subprocess
import sys
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import IO, Any

Box = tuple[float, float, float, float]  # left, top, right, bottom as fractions of the displayed page
Group = tuple[str, ...]  # the lines of one passage on a page
WASH = (255, 214, 102)  # the highlight: multiplied over the page, so the text stays black and readable
BRIDGE = 1.5  # lines bridged across, in line pitches, when the first column run (where to scroll to) is found
WORD_GAP = 0.015  # of the page's width: rects of one line closer than this are one line (a column gutter is wider)
WIDTH = 1460  # Streamlit shrinks and re-encodes anything wider, on every rerun
SHORTEST = 16  # letters: a shorter line is found in too many places


@dataclass(frozen=True)
class Drawn:
    """One page as drawn. `marks`: for each group asked, whether any of it is marked; `spots`: where (to scroll to)."""

    number: int
    png: bytes = b""
    marks: tuple[bool, ...] = ()
    spots: tuple[Box | None, ...] = ()
    problem: str = ""


class Pages:
    """The drawing of one PDF's pages, nearest to `first` first, as they come; a page in `skip` is not drawn.
    `sizes` is known as soon as the object is made: the width and height of every page, in points."""

    def __init__(self, pdf: Path, groups: dict[int, tuple[Group, ...]], first: int, skip: set[int], width: int = WIDTH):
        asked = json.dumps([str(pdf), {str(n): g for n, g in groups.items()}, first, sorted(skip), width]).encode()
        command = [sys.executable, "-I", str(Path(__file__).resolve())]
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        self.timer = threading.Timer(120, self.process.kill)  # a page that never ends
        self.timer.start()
        assert self.process.stdin and self.process.stdout
        self.process.stdin.write(asked)
        self.process.stdin.close()
        self.out: IO[bytes] = self.process.stdout
        head = self.out.readline()
        try:
            self.sizes: list[tuple[float, float]] = [tuple(s) for s in json.loads(head)]  # type: ignore[misc]
        except (ValueError, TypeError):  # nothing, or not the sizes: the worker could not open the file
            self.close()
            raise RuntimeError("This PDF cannot be drawn.") from None

    def __iter__(self) -> Iterator[Drawn]:
        """The pages as they come; if the worker dies (a broken file, or too slow), the rest do not come."""
        try:
            while line := self.out.readline():
                try:
                    said = json.loads(line)
                except ValueError:  # a broken line: the rest cannot be trusted
                    break
                png = self.out.read(length := said.pop("length"))
                if len(png) < length:  # cut off in the middle of a page: that page is not kept
                    break
                spots = tuple(tuple(b) if b else None for b in said.pop("spots"))
                yield Drawn(png=png, marks=tuple(said.pop("marks")), spots=spots, **said)  # type: ignore[arg-type]
        finally:
            self.close()

    def close(self) -> None:
        self.timer.cancel()
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()


def serve(path: str, groups: dict[str, list[list[str]]], first: int, skip: list[int], width: int) -> None:
    """The program: the sizes on one line, then each page as a line about it and its PNG."""
    import pypdfium2 as pdfium

    doc, out = pdfium.PdfDocument(path), sys.stdout.buffer
    out.write(json.dumps([doc[n].get_size() for n in range(len(doc))]).encode() + b"\n")
    out.flush()
    order = sorted(range(1, len(doc) + 1), key=lambda n: (abs(n - first), n))
    for number in (n for n in order if n not in skip):
        asked = [tuple(g) for g in groups.get(str(number), [])]
        said: dict[str, Any] = {"number": number, "marks": [], "spots": [], "problem": ""}
        try:
            png, said["marks"], said["spots"] = draw(doc[number - 1], asked, width)
        except Exception:  # one page that cannot be drawn does not stop the others
            png, said["problem"] = b"", "This page of the PDF cannot be drawn."
        out.write(json.dumps({**said, "length": len(png)}).encode() + b"\n" + png)
        out.flush()


def draw(page: Any, groups: list[Group], width: int) -> tuple[bytes, list[bool], list[Box | None]]:
    """The page with the lines of each group highlighted in yellow (multiplied, so the text stays black); no box.
    `spots`: per group, the box of its first column run, where the passage starts (the place to zoom and scroll to)."""
    from PIL import Image, ImageChops, ImageDraw

    image = page.render(scale=width / page.get_size()[0]).to_pil().convert("RGB")
    width, height = image.size
    wash, sure, spots = Image.new("RGB", image.size, "white"), [], []
    pen, finder = ImageDraw.Draw(wash), Finder(page) if groups and not page.get_rotation() else None
    for lines in groups:
        marks = [m for line in lines for m in (finder.marks(line) if finder else [])]
        runs = column_runs(marks)
        sure.append(bool(runs))
        spots.append(runs[0] if runs else None)
        for x0, y0, x1, y1 in marks:
            pen.rectangle((x0 * width - 2, y0 * height - 2, x1 * width + 2, y1 * height + 2), fill=WASH)
    if any(sure):
        image = ImageChops.multiply(image, wash)
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue(), sure, spots


def column_runs(marks: list[Box]) -> list[Box]:
    """The matched line boxes as runs: one per column, split where the gap between lines is more than BRIDGE line
    heights (pitch), so a short unmatched line in between (a table row) stays inside. Boxes on one baseline are one
    line first; lines are put into columns narrowest first, so a full-width title cannot join two columns (it joins
    the column it starts at), and a run spans its column's usual width, not a title's. The clustering does not depend
    on the order of the lines; the runs come in reading order (the run of the passage's first line first)."""
    if not marks:
        return []
    columns: list[list[tuple[int, Box]]] = []  # (the line's place in the passage, its box)
    for n, m in sorted(same_line(marks), key=lambda x: (x[1][2] - x[1][0], x[0])):
        fits = [c for c in columns if overlap([b for _, b in c], m)]
        if fits:  # a wide line that fits several columns (a title) joins the one whose left edge it starts at
            min(fits, key=lambda c: abs(span([b for _, b in c])[0] - m[0])).append((n, m))
        else:
            columns.append([(n, m)])
    line = pitch(columns, marks)
    runs: list[tuple[int, Box]] = []
    for col in columns:
        left, right = span([b for _, b in col])
        order = sorted(col, key=lambda x: x[1][1])
        first, top, bottom = order[0][0], order[0][1][1], order[0][1][3]
        for n, m in order[1:]:
            if m[1] - bottom <= BRIDGE * line:
                first, bottom = min(first, n), max(bottom, m[3])
            else:
                runs.append((first, (left, top, right, bottom)))
                first, top, bottom = n, m[1], m[3]
        runs.append((first, (left, top, right, bottom)))
    return [r for _, r in sorted(runs)]


def same_line(marks: list[Box]) -> list[tuple[int, Box]]:
    """(place, box) per line: rects of one line (one baseline, a word gap apart) merged, so that a line matched as
    two rects is one line, never a second column."""
    out: list[tuple[int, Box]] = []
    for n, m in sorted(enumerate(marks), key=lambda x: (x[1][1], x[1][0])):
        if out:
            k, b = out[-1]
            shared = min(b[3], m[3]) - max(b[1], m[1])
            if shared >= 0.5 * min(b[3] - b[1], m[3] - m[1]) and m[0] - b[2] <= WORD_GAP and b[0] - m[2] <= WORD_GAP:
                out[-1] = (min(k, n), (min(b[0], m[0]), min(b[1], m[1]), max(b[2], m[2]), max(b[3], m[3])))
                continue
        out.append((n, m))
    return out


def span(boxes: list[Box]) -> tuple[float, float]:
    """A column's usual left and right edge: the narrowest median edges of its lines (a wide title does not count)."""
    lefts, rights = sorted(b[0] for b in boxes), sorted(b[2] for b in boxes)
    return lefts[len(lefts) // 2], rights[(len(rights) - 1) // 2]


def pitch(columns: list[list[tuple[int, Box]]], marks: list[Box]) -> float:
    """The line height of the page's text: the median distance from one matched line's top to the next one's in a
    column (one skipped short line is then about 1.3 of it); with a single line, 1.2 of its box height."""
    height = sorted(m[3] - m[1] for m in marks)[len(marks) // 2] or 0.01
    steps = []
    for col in columns:
        tops = sorted(b[1] for _, b in col)
        steps += [b - a for a, b in zip(tops, tops[1:], strict=False) if 0.5 * height < b - a < 3 * height]
    return sorted(steps)[len(steps) // 2] if steps else 1.2 * height


def overlap(column: list[Box], m: Box) -> bool:
    """Whether a line box lies in a column: it overlaps the column's span (its lines' median edges, so one wide title
    line does not join two columns) by half of the narrower of the two."""
    left, right = span(column)
    shared = min(right, m[2]) - max(left, m[0])
    return shared > 0.5 * min(right - left, m[2] - m[0])


class Finder:
    """The letters and digits of a page's text layer, to find a line of a passage in."""

    def __init__(self, page: Any):
        from pypdfium2 import raw as pdfium_c

        self.page, self.text = page, page.get_textpage()
        units = [pdfium_c.FPDFText_GetUnicode(self.text, n) for n in range(self.text.count_chars())]
        chars = [chr(u) for u in units]  # one per index; a letter beyond U+FFFF has two, the second says nothing
        for n, (high, low) in enumerate(pairwise(units)):
            if 0xD800 <= high < 0xDC00 <= low < 0xE000:
                chars[n], chars[n + 1] = chr(0x10000 + ((high - 0xD800) << 10) + low - 0xDC00), " "
        self.at = kept("".join(chars))
        self.hay = "".join(plain(chars[i]) for i in self.at)

    def marks(self, line: str) -> list[Box]:
        """Where a line is on the page, if it is there once; else where its sentences are, each found once."""
        found = self._once(letters(line))
        if found is not None:
            return found
        pieces = [s for s in re.split(r"(?<=[.;:!?])\s+", line) if s.strip()]
        out: list[Box] = []
        for piece in pieces if len(pieces) > 1 else ():
            out += self._once(letters(piece)) or []
        return out

    def _once(self, needle: str) -> list[Box] | None:
        first = self.hay.find(needle)
        if len(needle) < SHORTEST or first < 0 or self.hay.find(needle, first + 1) >= 0:
            return None
        start, stop = self.at[first], self.at[first + len(needle) - 1] + 1
        rects = [self.text.get_rect(n) for n in range(self.text.count_rects(start, stop - start))]
        (w, h), (left, bottom, _, _) = self.page.get_size(), self.page.get_bbox()
        return [((a - left) / w, 1 - (d - bottom) / h, (c - left) / w, 1 - (b - bottom) / h) for a, b, c, d in rects]


def plain(c: str) -> str:
    low = c.lower()
    return "-" if c in "−–—‐‑\xad\x02" else low if len(low) == 1 else c


def kept(text: str) -> list[int]:
    """Where the characters are that decide whether two texts say the same: letters, digits, and what belongs to a
    number, its sign and its point. Spaces, line ends and other punctuation differ between a page and its parse."""
    text, at = "".join(map(plain, text)) + " ", []
    for i, c in enumerate(text[:-1]):
        before, after = text[i - 1] if i else " ", text[i + 1]
        sign = c == "-" and after.isdigit() and not before.isalnum()
        point = c == "." and after.isdigit() and before.isdigit()
        if c.isalnum() or sign or point:
            at.append(i)
    return at


def letters(text: str) -> str:
    return "".join(plain(text[i]) for i in kept(text))


if __name__ == "__main__":
    serve(*json.load(sys.stdin))
