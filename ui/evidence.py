"""The passages an answer rests on (backend's best_context), as the screens show them."""

import re
from html import escape
from itertools import pairwise

from . import look
from .model import Passage

def is_row(line: str) -> bool:
    return line.startswith("|") and line.rstrip("\n").endswith("|")


def is_table(text: str) -> bool:
    """Docling stores a table as rows of cells between pipes."""
    return sum(map(is_row, text.splitlines())) >= 2


NUMBER = re.compile(r"[-+]?\d+(?:[.,]\d+)*%?")


def terms(answer: str) -> list[str]:
    """The pieces of a concise answer worth finding in a passage: its items (split at commas, semicolons, "and" and
    "label: value"), 3 characters or more, and every number in it (so "Precision: 0.96" finds "0.96")."""
    found = (t.strip(" .;:*()[]\"'") for t in re.split(r"[,;\n]| and |:\s", answer or ""))
    words = {t for t in found if len(t) >= 3}
    numbers = {n.rstrip(".,") for n in NUMBER.findall(answer or "") if len(n.strip("+-")) >= 2}
    return sorted(words | numbers, key=lambda t: (-len(t), t))[:16]  # longest first (so they win), then fixed


def marked(text: str, words: list[str]) -> str:
    """The text, escaped, with every occurrence of the words marked."""
    if not words:
        return escape(text)
    # whole words only: "rate" is not marked inside "accurate", "0.96" not inside "10.965", "234" not inside "12,234"
    pattern = re.compile(r"(?<![\w.])(?<!\d,)(?:" + "|".join(re.escape(w) for w in words) + r")(?!\w|[.,]\d)", re.I)
    out, at = [], 0
    for m in pattern.finditer(text):
        out += [escape(text[at : m.start()]), f"<mark>{escape(m.group())}</mark>"]
        at = m.end()
    return "".join(out) + escape(text[at:])


def table(text: str, words: list[str]) -> str:
    rows = []
    for line in text.splitlines():
        if is_row(line):
            if re.fullmatch(r"\|[\s|:-]*\|", line.strip()):
                continue  # the line under the header
            edges = [m.start() for m in re.finditer(r"\|", line)]
            cells = "".join(f"<td>{marked(line[a + 1 : b].strip(), words)}</td>" for a, b in pairwise(edges))
            rows.append(f"<tr>{cells}</tr>")
        elif line.strip():
            rows.append(f'<tr><td class="caption" colspan="99">{marked(line, words)}</td></tr>')
    return f'<div class="scroll"><table>{"".join(rows)}</table></div>'


def card(p: Passage, answer: str = "") -> str:
    """A passage where it stands: under its section, on its page; the answer's words in it marked."""
    words, text = terms(answer), p.text.strip()
    if not text:
        body = '<p class="quiet">The text of this passage is not stored with this extraction.</p>'
    elif is_table(text):
        body = table(text, words)
    else:
        lines = text.splitlines()
        if lines and lines[0].strip() == p.section.split(" > ")[-1].strip():  # the heading repeats the title
            text = "\n".join(lines[1:]).strip()
        body = marked(text, words)
    score = f" · score {p.score:.2f}" if p.score is not None else ""
    title = f"{escape(p.section.split(' > ')[-1] or 'Front matter')} <span>{look.page_of(p)}{score}</span>"
    return f'<div class="passage"><h4>{title}</h4>{body}</div>'
