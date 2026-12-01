"""Building an SVG drawing one element at a time.

The model writes elements in document order and SVG paints in that order, so a
drawing can be assembled by rendering each element once and compositing it onto
the canvas. Re-rasterising the whole document for every frame does the same work
again and again; this does it once per element.
"""

import re
import subprocess
from pathlib import Path

from PIL import Image

SVG_OPEN = re.compile(r"<svg\b[^>]*>", re.DOTALL)
TAG_NAME = re.compile(r"<([\w:]+)")
NOT_DRAWN = {"defs", "style", "title", "desc", "metadata"}


def parse(body):
    root = []
    stack, i = [root], 0
    while i < len(body):
        if body[i] != "<":
            j = body.find("<", i)
            j = len(body) if j < 0 else j
            text = body[i:j].strip()
            if text:
                stack[-1].append(text)
            i = j
            continue
        if body.startswith("<!--", i):
            i = body.index("-->", i) + 3
            continue
        j = body.index(">", i) + 1
        tag = body[i:j]
        if tag.startswith("</"):
            stack.pop()
        elif tag.endswith("/>"):
            stack[-1].append(tag)
        else:
            node = [tag, []]
            stack[-1].append(node)
            stack.append(node[1])
        i = j
    return root


def serialize(nodes):
    out = []
    for node in nodes:
        if isinstance(node, str):
            out.append(node)
        else:
            tag, children = node
            name = TAG_NAME.match(tag).group(1)
            out.append(tag if tag.endswith("/>") else tag + "".join(serialize(children)) + f"</{name}>")
    return out


def units(svg):
    """(head, defs, units), where a unit is one leaf or one group carrying opacity.

    A group with its own opacity has to be composited as a whole, because its
    members are blended together before they reach the page.
    """
    m = SVG_OPEN.search(svg)
    head, body = svg[: m.end()], svg[m.end() :]
    if body.rstrip().endswith("</svg>"):
        body = body.rstrip()[: -len("</svg>")]
    defs, found = [], []

    def walk(nodes, ancestors):
        for node in nodes:
            if isinstance(node, str):
                if ancestors:
                    found.append((list(ancestors), node))
                continue
            tag, children = node
            name = TAG_NAME.match(tag).group(1)
            if name in NOT_DRAWN:
                defs.append(tag + "".join(serialize(children)) + f"</{name}>")
            elif name == "g" and "opacity" not in tag:
                walk(children, ancestors + [tag])
            else:
                found.append((list(ancestors), tag + "".join(serialize(children)) + f"</{name}>"))

    walk(parse(body), [])
    return head, defs, found


class Painter:
    """Draws the units of one SVG onto a transparent canvas, each rendered once."""

    def __init__(self, svg, size, tmp):
        self.head, self.defs, self.units = units(svg)
        self.size = size
        self.tmp = Path(tmp)
        self.drawn = 0
        self.canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))

    def document(self, i):
        ancestors, text = self.units[i]
        parts = [self.head, "".join(self.defs)]
        parts.extend(ancestors)
        parts.append(text)
        parts.extend(f"</{TAG_NAME.match(t).group(1)}>" for t in reversed(ancestors))
        parts.append("</svg>")
        return "".join(parts)

    def _tile(self, i):
        svg_path = self.tmp / f"u{i:04d}.svg"
        png_path = self.tmp / f"u{i:04d}.png"
        svg_path.write_text(self.document(i))
        subprocess.run(
            ["rsvg-convert", "-w", str(self.size), "-h", str(self.size), "-b", "none",
             str(svg_path), "-o", str(png_path)],
            check=True,
        )
        return Image.open(png_path).convert("RGBA")

    def advance(self, k):
        while self.drawn < min(k, len(self.units)):
            self.canvas.alpha_composite(self._tile(self.drawn))
            self.drawn += 1
        return self.canvas

    def count_in(self, prefix):
        """How many units are complete in a prefix of the model's output."""
        return sum(1 for _, text in self.units if text in prefix)
