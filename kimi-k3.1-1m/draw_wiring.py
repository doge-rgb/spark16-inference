"""Draw the public inference fabric from logical ranks alone. Run with Python 3.10+."""
from pathlib import Path
from xml.sax.saxutils import escape

from topology import GROUPS, layout

OUTPUT = Path(__file__).resolve().parent / "docs" / "wiring.svg"


def render():
    ranks = layout()
    ink, muted, blue = "#102843", "#445D76", "#21619E"
    teal, violet, amber = "#047768", "#6841AC", "#A4480C"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="888" viewBox="0 0 1200 888" '
        'role="img" aria-labelledby="title description">',
        '<title id="title">Kimi K3.1 Pro on 16 GB10 systems</title>',
        '<desc id="description">Two switches with eight 200 GbE branches each. Seven paired hosts '
        'have a second cable. R2 and R9 have one open port each. Two direct links carry the TP ring. '
        'The two switches have no trunk.</desc>',
        '<g font-family="Arial, Helvetica, sans-serif" text-anchor="middle">',
    ]

    def box(x, y, w, h, fill, radius=0, stroke="none"):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" '
                   f'fill="{fill}" stroke="{stroke}" stroke-width="2"/>')

    def text(x, y, value, size, color=ink, bold=False, align="middle"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{700 if bold else 400}" text-anchor="{align}">{escape(value)}</text>')

    def wire(x1, x2, y, color, width=4, gap=False):
        dash = ' stroke-dasharray="8 9"' if gap else ''
        svg.append(f'<path d="M{x1} {y}H{x2}" stroke="{color}" stroke-width="{width}"{dash}/>')

    def pin(x, y, color, empty=False):
        svg.append(f'<circle cx="{x}" cy="{y}" r="6" stroke="{color}" stroke-width="3" '
                   f'fill="{"white" if empty else color}"/>')

    box(0, 0, 1200, 888, "#F7FAFD")
    text(36, 45, "KIMI K3.1 PRO    /    TP16    •    EP2    •    PP1", 18, blue, True, "start")
    text(34, 92, "16 GB10 systems on two switches", 38, ink, True, "start")
    text(1166, 48, "16 switch branches", 21, blue, True, "end")
    text(1166, 83, "7 direct links", 21, teal, True, "end")
    for x, side in ((32, "A"), (944, "B")):
        box(x, 122, 224, 626, ink, 16)
        text(x + 112, 161, "Switch " + side, 26, "white", True)
        text(x + 112, 189, "4 × (2 × 200 GbE)", 18, "#D3E6FF")
        for cage in range(4):
            y = 244 + 132 * cage
            box(x + 14, y - 28, 196, 122, "#234364", 10)
            outer, inner = (x + 62, x + 159) if side == "A" else (x + 162, x + 65)
            text(outer, y + 41, f"Q{cage + 1}", 26, "white", True)
            for offset, branch in ((0, "a"), (66, "b")):
                text(inner, y + offset + 7, branch, 22, "#C3E2FF", True)

    for x, heading in ((374, "GROUP A"), (600, "HOST TO HOST"), (826, "GROUP B")):
        text(x, 174, heading, 18, muted, True)
    for slot, (left, right) in enumerate(zip(*GROUPS)):
        y = 244 + 66 * slot
        active = ranks[left].partner is not None
        assert ranks[left].partner == (right if active else None)
        assert ranks[right].partner == (left if active else None)
        ring = (left - right) % len(ranks) in (1, len(ranks) - 1)
        assert active or not ring
        color = (violet if ring else teal) if active else amber
        svg.append(f'<g id="pair-{left}-{right}">')
        wire(256, 316, y, blue)
        wire(884, 944, y, blue)
        for x in (286, 914):
            text(x, y - 9, "200G", 16, blue, True)
        wire(432, 768, y, color, 5 if active else 3, not active)
        for x, rank, port, peer in ((374, left, 316, 432), (826, right, 884, 768)):
            box(x - 58, y - 24, 116, 48, "white", 9, "#BED0E0")
            text(x, y + 9, f"R{rank}", 26, ink, True)
            pin(port, y, blue)
            pin(peer, y, color, not active)
        label = ("200 GbE · TP ring" if ring else "200 GbE") if active else "No cable"
        width = 202 if ring else 136
        box(600 - width // 2, y - 18, width, 36, "#F7FAFD")
        text(600, y + 7, label, 21, color, True)
        svg.append("</g>")

    for x, color, label in ((38, blue, "Switch branch"), (336, teal, "Direct pair"),
                             (604, violet, "Direct pair on TP ring"), (953, amber, "Open ports")):
        wire(x, x + 48, 783, color, 4, color == amber)
        text(x + 62, 790, label, 20, ink, True, "start")
    text(600, 831, "All active links run at 200 GbE. No switch-to-switch trunk is used.", 20, muted)
    text(600, 861, "R denotes a logical rank. Q1–Q4 and branches a/b illustrate one possible port order.", 19, muted)
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    OUTPUT.write_text(render(), encoding="utf-8")
