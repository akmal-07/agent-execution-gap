"""Offline vector figures. All coordinates use a common 680-unit grid."""
from html import escape

INK, TEAL, GREEN, RED = "#0f172a", "#0891b2", "#059669", "#dc2626"
MUTED, GRID = "#475569", "#dbe5eb"
CODES = "ABCDE"
SCENES = {
    "price_increase": "Price increase",
    "increase_restart": "Increase + restart",
    "exact_boundary": "Exact boundary",
    "unchanged": "Unchanged",
    "price_decrease": "Price decrease",
}
REVERSE = {"price_increase", "increase_restart", "price_decrease"}


def groups(summary):
    return {name[0]: value for name, value in summary["by_condition"].items()}


def rect(x, y, w, h, color):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}" rx="2"/>'


def line(x, y, u, v, color=GRID, width=1):
    return f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{color}" stroke-width="{width}"/>'


def label(x, y, value, color=INK, size=13, anchor="middle"):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'font-family="DejaVu Sans" fill="{color}">{escape(str(value))}</text>')


def svg(title, height, items):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 {height}" '
            f'width="680" height="{height}" role="img"><title>{escape(title)}</title>'
            + "".join(items) + "</svg>")


def calibration():
    out = [rect(50, 8, 13, 13, TEAL), label(72, 20, "Execution query", anchor="start"),
           rect(245, 8, 13, 13, GREEN), label(267, 20, "Recall query", anchor="start")]
    for n in range(0, 51, 10):
        y = 247 - 3.8*n
        out += [line(46, y, 650, y), label(31, y+4, n, MUTED)]
    for i, pair in enumerate([(11, 3), (23, 50), (44, 50)]):
        x = 140 + 197*i
        for dx, n, color in zip((-55, 5), pair, (TEAL, GREEN)):
            h = n*3.8
            out += [rect(x+dx, 247-h, 50, h, color), label(x+dx+25, 240-h, n)]
        out.append(label(x, 270, f"k = {i+1}", INK, 15))
    out += [line(46, 152, 650, 152, RED, 1.6), line(440, 15, 465, 15, RED, 2),
            label(474, 20, "Threshold 25 / 50", RED, anchor="start")]
    return svg("Revised-floor chunk retrieved out of 50", 284, out)


def gap_chart(summary):
    data = groups(summary)
    out = [label(12, 18, "Group", MUTED, 12, "start"), rect(98, 6, 12, 12, TEAL),
           label(118, 17, "Recall", anchor="start"), rect(212, 6, 12, 12, GREEN),
           label(232, 17, "Execution", anchor="start"), label(615, 18, "Right recall", RED),
           label(615, 34, "wrong action", RED)]
    for tick in range(0, 101, 25):
        x = 82 + 3.85*tick
        out += [line(x, 46, x, 310), label(x, 331, f"{tick}%", MUTED)]
    for i, code in enumerate(CODES):
        g = data.get(code, {})
        y = 57 + 54*i
        wrong = (g.get("gap") or {}).get("recall_right_wrong_action")
        out += [label(29, y+15, code, INK, 16), label(615, y+15, "—" if wrong is None else wrong, RED, 16)]
        for j, key in enumerate(("recall_accuracy", "correction_propagation")):
            r = g.get(key) or {}
            v, ci = r.get("rate"), r.get("ci95")
            cy = y + 19*j
            out.append(label(537, cy+4, "—" if v is None else f"{v:.1%}", INK, 12, "end"))
            if v is None:
                continue
            out.append(rect(82, cy-6, v*385, 12, (TEAL, GREEN)[j]))
            if ci and None not in ci:
                a, b = (82+385*t for t in ci)
                out += [line(a, cy, b, cy, INK, 1.7), line(a, cy-4, a, cy+4, INK),
                        line(b, cy-4, b, cy+4, INK)]
    return svg("Recall and execution with Wilson 95% intervals", 342, out)


def heatmap(summary):
    by = {k[0]: v for k, v in summary["by_condition_scenario"].items()}
    out = [label(9, 20, "Execution accuracy", MUTED, 13, "start")]
    for i, code in enumerate(CODES):
        x = 207+96*i
        out.append(label(x+44, 20, code, INK, 15))
        for j, key in enumerate(SCENES):
            y = 31+41*j
            if not i:
                out.append(label(9, y+23, SCENES[key], INK, 14, "start"))
                if key in REVERSE:
                    out.append(rect(185, y+8, 6, 20, GREEN))
            v = ((by.get(code, {}).get(key) or {}).get("correction_propagation") or {}).get("rate")
            color = "#edf2f5" if v is None else ("#065f46" if v >= .9 else "#059669" if v >= .75
                    else "#99e6d4" if v >= .5 else "#fee2e2" if v >= .25 else "#991b1b")
            out += [rect(x, y, 89, 36, color),
                    label(x+44, y+23, "—" if v is None else f"{v:.0%}",
                          "white" if v is not None and (v >= .9 or v < .25) else INK, 14)]
    out.append(label(9, 272, "Reversal accuracy", GREEN, 15, "start"))
    for i, code in enumerate(CODES):
        r = groups(summary).get(code, {}).get("reversal_accuracy") or {}
        out.append(label(251+96*i, 272, "—" if r.get("rate") is None else f"{r['rate']:.1%}", INK, 15))
    return svg("Correct action by scenario and condition", 288, out)


def architecture():
    out = []
    for x, color, title, steps in [
        (5, TEAL, "A / B    Memory alone", ["Minimum price ₹14/kg", "Pending approval at ₹15/kg",
            "New minimum ₹16/kg", "History or retrieved chunks", "Model decides without a check"]),
        (350, GREEN, "D    Irys Blackboard", ["policy_v1   ·   ₹14/kg", "pending_action   ·   approve @ v1",
            "policy_v2   ·   ₹16/kg", "STALE_VERSION_DETECTED", "Re-evaluate, then model decides"])]:
        out += [rect(x, 1, 324, 36, INK), label(x+162, 24, title, "white", 14)]
        for i, step in enumerate(steps):
            y = 47+53*i
            if i:
                out += [line(x+162, y-17, x+162, y-3, color, 2),
                        line(x+157, y-8, x+162, y-3, color, 2),
                        line(x+167, y-8, x+162, y-3, color, 2)]
            alert = i == 3 and x == 350
            out += [rect(x, y, 324, 36, "#fee2e2" if alert else "#eef5f7"),
                    label(x+162, y+23, step, RED if alert else INK, 13)]
    return svg("Two execution paths for the price increase", 302, out)
