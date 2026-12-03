import re

ARM_RE = re.compile("^(none|neutral|[rd]\\d+|p\\d+x\\d+|[a-z][a-z0-9_]*)$")


def parse_arms(arms):
    bad = [a for a in arms if not ARM_RE.match(a)]
    if bad:
        raise SystemExit(
            f"unknown arm names {bad}; arms look like none|neutral|r<tok>|d<tok>|p<tok>x<k>|<static arm name> (bed-provided static artifact)"
        )
    r = sorted((int(a[1:]) for a in arms if a[0] == "r" and a[1:].isdigit()))
    d = sorted(
        {int(a[1:]) for a in arms if a[0] == "d" and a[1:].isdigit()}
        | {int(a[1:].split("x")[0]) for a in arms if a[0] == "p" and a[1:].split("x")[0].isdigit()}
    )
    return (r, d)
