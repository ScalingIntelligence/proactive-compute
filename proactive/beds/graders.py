from __future__ import annotations
import re


def exact_int(pred, gold):
    p = (pred or "").strip()
    if not p:
        return (0, "empty")
    g = re.sub("[^0-9]", "", str(gold))
    m = re.fullmatch("[^0-9]*?(\\d{1,4})[^0-9]*", p)
    if m:
        return (int(int(m.group(1)) == int(g)), f"exact:{m.group(1)}vs{g}")
    nums = re.findall("\\d{1,4}", p)
    if not nums:
        return (0, "no_integer")
    return (int(int(nums[-1]) == int(g)), f"last:{nums[-1]}vs{g}")
