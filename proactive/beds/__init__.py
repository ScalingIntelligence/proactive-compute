from .aime import Aime
from .arc import Arc
from .hmmt import Hmmt
from .mir import Mir
from .repo import Studybench, StudybenchOpen, SweqaPro, SweqaProOpen
from .harvey import HarveyFirm

BEDS = {b.name: b for b in (Aime, Hmmt, Mir, Arc, Studybench, StudybenchOpen, SweqaPro, SweqaProOpen, HarveyFirm)}


def make_bed(name, cfg):
    if name not in BEDS:
        raise SystemExit(f"unknown bed {name!r}; have {sorted(BEDS)}")
    return BEDS[name](cfg or {})
