"""Pipeline 0 (example only): write synthetic data where the example config expects it, so the
whole workflow can be run before real data exists.

Writes ``data.cleaned_table`` and each group's ``scoring_input``. Refuses to overwrite existing
files unless ``--force``. Delete this module once the project has real data.

    python -m pipelines.make_example_data
"""
from __future__ import annotations

import argparse

from etl.load.load_data import write_table
from src.utils.config import load_config, resolve_path
from src.utils.synthetic import make_cleaned_table, make_scoring_input


def run(cfg: dict, n_rows: int = 800, n_scoring: int = 5000, force: bool = False) -> dict:
    d = cfg["data"]
    targets = {"cleaned_table": resolve_path(cfg, d["cleaned_table"])}
    for name, g in cfg["groups"].items():
        if g.get("scoring_input") and g.get("filter_value") is not None:
            targets[name] = resolve_path(cfg, g["scoring_input"])
    existing = [str(p) for p in targets.values() if p.exists()]
    if existing and not force:
        raise FileExistsError(f"Refusing to overwrite {existing}; pass --force")

    write_table(make_cleaned_table(n_rows, seed=0, id_col=d["id_col"], group_col=d.get("group_col") or "group",
                                   target=d["target"]), targets.pop("cleaned_table"))
    for i, (name, path) in enumerate(targets.items(), start=1):
        value = cfg["groups"][name]["filter_value"]
        write_table(make_scoring_input(n_scoring, seed=i, group_value=value, id_col=d["id_col"],
                                       group_col=d.get("group_col") or "group"), path)
    written = [d["cleaned_table"]] + [cfg["groups"][n]["scoring_input"] for n in targets]
    print("Wrote synthetic data:", *written, sep="\n  ")
    return {"written": written}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", type=int, default=800)
    p.add_argument("--scoring-rows", type=int, default=5000)
    p.add_argument("--force", action="store_true")
    p.add_argument("--config", default=None)
    a = p.parse_args(argv)
    run(load_config(a.config), a.rows, a.scoring_rows, a.force)


if __name__ == "__main__":
    main()
