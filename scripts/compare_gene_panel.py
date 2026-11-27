"""Check which genes of a run are on an outside gene list (for example a sequencing panel).

Run from the repo root (cmd.exe, one line):
    uv run python scripts/compare_gene_panel.py --run runs\\<run folder>
        --panel reference\\panel_snv_indel_genes.txt

--run      a run folder with de_genes.csv (its significant genes are used), or use
--genes    a text or CSV file with one gene per line (first column) instead
--panel    the outside list: gene names separated by commas, spaces or new lines;
           lines starting with # are comments
--out      optional CSV with every gene of the run and whether it is on the panel

Names are compared without regard to upper or lower case. Genes are matched by symbol only, so a
gene listed under an older or different name on one side is not found; the script prints the
panel names it read so you can check them.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


def read_panel(path: Path) -> list[str]:
    """Gene names from a text file: separated by commas, spaces or new lines; # starts a comment."""
    names: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0]
        names += [token for token in re.split(r"[,\s;]+", line) if token]
    seen: set[str] = set()
    return [n for n in names if not (n.upper() in seen or seen.add(n.upper()))]


def read_run_genes(run_dir: Path) -> list[str]:
    """The significant genes of a run's de_genes.csv, in its order."""
    path = run_dir / "de_genes.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: use a replication or DE-selection run folder")
    table = pd.read_csv(path)
    return [str(g) for g in table.loc[table["significant"].astype(bool), "gene"]]


def read_gene_file(path: Path) -> list[str]:
    """One gene per line (first column of a CSV, a header named gene is skipped)."""
    table = pd.read_csv(path, header=None, usecols=[0], dtype=str)
    genes = [g.strip() for g in table[0].dropna() if g.strip()]
    return genes[1:] if genes and genes[0].lower() == "gene" else genes


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", help="run folder with de_genes.csv")
    source.add_argument("--genes", help="file with one gene per line")
    parser.add_argument("--panel", required=True, help="text file with the outside gene list")
    parser.add_argument("--out", help="optional CSV: every gene of the run and whether it matched")
    args = parser.parse_args()

    genes = read_run_genes(Path(args.run)) if args.run else read_gene_file(Path(args.genes))
    panel = read_panel(Path(args.panel))
    on_panel = {g.upper() for g in panel}
    matched = [g for g in genes if g.upper() in on_panel]

    print(f"Our genes: {len(genes)}   Panel genes: {len(panel)}")
    print(f"Matching: {len(matched)} of {len(genes)}")
    for gene in matched:
        print(f"  {gene}")
    print(f"Not on the panel: {', '.join(g for g in genes if g.upper() not in on_panel)}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"gene": genes, "on_panel": [g.upper() in on_panel for g in genes]}).to_csv(
            out, index=False
        )
        print(f"Written: {out}")


if __name__ == "__main__":
    main()
