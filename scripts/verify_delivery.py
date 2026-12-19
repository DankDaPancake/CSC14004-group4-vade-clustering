"""Audit the deliverable from the repository root. --online needs no W&B credentials."""

import argparse
import json
import math
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

PROJECT = "csc14004-group4-vade"
ENTITY = "tmtien2418-i-h-c-qu-c-gia-tp-hcm"
RUN_ROOT = f"https://forge.coreweave.com/wandb/{ENTITY}/{PROJECT}/runs/"
MOLAB = "https://molab.marimo.io/github/DankDaPancake/CSC14004-group4-vade-clustering/blob/main/"
FIELDS = ("acc", "nmi", "ari", "active_clusters", "final_elbo", "acc_many_to_one")


def require(condition, detail):
    """Report the exact missing or inconsistent item, including under python -O."""
    if not condition:
        raise ValueError(detail)


def read_json(path):
    """Read UTF-8 JSON for a result or a marimo session."""
    return json.loads(path.read_text(encoding="utf-8"))


def public_runs(ids):
    """Fetch only public run configs and summaries in one anonymous GraphQL request."""
    queries = [f'r{rid}:run(name:"{rid}"){{displayName config summaryMetrics}}' for rid in ids]
    query = f'{{project(entityName:"{ENTITY}",name:"{PROJECT}"){{' + " ".join(queries) + "}}"
    request = Request("https://api.forge.coreweave.com/graphql",
                      data=json.dumps({"query": query}).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=45) as response:
        data = json.load(response)
    require(not data.get("errors"), data.get("errors"))
    return data["data"]["project"]


def check_results(online):
    """Cross-check the 31 records, appendix and run index, optionally against public W&B."""
    paths = sorted(Path("results").glob("*/full/*.json"))
    require(Counter(p.parts[1][:2] for p in paths) == {"01": 12, "02": 4, "03": 6, "04": 9},
            "Unexpected number of full results per notebook")
    records = {p: read_json(p) for p in paths}
    links = Counter(r["wandb_url"] for r in records.values())
    require(len(links) == 30 and links[RUN_ROOT + "im1120jg"] == 2, "Expected one shared K=10 run")
    require(all(re.fullmatch(re.escape(RUN_ROOT) + "[a-z0-9]{8}", u) for u in links), "Run URL")
    ids = [url.split("/")[-1] for url in links]
    tex = Path("report/sections/appendix.tex").read_text(encoding="utf-8")
    require(Counter(re.findall(r"\\runid\{(\w+)\}", tex)) ==
            Counter(u.split("/")[-1] for u in links.elements()), "Appendix run IDs")
    index = Path("docs/runs.md").read_text(encoding="utf-8")
    remote = public_runs(ids) if online else {}
    for path, r in records.items():
        metrics, config = r.get("metrics", r), r.get("config", r)
        rid = r["wandb_url"].split("/")[-1]
        require(str(config["seed"]) == path.stem.split("_seed")[-1], path)
        require(all(math.isfinite(metrics[k]) for k in FIELDS[:4]), path)
        require(r["wandb_url"] in index and path.as_posix() in index, path)
        if "counts" in r:
            counts = r["counts"]
            require(sum(map(sum, counts)) == 70000, path)
            if "acc_many_to_one" in metrics:
                purity = sum(map(max, counts)) / 70000
                require(math.isclose(purity, metrics["acc_many_to_one"]), path)
        if not online:
            continue
        run = remote["r" + rid]
        require(run and run["displayName"], f"{rid} is not public")
        summary = json.loads(run["summaryMetrics"])
        cfg = json.loads(run["config"])
        require(cfg["seed"]["value"] == config["seed"], f"{rid}: seed")
        for metric in FIELDS:
            if metrics.get(metric) is None:
                continue
            if metric == "acc_many_to_one" and path.name.startswith("baseline_"):
                continue  # Derived from counts above, absent from notebook 01's run.
            require(metric in summary and math.isclose(summary[metric], metrics[metric],
                                                       abs_tol=1e-7), f"{rid}: {metric}")
    print("31 full records, 30 unique runs, appendix and index OK", "(public W&B)" if online else "")


def main():
    """Verify local files and optionally data hashes and public links."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", action="store_true", help="Check public W&B and Molab on main")
    parser.add_argument("--data", action="store_true", help="Check eight downloaded IDX files")
    args = parser.parse_args()
    for path in ("Report.pdf", "paper/VaDE_IJCAI2017.pdf"):
        require(Path(path).read_bytes().startswith(b"%PDF-"), path)
    check_results(args.online)
    readme = Path("README.md").read_text(encoding="utf-8")
    for i in range(1, 5):
        notebook, = Path("notebooks").glob(f"0{i}_*.py")
        url = MOLAB + notebook.as_posix()
        require(url in readme, url)
        session = read_json(notebook.parent / "__marimo__/session" / (notebook.name + ".json"))
        require(session["cells"] and all(o["type"] != "error" for cell in session["cells"]
                                        for o in cell["outputs"]), notebook)
        if args.online:
            with urlopen(url, timeout=45) as page:
                html = page.read().decode("utf-8")
                require("import marimo" in html and notebook.name in html, url)
        print(notebook.name, "OK")
    if args.data:
        for line in Path("docs/data.sha256").read_text().splitlines():
            digest, name = line.split()
            require(sha256(Path(name).read_bytes()).hexdigest() == digest, name)
        print("Dataset SHA-256 OK")


if __name__ == "__main__":
    main()
