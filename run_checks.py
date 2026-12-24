"""Reproduce calculations in a temporary directory, leaving the originals intact."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true",
                        help="Include the single-input chain, loop and parameter checks.")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O so the numerical checks remain enabled.")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONUTF8="1")
    with tempfile.TemporaryDirectory(prefix="iit-checks-") as work:
        work = Path(work)
        code = work / "code"
        data = work / "results"
        shutil.copytree(ROOT / "code", code)
        shutil.copytree(ROOT / "results", data)

        def run(script, *options, cwd=code):
            print(f"Running {script}", flush=True)
            subprocess.run([sys.executable, "-B", str(code / (script + ".py")), *options],
                           cwd=cwd, env=env, check=True)

        files = ["chain_ping", "arrival", "pulse"]
        for file in files:
            (data / (file + ".csv")).unlink()
        run("check_chain_ping")
        run("check_pair_tables")
        run("check_erasure")
        run("check_without_pyphi", "--anc", ".")
        extra = (["--perturb", "two_input_chain", "six_unit_standard",
                  "six_unit_low_noise", "eight_unit"] if args.all else ["two_input_chain"])
        run("check_mixed", "--anc", ".", *extra)
        if args.all:
            for script in ["verify_state", "check_figures", "verify_contrast", "check_structure"]:
                run(script, cwd=data)
            files += ["candidates", "figure_data", "eight_structure", "eight_relations",
                      "eight_summary"]
        for name in files:
            actual = read_rows(data / (name + ".csv"))
            expected = read_rows(ROOT / "results" / (name + ".csv"))
            assert len(actual) == len(expected), name
            for i,(a,b) in enumerate(zip(actual,expected)):
                assert len(a) == len(b), (name,i)
                for v,w in zip(a,b):
                    if v != w:
                        assert abs(float(v)-float(w)) < 1e-10, (name,i,v,w)
        print("PASS. Reproduced", ", ".join(files))


if __name__ == "__main__":
    main()
