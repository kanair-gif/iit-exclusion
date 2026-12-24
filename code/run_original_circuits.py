"""The manuscript's own circuits when the spatial grain is selected as well.

Macro units of up to four micro units, one update. PyPhi's standard mapping families
for all groups. For 567 alone, every mapping onto two states is tried.
Usage: python run_original_circuits.py [eight_unit] [six_unit_standard] [six_unit_low_noise]
"""
from grain import *


def all_567(state_name):
    c = CIRCUITS["eight_unit"]; sub = build(c); st = c["states"][state_name]; out = []
    for k in range(1, 128):
        g = tuple((k >> i) & 1 for i in range(8))
        out.append((float(m.MacroSystem.from_micro(sub, (m.MacroUnit((5, 6, 7), 1, g),), (st,)).sia().phi), "".join(map(str, g))))
    return state_name, sorted(out, reverse=True)[:3]


if __name__ == "__main__":
    import sys
    chosen = sys.argv[1:] or ["eight_unit", "six_unit_standard", "six_unit_low_noise"]
    for circ in chosen:
        jobs = [(circ, s, f) for f in ("2026", "2023") for s in CIRCUITS[circ]["states"]]
        report(run(jobs, 4, "FAMILIES"), f"../results/original_{circ}.csv")
    if "eight_unit" in chosen:
        print("\nEight-unit circuit, 567 as one unit, best of all 127 mappings (phi_s, mapping):")
        with ProcessPoolExecutor(2) as ex:
            for s, best in ex.map(all_567, "AB"):
                print(" ", s, [(round(p, 6), g) for p, g in best])
