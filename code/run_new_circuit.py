"""New example: which complexes are selected in A, B and with both inputs on?

Every system over units 1-6 is scored, with macro units of up to three micro units and every
mapping onto two states. Also asks whether any set of three or more micro units could itself
qualify as a unit: it would have to beat every system strictly inside it.
"""
from grain import *

if __name__ == "__main__":
    jobs = [("two_input_chain", s, f) for f in ("2026", "2023") for s in ("A", "B", "both_on")]
    rows = report(run(jobs, 3, "EXHAUSTIVE"), "../results/new_circuit.csv")
    get = lambda s, f, g: ["".join(sorted(ch for ch in r["complex"].split("[")[0] if ch.isdigit()))
                           for r in rows if (r["state"], r["formula"], r["grain"]) == (s, f, g)]
    for f in ("2026", "2023"):
        for g in ("micro", "selected"):
            assert sorted(get("A", f, g)) == ["23", "45"] and sorted(get("B", f, g)) == ["12", "34", "56"]
    assert all(r["sets_of_3_or_more_that_beat_all_their_parts"] == "none" for r in rows if r["state"] in "AB")
    print("\nNo set of three or more micro units beats every system strictly inside it in A or B, nested units included.")
    print("Checked: A selects 23 and 45, B selects 12, 34 and 56, at both grains and with both formulas.")
