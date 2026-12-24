"""Control with both inputs on, 2026 formula: does 123 or 234 qualify as a nested macro unit?

run_new_circuit.py reports that a system over 123 or 234 beats every system on fewer micro units.
A unit must also beat the other systems on the same micro units (Marshall et al., Eq. 17, as
implemented in PyPhi). This asks PyPhi for its verdict on each nested candidate.
"""
from collections import Counter
from grain import *

if __name__ == "__main__":
    c = CIRCUITS["two_input_chain"]; sub = build(c); st = c["states"]["both_on"]
    with pyphi.config.override(**FORMULA["2026"]):
        b = m.SearchBounds(max_constituents=2, max_depth=2, mappings="EXHAUSTIVE")
        for micro, pair in ((2, (3, 4)), (4, (2, 3)), (1, (2, 3)), (3, (1, 2))):
            seen = Counter(); top = (0, None)
            for k in range(1, 8):
                g = tuple((k >> i) & 1 for i in range(4)); parts = (micro, m.MacroUnit(pair, 1, g))
                u = m.MacroUnit(parts, 1, (0, 0, 0, 1))
                try:
                    v = m.is_intrinsic_unit(sub, u, (st,), bounds=b)
                    seen[f"{'valid' if v.valid else v.reason.value}"] += 1
                    if v.phi > top[0]: top = (v.phi, v.witness_phi)
                except Exception as e:
                    seen[type(e).__name__ + ": " + str(e)[:90]] += 1
            print(f"{micro} with {''.join(map(str, pair))} as one unit, 7 mappings of the inner pair: {dict(seen)}, highest phi_s {float(top[0]):.6f}, its best competitor {float(top[1] or 0):.6f}")
