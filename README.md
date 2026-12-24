# Does exclusion in integrated information theory permit faster-than-light signalling?

Ryota Kanai · Code and numerical results

In the two-input chain, turning off input 0 (A) or input 1 (B) has the same effect on element 2. The two inputs differ in whether they receive feedback. Under the conditions examined, IIT selects elements 5 and 6 as a complex in B alone. The response to a local pulse differs with the pulse but tells the observer nothing about the choice between A and B.

The circuits are mathematical models. All results concern the specified interventions and searches. No human or animal data are included.

## Reproduce the main calculation

From the repository root, with Python 3.12 in a fresh environment, run

```sh
python -m pip install -r requirements.txt
python -B run_checks.py
```

To include the six-unit chain, the eight-unit loop and variations of the input coefficient, run

```sh
python -B run_checks.py --all
```

The checks use temporary copies. They leave the saved results unchanged. The reference environment used Python 3.12.16 and NumPy 2.3.5. Leave Python assertions enabled.

The pulse and all 128 initial commands can also be checked using just the Python standard library. Running `python -B code/check_chain_ping.py` directly rewrites `results/chain_ping.csv`.

## What to look for

| Question | Results | Check |
|---|---|---|
| When does a signal from element 1 reach the other end of the six-unit chain? | [Figure 1](results/figure_data.csv) and [Table 1](results/candidates.csv), rows marked `plain` | `verify_state.py` and `check_figures.py` |
| Which complexes are selected in the two-input chain? | [Figure 2](results/new_circuit.csv) and [Table 2](results/pair_scores.csv) | `check_mixed.py` and `check_without_pyphi.py` |
| Are the cause and effect tables the same? | [Pairs 34, 45 and 56](results/pair_tables.txt) | `check_pair_tables.py` |
| Can a pulse reveal the choice of input? | [Figure 3 and Table 3](results/chain_ping.csv) and [all 128 commands](results/chain_ping.txt) | `check_chain_ping.py` |
| Can we tell whether either input was turned off? | [Table 4](results/arrival.csv), update 4, and [control selection](results/new_circuit.csv) | `check_erasure.py` and `check_mixed.py` |
| Does the relation in the eight-unit loop survive the change of grain? | [Fixed grain](results/eight_structure.csv) and [spatial search](results/original_eight_unit.csv) | `verify_contrast.py`, `check_structure.py` and `check_mixed.py` |

In the two-input chain, A selects 23 and 45. B selects 12, 34 and 56. Here 56 means elements 5 and 6. In the CSV files, `5|6` denotes two units and `56[0001]` is one binary unit that is on when both elements are on. Import mapping and state columns as text to preserve leading zeros. Pair mappings list the outputs for 00, 10, 01 and 11, in that order.

Changing the signal from 5 to 6 changes the probability of finding 5 on two updates later from 0.846369 to 0.866052 in either condition. For each of 128 settings of outgoing signals from elements 3 through 6, all 128 next-state probabilities agree exactly across conditions. This calculation uses fractions. The observer has no prior information about the input and cannot monitor the two input lines before they meet at element 2. The result concerns this local record. A separate record of which input was turned off identifies the condition.

## Scope of the checks

[The circuit definitions](code/circuits.py) give the transition rules. Scores use floating-point logarithms. The labels `2023` and `2026` indicate calculations without and with the additional bound on system integrated information. The A/B comparison holds for either convention. The condition with both inputs on depends on the bound.

The NumPy calculation scores 2,142 systems per condition for the two-input chain using the constituent groups admitted by the PyPhi search. It does not determine those groups independently. For the eight-unit circuit the NumPy check tests all binary mappings of the admitted groups in combination, giving 20,114 systems per condition. For the original circuits this can include additional mappings. See the [score comparison](results/mixed_numpy.txt).

The main spatial search uses one update. The [longer updates](results/longer_updates.txt) assume an all-on past and restrict both the number and size of the units. They do not establish the result at every temporal grain. The [parameter checks](results/robustness_orderings.txt) compare relevant pairwise orderings. A [separate search](results/robustness_selection.txt) repeats selection in a smaller set of systems.

## Regenerate the PyPhi results

Use a separate Python 3.13 environment and a writable copy of this repository. These commands replace the corresponding reference files. The two requirements files are for separate environments.

```sh
python -m pip install -r requirements-pyphi.txt
cd code
python run_new_circuit.py > ../results/new_circuit.txt
python pair_scores.py
python run_original_circuits.py eight_unit > ../results/original_eight_unit.txt
python run_original_circuits.py six_unit_standard six_unit_low_noise > ../results/original_six_unit.txt
python check_control_nesting.py > ../results/control_nesting.txt
python check_longer_updates.py > ../results/longer_updates.txt
python check_robustness.py 1 > ../results/robustness_orderings.txt
python check_robustness.py 2 3 > ../results/robustness_selection.txt
```

The two-input search uses all binary mappings up to relabelling for up to three constituents. The searches for the other circuits use PyPhi's standard mapping families for up to four constituents. The loop of three elements is also checked separately for every one of its 127 mappings up to relabelling.

## Acknowledgements

The author used ChatGPT and Codex (OpenAI) to develop examples, write code and check calculations. Claude (Anthropic) identified the dependence of the loop result on spatial grain and developed and tested the two-input chain.
