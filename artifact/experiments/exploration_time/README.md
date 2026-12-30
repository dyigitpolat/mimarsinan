# Time of a Search over 174 Deployment Plans

## What the Paper Reports

Section VI-A and Fig. 10(a) give the CPU-hours of a search over 174 deployment plans of full-width ResNet-18, once with an evaluation of every plan and once with one accuracy measurement for all of them.
Fig. 10(c) draws the estimated cost of the 155 plans for cores of 256 inputs by 64 neurons.
The abstract, the introduction and the conclusion repeat the factor of 38.
Supplement Section S36 with Table S42 gives the steps, the totals and the estimate for a GPU.
The equality of all 87 million outputs is a test of the guarantee, because every plan was built and evaluated.

## Setup

- **Toolchain.** Revision 961ea346.
- **Network.** Full-width ResNet-18, trained on CIFAR-100 with 4-bit weights, seed 0. All images are the 5,000 images of the development split.
- **Plans.** Every plan that our exploration on generic 22 nm, our co-design search and our first comparison at equal chip area requested from the planner for this network. 293 requests lead to 174 distinct plans and to 1,936 design candidates. These plans end every pass with a barrier.
- **Left out.** Two requests on 12 cores that the planner rejects, 46 estimates with layers cut in two, and 160 design candidates above the area limit of the co-design study.
- **Steps.** The cost estimate (P), the mapping of the network (M), the build (B), the static verification with the symbolic run (S), the sampled run on 512 images (C) and the evaluation on 5,000 images (E). Each step ran on one thread of an AMD EPYC 7763, with eight processes per processor.
- **Not counted.** The training and the choice of the plans to consider, because every search needs them.
- **Protocol.** We fixed the plans, the steps and the totals before the first run of record. Three amendments and one correction followed.

## How It Was Run

1. `scripts/candidates.py` lists every request of the searches with its design candidates. `scripts/price.py` plans and prices the requests and records the time and a digest of each plan, and `scripts/distinct.py` joins requests with equal digests.
2. `scripts/maps.py` lists the network mappings that the plans share, `scripts/plan_requests.py` takes one request per plan, and `scripts/tasks.py` writes the list of runs.
3. `scripts/job.py` times the mapping, the build, the verification, the sampled run and the evaluation of one plan, and it compares every output with the reference.
4. `scripts/pareto.py` finds the plans that are Pareto-optimal in core area, time and energy at batch 64 for each chip description.
5. `scripts/pool_requests.py`, `scripts/pool_digests.py` and `scripts/pool_counts.py` count the plans of the co-design and equal-area searches over all 56 networks.
6. `scripts/collect.py` writes `results.json`, and `scripts/results_md.py` writes `figdata.json`.

## Records

| Path in the zip | What it holds | Printed keys |
|---|---|---|
| `records/refinement/exploration_time/results.json` | the counts, the totals of each way to search, the seconds of every step of every plan, the comparison of the outputs, the four plans on a GPU and the count of plans over all networks | `srchplans`, `srchfast`, `srchgain`, `srchslow`, `text_main_plans_in_figure`, `text_main_plans_verified`, `srchkept`, `srchgainkept` and 28 more |
| `records/refinement/exploration_time/figdata.json` | the data of Fig. 10(a) and (c): the totals per way and the cost of every plan | `text_main_span` |
| `records/refinement/exploration_time/out/distinct.json` | the 174 plans with their passes, digests, requests and core counts | `text_main_plans_in_figure`, `text_main_cores_hold` |
| `records/refinement/exploration_time/PROTOCOL.md` | the protocol, written before the first run of record | none |
| `records/refinement/exploration_time/AMENDMENT1.md` | three amendments and one correction | none |

## How to Read the Records

- `counts` in `results.json`: `requests`, `priced_points` (the design candidates), `distinct_plans`, `verified`, `as_planned` (built with the passes and weight writes of the estimate) and `outputs_that_differ`.
- `totals/cpu/all plans/<way>` gives the seconds of the steps P, M, B, S, C and E, the number of built plans, the total and its `ratio`, which is the time of evaluating every plan over this total. The ways are `each plan evaluated`, `every plan verified`, `selected plans verified` (the 48 Pareto-optimal plans) and `least-time plan and the plan of Table VI verified` (the two selected plans of the paper).
- The records and the protocol call the second selected plan the plan of Table VI, after an earlier draft of the paper. It is request 72, the plan with the least sum of the time and 0.3 us per uJ at batch 16.
- `plans/<n>/time/cpu` holds the seconds of one plan, and `evaluation_on_a_gpu` the seconds on an NVIDIA A100, measured on four plans.
- `pool/plans_of_a_network/both` counts the 3,789 pairs of network and plan, and `pool/accuracy_measurements` the 56 networks behind them.
- `inputs_in_flight` is the number of overlapping inputs of the batch pipeline.

## Not Included

The trained network, the built programs, the rows of the single runs and the programs that started them are not published. The scripts are published without comments. A script that held settings of our machines is not published. The authors can be asked for them.
