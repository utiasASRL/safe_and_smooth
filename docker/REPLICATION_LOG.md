---
venue: RAL
year: 2023
repo: utiasASRL__safe_and_smooth
url: https://github.com/utiasASRL/safe_and_smooth
commit: 42def2d
paper: "Safe and Smooth: Certified Continuous-Time Range-Only Localization"
languages: Python
ros: none
upstream_docker: Dockerfile works (installs both packages from an unpinned git HEAD)
replication_files: docker/Dockerfile.demo, docker/demo.py, docker/independent.py, docker/study.py, docker/analyse.py, docker/noise_study.sh
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: "synthetic (authors' generator and seeds); the public UWB drone data were run later, see Test of this branch"
demo: "authors' tests, then 162 solves (3 priors, 3 noise levels, 3 setups, 6 starts): LDL certificate against dense eigenvalues, and own solver tries to beat the certified solutions"
run_command: docker build -f docker/Dockerfile.demo -t osrr/utiasasrl__safe_and_smooth:demo . && mkdir -p out && docker run --rm -v "$PWD/out:/out" osrr/utiasasrl__safe_and_smooth:demo
result: partial
result_detail: "Simulation reproduced exactly: 18541 t.p., 650 t.n., 132 f.n., 0 f.p. as in Fig. 4; linear time up to N = 1e6; dense check agrees on 336/336, 0 of 144 certified setups beaten. Counts leave out 1677 of 21000 runs; without the filter 93.5 % t.p. and 35 % f.n. among uncertified. Real-data results: not run in this first replication, reproduced later (see Test of this branch)"
fixes: "poly_matrix installed at the submodule commit; versions pinned; no change to the code"
image_size: 494 MB
build_minutes: 1
work_minutes: 141
date: "2026-12-30"
---

## Summary
**Correction (2026-12-31):** this log first said that the drone data was never published. This was wrong: the data is public, and the real-data figures reproduce. See "Test of this branch" at the end; the text before it describes the first replication, on another computer, without the drone data.

The simulation half of the paper reproduces to the last count: the authors' script with their parameters gives the four numbers printed in Fig. 4. An independent check from the paper's equations agrees with the certificate on every sampled solution, and no certified solution could be beaten. The real-data half (Figs. 1, 5 right, 6) was not run at that time because we had not found the drone data, so the result was `partial`.

Three things a reader should know:
- The Fig. 4 counts leave out 1677 of the 21000 runs, almost all at the two highest noise levels. The paper does not say so.
- The library's default regularisation (1e-3) certifies wrong solutions at distance noise 1 and above. The noise study uses 1e-10.
- The timing script reports only the sparse solves of Gauss-Newton (GN), not its whole run time.

## Repository
Library `poly_certificate/` (problem, GN solver, certificate, block LDL), scripts in `_scripts/`, 5 test files. BSD-2. The submodule `poly_matrix` is pinned at 8a309bf.

## Steps
1. Criterion written before the first build (`criterion.txt`), thresholds not changed. Real data missing means at most `partial`.
2. Data: `_data/README.md` says it "will be made public shortly"; HEAD of GitHub still has only that file. One web search and the group's repository list showed no release of these trials (we missed the dataset page of another lab of the same institute). The group's later STAR-loc dataset was not used as a substitute.
3. The upstream Dockerfile builds and its image passes the 18 tests. The demo image pins the versions.
4. `pytest`: 18 passed. `generate_test_results.sh`: the timing, noise and simulation plots are made; `evaluate_real.py` and the last part of `plot_results.py` stop with `FileNotFoundError` (no data). So `make safe-test` ends with an error for anyone without the data.
5. Full noise study: `simulate_noise.py` unchanged, 100 setups x 10 starts x 7 noise levels x 3 priors, split into 21 runs, two at a time (69 min, load 2-3). The seeds are set per setup, so the split does not change results.
6. Timing study: `simulate_time.py` unchanged, one run up to N = 1e6 (42 min, 5.5 GB peak, load 2-3 on a shared machine).
7. Independent check (`docker/independent.py`): own cost, own dense certificate matrix H, own Levenberg-Marquardt solver.

## Result

**Noise study (Fig. 4)**

| | paper | ours, authors' filter | ours, all converged runs |
|---|---|---|---|
| true positives | 18541 | 18541 (96.0 %) | 18541 (93.5 %) |
| true negatives | 650 | 650 | 835 |
| false negatives | 132 | 132 | 457 |
| false positives | 0 | 0 | 0 |
| f.n. among uncertified | "20 %" (its counts give 17 %) | 16.9 % | 35.4 % |

- **Left out:** 1167 runs where GN did not converge in 200 iterations or failed (830 of them without prior at noise 100, where only 170 of 1000 converge), and 510 runs of the 51 setups in which all ten starts converged and none was certified (`plot_results.py:100-124`). In 18 more setups no start was certified either, but they stay in because some of their starts failed (see the review). The filter removes most false negatives (325 of 457).
- **By noise:** up to noise 1 there are no false negatives and 96.5-97.1 % are true positives. At noise 10 there are 7 false negatives (17 unfiltered). At noise 100, 86 % of the counted runs are certified, 64 % of the converged ones, 42 % of all runs.
- **By prior (filtered):** 95.9 % constant velocity, 96.0 % zero velocity, 96.0 % none.
- **Tolerance:** "optimal" means within 1 % of the best cost of the ten starts (`simulate_noise.py:21`). With 1e-4 or less, false negatives fall from 132 to 54: the other 78 are slightly worse solutions, rightly refused. There are 0 false positives for every tolerance from 1e-8 to 0.1.

**Independent check**
- 336 solutions (168 certified, 168 not; all priors and noise levels): the sign of the smallest eigenvalue of the dense matrix agrees with the LDL decision in all of them. H times the lifted solution is zero to 6e-12 (row by row, relative).
- Dual value and cost agree to 3e-7 or better from noise 1e-3 up. At noise 1e-4 the gap reaches 2.7e-5, above our 1e-6 limit. It grows as 1/noise^2, as expected from rounding in the formula of `certificate.py:36-40`; the decision does not use it alone and was right in all 48 cases.
- 144 certified setups (noise 1e-3, 1, 10, 100), 100 own starts each: none beaten by more than 1e-6. Of 26 setups with no certified start, 7 had a better solution than the authors' ten starts found.

**Regularisation.** `get_certificate` adds `REG = 1e-3` by default (`certificate.py:13`), an absolute value, while H scales with 1/noise^2. Repeating the uncertified runs at noise 0.1 and above with it certifies 117 solutions that cost over 1 % more than the best known (11 at noise 1, up to 110 times the best cost). At noise 0.1 none appear. The paper's footnote 2 warns that the value may need tuning.

**Timing (Fig. 5 left; seconds)**

| N | GN (sparse solves) | dual variables | certificate |
|---|---|---|---|
| 1000 | 0.044 | 0.045 | 0.78 |
| 10000 | 0.40 | 0.46 | 7.9 |
| 100000 | 5.2 | 4.6 | 79 |
| 1000000 | 61 | 46 | 847 |
| exponent, N >= 1000 | 1.06 | 1.00 | 1.01 |

Linear time holds. The certificate takes 13-20 times the plotted GN time, outside our 0.5-3 range; the paper's own figure shows about 7 times at 1e6 (read from the plot), although the text says "slightly longer". Cause: `gauss_newton.py:316-318,366` times only the sparse solve (and adds it twice), not the assembly of the matrices. With the whole GN run timed, the ratio is 1.13 (N = 1000) and 1.05 (N = 10000), which agrees with the text.

**Anchors (Fig. 7).** At noise 1e-3 with constant velocity, 10 of 100 setups have local minima, 6 of them more than once (paper: 6). Their anchors are flatter: median ratio of the two singular values 0.31, against 0.69 for the others. The tendency is clear, but "almost collinear" is strong for ratios of 0.15-0.43.

**Demo:**
```
[demo] authors' tests: 18 passed, 13 warnings in 1.76s
[demo] {'solutions': 156, 'certified': 141, 'dense_check_agrees': 156, 'certified_beaten': 0}
[demo] RESULT: PASS
```

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/utiasASRL__safe_and_smooth.git
cd utiasASRL__safe_and_smooth
docker build -f docker/Dockerfile.demo -t osrr/utiasasrl__safe_and_smooth:demo .
mkdir -p out full/time
docker run --rm -v "$PWD/out:/out" osrr/utiasasrl__safe_and_smooth:demo                     # 1 min
run="docker run --rm --init -v $PWD/full:/full osrr/utiasasrl__safe_and_smooth:demo"
$run bash docker/noise_study.sh /full "1e-4 1e-3 1e-2 1e-1 1 1e1 1e2"                       # 70 min
$run python _scripts/simulate_time.py -r /full/time                                         # 42 min, 5.5 GB
cp full/time/simulation_time.pkl full/
$run python docker/analyse.py /full
$run python docker/study.py /full/results.pkl /full 8 12 100                                # 8 min
```
The container user has uid 1001; `out` and `full` must be writable for it.

## Limitations / notes
- Not tested in the first replication: every claim on the drone data (Figs. 1, 5 right, 6 and the 5 s run time).
- The dense check and the many-start search are samples, not proofs. The starting problems and the checked solutions come from the authors' generator and solver; matrix, cost and search are ours.
- Times were taken once, on a shared machine (load 2-3); the whole-GN times are three repeats.
- The regularisation and whole-GN measurements were added after seeing the main results (`amendments.txt`).

## Reviewer note (2026-12-30)
- own recount of the 21000 raw rows gives the same counts with and without the filter, per noise level, and the same 1167 failed runs. Corrected above: the filter drops 51 setups (510 runs), not 69.
- the filter's docstring says it removes setups where all starts are uncertified, as their global minimum is unknown. It compares with the number of rows including failed starts, so 18 such setups (114 runs) stay in. They supply 90 of the 132 published false negatives. Dropping all 69 setups gives 18541 t.p., 626 t.n., 42 f.n., 0 f.p. (6 % f.n. of uncertified), and 0 f.n. at a cost tolerance of 1e-4.
- so the 35 % without the filter is an upper figure, not a better estimate: 415 of its 457 "false negatives" come from setups with no certified start, where the best of ten starts may not be the global minimum. The paper (Section IV) mentions this weakness of its labels at high noise, but not the filter.
- confirmed in the source: default `REG = 1e-3` (`certificate.py:13`) against 1e-10 in the noise study, and the solve time added twice without matrix assembly (`gauss_newton.py:316-318,366`). The 117 wrongly certified solutions are read from `extra.log`, not recomputed.

## Test of this branch (2026-12-31)
Second computer (3 CPU cores), upstream `main` at 42def2d, in the image of the authors' own `Dockerfile` (NumPy 1.26.4, SciPy 1.10.0, pandas 2.3.3, poly_matrix 0.3.2). This branch is smaller than the first replication: the authors' image is enough, so `Dockerfile.demo`, `study.py`, `analyse.py` and `noise_study.sh` stay only in the `osrr-replication` branch of our fork. New: `convert_drone_data.py`; `demo.py` runs in the authors' image and prints each criterion.

**Drone data.** The 16 flights are public as "UTIAS Vicon (02/02/2022)" on https://utiasdsl.github.io/utias_ra_loc (archive of 121 MB, SHA-256 `76dc100b537593aece8faed6667d5383881cb6f703742af4411cc442cc3e9b79`). `convert_drone_data.py` writes them in the format of `poly_certificate/datasets.py`. The flights contain only the anchors 1 to 6; in this order, the authors' `"top": [0, 2, 3, 5]` are the four anchors at the ceiling. Time is `header.stamp`; the Vicon position is used as published, without the offset of the tag.

**Criterion**, written before the first run: Fig. 6 within 0.02 m; Fig. 5 right: every start at the ground truth is certified, and every uncertified solution has a larger RMSE; mean N within 20 % of 1600.

| Fig. 6, trial 1, MAE / RMSE in m | paper | `main` (42def2d) | authors' commit 14a904b (Dec 2022) |
|---|---|---|---|
| zero velocity, 1e-4 | 0.85 / 0.47 | 1.32 / 0.70 | 0.85 / 0.47 |
| zero velocity, 1e-3 | 0.23 / 0.17 | 0.22 / 0.17 | 0.23 / 0.17 |
| zero velocity, 1e-2 | 0.29 / 0.23 | 0.29 / 0.22 | 0.29 / 0.23 |
| constant velocity, 1e-4 | 1.27 / 0.73 | 1.46 / 0.83 | 1.27 / 0.73 |
| constant velocity, 1e-3 | 0.24 / 0.18 | 0.26 / 0.20 | 0.24 / 0.18 |
| constant velocity, 1e-2 | 0.23 / 0.17 | 0.22 / 0.16 | 0.23 / 0.17 |

- With `main` the Fig. 6 criterion **failed** in the two cells with 1e-4. A second try with the offset of the tag did not help. The reason is `prob.prune()`, added in September 2023 (28b9847): it removes the times at which only the two anchors on the floor were measured. This changes N, and so the weight of the prior. `main` without this call, and the unchanged commit 14a904b, give all 12 values of the paper.
- Fig. 5 right, 16 flights, 3 starts each, both versions: the 16 starts at the ground truth are certified, the 32 other solutions are not. RMSE with `main`: 0.13 to 0.31 m certified, 2.36 to 4.50 m uncertified. The cost of the uncertified solutions is only 1 to 16 % higher (median 2.6 %).
- Cost of trials 1, 13, 16: 1290, 811, 2584 with 14a904b (about 1280, 800, 2590 read from the plot); 1570, 1005, 3502 with `main`.
- The certificate takes 1.2 s and the sparse solves 0.6 s on average with `main` (paper: 3.5 s of 5 s), while other runs were active.
- Not certified in both versions: the last cell of Fig. 6 (constant velocity, 1e-2). With `reg=1e-2` this solution is certified, and the two mirrored ones are still refused.
- Mean N of the 16 flights: about 1830 with `main`.

**Noise study repeated**, `simulate_noise.py` unchanged, 21 runs, three at a time (36 min). A separate recount of the 21000 rows gives the same numbers as the first replication: 18541 t.p., 650 t.n., 132 f.n., 0 f.p.; 1167 runs without a result; 51 setups (510 runs) removed by the filter; 18 more setups without any certified start stay in and give 90 f.n. and 24 t.n. Without them: 626 t.n., 42 f.n., and 0 f.n. if "optimal" means within 1e-4 of the best cost.

**Regularisation repeated** for all 1292 uncertified runs: with the default `reg=1e-3`, 117 solutions that cost over 1 % more than the best one are certified (11 at noise 1, up to 112 times the best cost; 24 at noise 10; 82 at noise 100), and none below noise 1.

**GN time repeated** (N = 1000 and 10000, three times): the certificate takes 10 to 16 times `stats["time"]`, and 0.7 to 1.0 times the whole GN run. The runs up to N = 1e6 were not repeated.

**Commands of `make safe-test`** (without `sudo` and `-it`): 30 tests pass. The generation of the test results ends with exit code 1 without the drone data, and with 0 with it.

```
[demo] authors' tests: 18 passed
[demo] ok   the authors' tests pass
[demo] ok   dense eigenvalues agree with the certificate in at least 98 %: 156 of 156
[demo] ok   no certified solution is beaten by our own solver: 0 of 141 beaten
[demo] ok   both kinds occur: 141 certified, 15 not
[demo] RESULT: PASS
```
