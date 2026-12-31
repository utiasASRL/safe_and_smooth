"""Short demo: a small part of the noise study plus an independent check (about 1 minute).

Run it from the root of the repository, in the image of `make safe-build`:
  docker run --rm -v "$PWD:/home/user/safe_and_smooth" safe python3 docker/demo.py
It needs no drone data. The plot goes to _plots_test/certificate_demo.png.
"""

import os
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np

from independent import Data, best_of, scaled_min_eig
from poly_certificate.certificate import get_certificate, get_rho_and_lambdas
from poly_certificate.gauss_newton import gauss_newton
from poly_certificate.problem import Problem

PRIORS = ["no", "zero-velocity", "constant-velocity"]
SIGMAS = [1e-3, 1e-1, 10.0]
SETUPS = [0, 1, 86]  # 86: the authors' test setup with local minima
INITS = range(6)
REG = 1e-10  # as in _scripts/simulate_noise.py


def make(setup, sigma):
    """The problem that simulate_noise.py solves for this setup and noise."""
    prob = Problem(100, 2, 6, sigma_acc_est=0.2, sigma_dist_est=sigma)
    np.random.seed(setup)
    prob.generate_random(sigma_dist_real=sigma, sigma_acc_real=0.2)
    return prob


def solve(prob, init, prior):
    np.random.seed(init)
    return gauss_newton(prob.random_traj_init(prior), prob, regularization=prior)


def plot(rows, fname):
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True, layout="constrained")
    styles = ((True, "#2a78d6", "o", "certified"), (False, "#e34948", "x", "not certified"))
    for ax, prior in zip(axs, PRIORS):
        for cert, color, marker, label in styles:
            pts = np.array([(r[1], r[3]) for r in rows if r[0] == prior and r[2] == cert]).reshape(-1, 2)
            ax.scatter(pts[:, 0], pts[:, 1], c=color, marker=marker, label=label)
        ax.set(xscale="log", yscale="log", title=f"{prior} prior", xlabel="distance noise sigma")
    axs[0].set_ylabel("RMSE to true trajectory")
    axs[-1].legend()
    os.makedirs(os.path.dirname(fname), exist_ok=True)
    fig.savefig(fname, dpi=130)


def main():
    tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "_test"], capture_output=True, text=True)
    print("[demo] authors' tests:", (tests.stdout.strip().splitlines() or ["no output"])[-1], flush=True)
    rows, agree, beaten = [], 0, 0
    for prior in PRIORS:
        for sigma in SIGMAS:
            for setup in SETUPS:
                prob = make(setup, sigma)
                own, certified_costs = Data(prob, prior), []
                for init in INITS:
                    theta, stats = solve(prob, init, prior)
                    if not stats["success"]:
                        continue
                    rho, lam = get_rho_and_lambdas(theta, prob, regularization=prior)
                    cert = bool(get_certificate(prob, rho, lam, regularization=prior, reg=REG) >= 0)
                    agree += cert == bool(scaled_min_eig(own, theta) >= -1e-9)
                    rows.append((prior, sigma, cert, prob.get_rmse(theta[:, :2])))
                    if cert:
                        certified_costs.append(stats["cost"])
                best = best_of(own, 15)
                beaten += sum(best < cost * (1 - 1e-6) for cost in certified_costs)
            print(f"[demo] {prior:18s} sigma {sigma:g} done", flush=True)
    plot(rows, "_plots_test/certificate_demo.png")
    n, certified = len(rows), sum(r[2] for r in rows)
    criteria = [
        ("the authors' tests pass", tests.returncode == 0),
        (f"dense eigenvalues agree with the certificate in at least 98 %: {agree} of {n}", agree >= 0.98 * n),
        (f"no certified solution is beaten by our own solver: {beaten} of {certified} beaten", beaten == 0),
        (f"both kinds occur: {certified} certified, {n - certified} not", 0 < certified < n),
    ]
    for text, ok in criteria:
        print(f"[demo] {'ok  ' if ok else 'FAIL'} {text}")
    passed = all(ok for _, ok in criteria)
    print("[demo] RESULT:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
