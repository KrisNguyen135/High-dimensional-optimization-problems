import numpy as np

from local_problems import CosmologicalConstantsProblem, MapFittingProblem, RoverProblem


def random_points(problem, n_points, rng):
    return rng.uniform(problem.xmin, problem.xmax, size=(n_points, problem.dim))


def main():
    rng = np.random.default_rng(0)
    problems = [
        CosmologicalConstantsProblem(),
        MapFittingProblem(ni=3, nc=4, ppc=20, use_gpu=False),
        RoverProblem(),
    ]

    for problem in problems:
        values = problem(random_points(problem, n_points=2, rng=rng))
        print(f"{problem.name}: dim={problem.dim}")
        for i, value in enumerate(values):
            print(f"  point {i}: value={value}")


if __name__ == "__main__":
    main()
