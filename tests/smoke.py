import numpy as np

from local_problems import CosmologicalConstantsProblem, MapFittingProblem, RoverProblem


def main():
    rover = RoverProblem()
    print("rover", rover.dim, rover(rover.xmin))

    map_problem = MapFittingProblem(ni=3, nc=4, ppc=20, use_gpu=False)
    print("map", map_problem.dim, map_problem(map_problem.TRUE_PARAMS))

    cosmo = CosmologicalConstantsProblem()
    print("cosmology", cosmo.dim, cosmo.bounds.shape)
    try:
        cosmo(np.array(cosmo.xmin) - 1)
    except ValueError as exc:
        print("bounds", str(exc).split(":")[0])


if __name__ == "__main__":
    main()
