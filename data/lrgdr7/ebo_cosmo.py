#!/usr/bin/python
import numpy as np
import time
from sbo.test_functions.robopush import PushReward
from sbo.ebo.ebo_core.ebo import ebo
import pickle
from copy import deepcopy
from multiprocessing import Pool
from threading import Lock
import sys


from lrgdr7_func import CosmologicalConstantsFunc
cosmo = CosmologicalConstantsFunc()
lb, ub = np.array(cosmo.xmin), np.array(cosmo.xmax)
dim = len(lb)
n_runs = 10

x_range = np.vstack((lb, ub))

def get_options():
    return {
        'x_range': x_range, # input domain
        'dx': x_range.shape[1], # input dimension
        'max_value': 0, # target value
        'T': 40, # number of iterations
        'B': 50, # number of candidates to be evaluated
        'dim_limit': 3, # max dimension of the input for each additive function component
        'isplot': 0, # 1 if plotting the result; otherwise 0.
        'z': None, 'k' :None, # group assignment and number of cuts in the Gibbs sampling subroutine
        'alpha': 1., # hyperparameter of the Gibbs sampling subroutine
        'beta': np.array([5., 5.]),
        'opt_n': 100, # points randomly sampled to start continuous optimization of acfun
        'pid': 'test3', # process ID for Azure
        'datadir': 'tmp_data/', # temporary data directory for Azure
        'gibbs_iter': 5, # number of iterations for the Gibbs sampling subroutine
        'useAzure': False, # set to True if use Azure for batch evaluation
        'func_cheap': True, # if func cheap, we do not use Azure to test functions
        'n_add': None, # this should always be None. it makes dim_limit complicated if not None.
        'nlayers': 100, # number of the layers of tiles
        'gp_type':'l1', # other choices are l1, sk, sf, dk, df
        'gp_sigma': 0.1, # noise standard deviation
        'n_bo': 10, # min number of points selected for each partition
        'n_bo_top_percent': 0.5, # percentage of top in bo selections
        'n_top': 10, # how many points to look ahead when doing choose Xnew
        'min_leaf_size': 10, # min number of samples in each leaf
        'max_n_leaves': 10, # max number of leaves
        'thresAzure': 1000, # if batch size > thresAzure, we use Azure
        'save_file_name': None,
    }


class ExperimentResults(object):
    def __init__(self, n_runs, n_evals, dim):
        self.X = np.zeros((n_runs, n_evals, dim))
        self.fX = np.zeros((n_runs, n_evals))
        self.eval_number = 0
        
    def add(self, X, fX):
        self.X[self.eval_number, :, :] = deepcopy(X)
        self.fX[self.eval_number, :] = deepcopy(fX)
        self.eval_number += 1
        
    def save(self, fname):
        pickle.dump(self, open(fname, "wb"))
        
    def cummax(self):
        return np.maximum.accumulate(self.fX, axis=1)
    
    def post_process(self):
        """Re-evaluate each point 30 times to get rid of noise"""
        pass


class f_append_wrapper:
    """Saves all data points and values, raises an error if outside bounds"""
    def __init__(self, lb, ub):
        self.lb = lb
        self.ub = ub
        self.X = []
        self.fX = []
        
    def __call__(self, x):
        assert np.all(x >= self.lb - 1e-10) and np.all(x <= self.ub + 1e-10)  # No cheating
        val = cosmo(x)
        
        self.X.append(deepcopy(x))
        self.fX.append(val)
        
        return -val  # Since EBO wants to maximize


n_init = 50
n_evals = max(n_init, get_options()['T'] * get_options()['B'])
print(n_evals)

def run_experiment(i):
    print("Starting experiment %d" % i)
    sys.stdout.flush()

    options = get_options()
    options['save_file_name'] = "./tmp" + str(i) + ".pk"
    
    np.random.seed(i)
    f = f_append_wrapper(lb, ub)
    
    # Draw random points and evaluate them
    X = np.random.uniform(lb, ub, (n_init, dim))
    y = np.zeros((n_init, 1))
    for j in range(n_init):
        y[j, 0] = f(X[j, :]) 
    print(("%d) Best = %.3f" % (n_init, y.max())))
    sys.stdout.flush()

    # Add initial point to EBO
    options['X'], options['y'] = X, y

    # Let's go!
    e = ebo(f, options)
    start = time.time()
    e.run()
    end = time.time()
    f.time = end - start

    pickle.dump(f, open("./" + str(i) + ".pkl", "wb"))
    print("%d) %d %.3f in %.3f seconds" % (i, len(f.fX), np.array(f.fX).max(), f.time))
    sys.stdout.flush()

    return f


# Let's go
res_EBO = ExperimentResults(n_runs, n_evals, dim)

mutex = Lock()
pool = Pool(n_runs)
for f in pool.map(run_experiment, range(n_runs)):
    pass
    # mutex.acquire()
    # res_EBO.add(np.array(f.X)[:n_evals, :], np.array(f.fX)[:n_evals])
    # mutex.release()
