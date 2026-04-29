import subprocess
import os
import uuid
import numpy as np


class CosmologicalConstantsFunc(object):
    xmin = [0.01,0.01,0.01,0.01,52.5,2.7,0.2,2.9,1.5e-9,0.72,0,0]
    xmax = [0.25,0.25,0.25,0.25,100,2.8,0.3,3.09,2.6e-8,5,100,100]

    def lrgdr7_func(
        self,
        ombh2,
        omch2,
        omnuh2,
        omk,
        hubble,
        temp_cmb,
        hefrac,
        mneu,
        scalar_amp,
        scalar_spec_ind,
        rf_fudge,
        rf_fudge_he
    ):
        user_str = 'ombh2={} \nomch2={} \nomnuh2={}, \nomk={}, \nhubble={} \ntemp_cmb = {} \nhelium_fraction = {} \nmassless_neutrinos = {} \nscalar_amp(1) = {} \nscalar_spectral_index(1) = {} \nRECFAST_fudge = {} \nRECFAST_fudge_He = {} \n'
        user_str = user_str.format(ombh2,omch2,omnuh2,omk,hubble,temp_cmb,hefrac,mneu,scalar_amp,scalar_spec_ind,rf_fudge,rf_fudge_he)
        uid = uuid.uuid1()
        f = open(f'user_params_{uid}.ini', 'w')
        f.write(user_str)
        f.close()
        cat_files([f'user_params_{uid}.ini', 'params_const.ini'], f'params_out_{uid}.ini')
        subprocess.call(["./camb", f"params_out_{uid}.ini"])
        outstr = subprocess.check_output("./getlrgdr7like")
        os.remove(f'user_params_{uid}.ini')
        os.remove(f'params_out_{uid}.ini')
        try:
            res = float(outstr.strip())
            if np.isnan(res):
                return 150.
            else:
                return res
        except:
            return 150.

    def __call__(self, X):
        res = []
        if X.ndim == 1:
            res.append(self.lrgdr7_func(*list(X)))
        else:
            for x in X:
                res.append(self.lrgdr7_func(*list(x)))

        return np.array(res).squeeze()

def cat_files(filenames, outfile):
    with open(outfile, 'w') as outfile:
        for fname in filenames:
            with open(fname) as infile:
                for line in infile:
                    outfile.write(line)
