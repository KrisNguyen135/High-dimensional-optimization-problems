Python wrapper function is in lrgdr7_func.py. It works by building a params_out.ini file by combining a user_params.ini
file that it writes with a params_const.ini file. For details on all of the parameters, see the original params.ini file
in CAMBfeb09patch/params.ini

To run, we use two binaries:
    - camb, which does some fancy astrophysics simulation stuff
    - getlrgdr7like, which takes the output of camb and computes the likelihood of observed data given values derived from
      the simulation.

You will definitely need to do the following to get everything working:
    - sudo apt install libgsl2 gsl-bin libgsl-dev gfortran

If the binaries I've supplied don't run on your computer you can build them yourself by doing the following:
    - sudo apt install gfortran
    - make clean && make
    - cd CAMBfeb09patch
    - make clean && make
    - mv camb ..

For BayesOpt, I've included suggested min and max values in comments in lrgdr7_func.py. These values are based on manual
searching for parameters that don't crash camb, which does some argument sanity checking.