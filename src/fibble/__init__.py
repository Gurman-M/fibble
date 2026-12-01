"""Lie-tolerant search agents for Fibble (Wordle with one lie per feedback row)."""

import os

# One BLAS thread per process, set before numpy is first imported. The solvers
# do many small matrix products, where BLAS threads cost more than they save. With
# several worker processes, every process also starting its own threads overloads
# the CPU: a 6-worker S4 run used about 2x the CPU of one thread, and S4's opening
# took 9.5 s instead of 5.2 s even in a single process. Batch-level parallelism
# comes from worker processes instead (``--workers``). setdefault keeps any
# value already set in the environment.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
