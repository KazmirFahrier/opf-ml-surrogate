"""opfml: a machine-learning surrogate for AC optimal power flow.

The package is organised as a small, readable pipeline:

    grids      -> load standard IEEE test networks (pandapower)
    sampling   -> perturb loads to build a realistic operating envelope
    datagen    -> solve AC-OPF for each sample to create (input, target) pairs
    dataset    -> split + scale the tabular data
    models     -> sklearn baselines + a PyTorch MLP surrogate
    train      -> fit any model and persist it
    feasibility-> reconstruct full grid state / restore feasibility via OPF
    evaluate   -> optimality gap, constraint violations, speedup
    plots      -> publication-quality figures

See the top-level README for the four-command workflow.
"""

__version__ = "0.1.0"
