"""Everything CGSchNet: the engine, the potential, the dataset and prior builders.

Importing the package imports no torch; import the module you need.

- :mod:`.engine`: ``CGSchNetEngine``, the MD engine
- :mod:`.potential`: ``CGSchNetPotential``, the differentiable torch potential
- :mod:`.map`, :mod:`.embeddings`, :mod:`.reexport`: bead mapping, embeddings, re-export of a trained model
- :mod:`.dataset`, :mod:`.dataset_io`: force-matching dataset and its ``.h5`` writer
- :mod:`.finetune`: multi-molecule datasets and prior models for fine-tuning
- :mod:`.topology`, :mod:`.priors`, :mod:`.priors_merge`, :mod:`.priors_cli`: CG topology, prior fitting, merging, command lines
"""
