"""
CLI wrapper for running GPhyT neuron interpretability phases and launching the live dashboard.

Global context:
    Thin executable wrapper calling `gphyt_interp.pipeline` so every run is
    reproducible from a single command line.
"""

from gphyt_interp.pipeline import main

if __name__ == "__main__":
    main()
