"""Discrete-event model of SGLang 297e54fd serving the judge's multi-turn load.

Modules: params (every number, with where it came from), workload (the load
shape), engine (the event loop), metrics (the judge's figures), fit (fit to
stock's check), run (forecasts and the flag table). Pure Python, no numpy.
"""
