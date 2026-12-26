"""Shared imports, output folders and helpers for the phase scripts.

Module in src/; imported by the scripts, not run directly.
Produces: nothing directly (supports the analyses in scripts/).
"""
import os, json, time, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import dendritic_xor_model as m
__all__ = ['os', 'json', 'time', 'np', 'pd', 'matplotlib', 'plt', 'm', 'R', 'F', 'savefig', 'logline']  # re-exported on purpose by `from common import *`
R='results'; F=f'{R}/figures'
os.makedirs(F,exist_ok=True)
plt.rcParams.update({'figure.dpi':120,'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
def savefig(name):
    plt.tight_layout(); plt.savefig(f'{F}/{name}.png',dpi=200); plt.savefig(f'{F}/{name}.pdf'); plt.close()
def logline(s):
    with open(f'{R}/phase_log.txt','a') as f: f.write(s+'\n'); print(s,flush=True)
