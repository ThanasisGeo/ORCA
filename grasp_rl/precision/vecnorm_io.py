"""Observation-normalisation stats saved as .npz (no pickle): mean, var, clip, epsilon."""

import numpy as np


def save_obs_rms(vecnorm, path):
    r = vecnorm.obs_rms
    np.savez(path, mean=r.mean, var=r.var, clip=vecnorm.clip_obs, eps=vecnorm.epsilon)


def load_obs_rms(path):
    z = np.load(path)
    return z["mean"], z["var"], float(z["clip"]), float(z["eps"])
