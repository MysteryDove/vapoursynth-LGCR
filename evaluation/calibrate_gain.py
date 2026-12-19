"""Reproduce the rounded mid-to-tail polynomial in src/degradation.cpp."""
import numpy as np

from evaluation.algo7_study import mixed
from evaluation.common import downsample_plane


def ratios(uv):
    energy = []
    for axis in (0,1):
        d = uv
        powers = []
        for order in range(1,8):
            d = np.diff(d,axis=axis)
            if order in (2,3,6,7):
                powers.append(np.mean(d*d))
        energy.append(powers)
    second,third,sixth,seventh = np.mean(energy,axis=0)
    return third/second,seventh/sixth


if __name__ == '__main__':
    points = []
    for seed in range(10001,10128,2):
        _,u,v = mixed(seed)
        for k in ('area','lanczos'):
            for loc in ('left','center'):
                points.append(ratios(np.stack([downsample_plane(p,k,loc) for p in (u,v)],axis=2)))
    print(np.polyfit(*np.array(points).T,2))
