"""Compare host-independent V4 fixtures, including dumps from cross builds."""
import argparse
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np


def read(path):
    if path.suffix == ".raw":
        return np.fromfile(path, dtype="<f4")
    return np.frombuffer(subprocess.check_output([path.resolve(), "--raw"]), dtype="<f4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--benchmark", action="store_true", help="time native executables only")
    args = parser.parse_args()
    ref, candidate = read(args.reference), read(args.candidate)
    assert ref.size == candidate.size == 6 * 8 * 47 * (35 + 96 + 129)
    error = np.abs(ref - candidate)
    print(f"{error.size} chroma samples, max={error.max():.4g}, mean={error.mean():.4g}")
    np.testing.assert_allclose(ref, candidate, atol=1e-6, rtol=0, equal_nan=False)

    if args.benchmark:
        times = {args.reference: [], args.candidate: []}
        for i in range(8):
            for path in (list(times) if i % 2 else reversed(times)):
                start = perf_counter()
                subprocess.run([path.resolve()], check=True, stdout=subprocess.DEVNULL)
                times[path].append(1000 * (perf_counter() - start))
        ref_ms, candidate_ms = (np.median(t) for t in times.values())
        print("18 dense fixtures, including startup and setup")
        print(f"reference {ref_ms:.2f} ms, candidate {candidate_ms:.2f} ms, "
              f"speedup {ref_ms / candidate_ms:.2f}x")
