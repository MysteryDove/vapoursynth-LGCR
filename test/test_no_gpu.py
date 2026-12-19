"""Check a combined plugin with its GPU drivers hidden before host startup."""
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["VK_DRIVER_FILES"] = str(Path(__file__).with_name("missing-driver.json"))
os.environ["VK_ICD_FILENAMES"] = os.environ["VK_DRIVER_FILES"]

import numpy as np
import vapoursynth as vs

from gpu_temporal import source

core = vs.core
core.num_threads = 3
core.std.LoadPlugin(os.environ["LGCR_PLUGIN"])
clip = source(16, 194, 98, 5, (1, 0), correlated=True)
for algo in (7, 8):
    for op in (core.lgcr.Recon, core.lgcr.TRecon):
        expected = op(clip, algo=algo).get_frame(2)
        for backend in sys.argv[1:]:
            actual = op(clip, algo=algo, backend=backend).get_frame(2)
            assert actual.format.id == expected.format.id == vs.YUV444P16
            assert not actual.props.get(f"_LGCR_{backend}_pipeline", 0)
            assert not actual.props.get(f"_LGCR_temporal_{backend}", 0)
            for plane in range(3):
                np.testing.assert_array_equal(actual[plane], expected[plane])

print("Host-frame CPU fallback passed for", *sys.argv[1:])
