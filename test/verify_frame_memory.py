"""Exercise Classic auto-detection, registration limits and ordinary host fallback.

Run in a VS environment with LGCR_PLUGIN pointing at the host CUDA build.
Pass --classic-v1 on a core that provides VSFrameMemory v1.
"""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys


def run(options, temporal):
    env = dict(os.environ, LGCR_CLASSIC_STATS="1")
    for key in ("LGCR_CLASSIC_IO", "LGCR_CLASSIC_MAX_MB"):
        env.pop(key, None)
    env.update(options)
    script = Path(__file__).with_name("check_classic_io.py")
    probe = """
import importlib.util, runpy, sys
if importlib.util.find_spec('classic_bootstrap'):
    import classic_bootstrap
    classic_bootstrap.install()
runpy.run_path(sys.argv.pop(1), run_name='__main__')
"""
    command = [sys.executable, "-c", probe, str(script)]
    if temporal:
        command.append("--temporal")
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    digest = result.stdout.strip().splitlines()[-1]
    assert re.fullmatch(r"[0-9a-f]{64}", digest)
    messages = [line for line in result.stderr.splitlines() if line.startswith("LGCR Classic pinned=")]
    assert len(messages) <= 1, messages
    stats = dict(re.findall(r"(\w+)=(\d+)\b", messages[0])) if messages else {}
    return digest, {k: int(v) for k, v in stats.items()}


def check(classic, temporal):
    ref, disabled = run({"LGCR_CLASSIC_IO": "0"}, temporal)
    assert not disabled
    for mode, env in (("auto", {}), ("limited", {"LGCR_CLASSIC_MAX_MB": "1"})):
        digest, stats = run(env, temporal)
        assert digest == ref
        assert bool(stats) == classic, (mode, stats)
        if stats:
            assert stats["frames"] == 64 and stats["unpin_errors"] == 0
            # The probe starts with a 96 MiB frame cache. The automatic
            # budget must leave at least half of it available for paging.
            assert stats["peak_bytes"] <= stats["limit_bytes"] <= 48 << 20
            if mode == "auto":
                assert stats["pinned"] > 0 and stats["hits"] > 0
            else:
                assert stats["limit_bytes"] <= 1 << 20 and stats["capped"] > 0
        print("TRecon" if temporal else "Recon", mode, digest, stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--classic-v1", action="store_true", help="require successful automatic registration")
    args = parser.parse_args()
    for temporal in (False, True):
        check(args.classic_v1, temporal)
