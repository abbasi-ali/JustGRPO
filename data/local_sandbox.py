# https://github.com/TIGER-AI-Lab/AceCoder/blob/main/data/inference/EvaluateInferencedCode.py

import builtins
import faulthandler
import os
import shutil
import subprocess
import sys
import multiprocessing
from multiprocessing import Pool, TimeoutError
from typing import List, Optional
import numpy as np

# Save original functions to restore after reliability_guard
cwd = os.getcwd()
cache_wd = cwd + "/cache"

# Everything reliability_guard() overrides. The guard runs inside the *training* process, so all of it
# must be put back afterwards: e.g. a leftover `os.putenv = None` breaks every later `os.environ[...] = ...`
# (accelerate's save_state does one), and a None entry in sys.modules breaks later imports.
_MISSING = object()
_GUARDED_ATTRS = {
    builtins: ["exit", "quit", "print"],
    os: ["system", "putenv", "remove", "removedirs", "rmdir", "fchdir", "setuid", "forkpty", "killpg",
         "rename", "renames", "truncate", "replace", "unlink", "fchmod", "fchown", "chmod", "chown",
         "chroot", "lchflags", "lchmod", "lchown", "getcwd", "chdir"],
    shutil: ["rmtree", "move", "chown"],
    subprocess: ["Popen"],
}
_GUARDED_MODULES = ["ipdb", "joblib", "resource", "psutil", "tkinter"]
_originals = {(mod, name): getattr(mod, name, _MISSING) for mod, names in _GUARDED_ATTRS.items() for name in names}


def run_single_test(func: str, test: str) -> int:
    """Run one test case and return 1 if passed, else 0."""
    execution_context = {"__builtins__": __builtins__}
    try:
        exec(func, execution_context)
        exec(test, execution_context)
        return 1
    except Exception:
        return 0


def local_execute(pairs: List[tuple]) -> List[float]:
    """Execute code-test pairs and return pass rates.

    Args:
        pairs: List of (code, test_cases) tuples

    Returns:
        List of pass rates (0.0 - 1.0)
    """
    results = []
    for code, tests in pairs:
        result = get_successful_tests(code, tests)
        results.append(np.mean(result) if result else 0.0)
    return results


def get_successful_tests(
    program: str,
    tests: List[str],
    max_execution_time: float = 1.0,
    num_workers: int = 4
) -> List[int]:
    """Run a program against a list of tests.

    Args:
        program: Python program string
        tests: List of assert statements
        max_execution_time: Timeout per test in seconds
        num_workers: Number of parallel workers

    Returns:
        List of 0/1 indicating passed or not
    """
    test_length = len(tests)
    if test_length == 0:
        return []
    if not should_execute(program=program, tests=tests):
        return [0] * test_length

    saved_modules = {name: sys.modules.get(name, _MISSING) for name in _GUARDED_MODULES}
    faulthandler_was_enabled = faulthandler.is_enabled()
    reliability_guard()
    results = []

    try:
        with Pool(processes=num_workers) as pool:
            async_results = [pool.apply_async(run_single_test, (program, test)) for test in tests]
            for ar in async_results:
                try:
                    results.append(ar.get(timeout=max_execution_time))
                except TimeoutError:
                    results.append(0)
    finally:
        partial_undo_reliability_guard(saved_modules, faulthandler_was_enabled)
    return results


def should_execute(program: str, tests: List[str]) -> bool:
    """Determine if we should execute this program for safety reasons."""
    dangerous_commands = [
        "threading",
        "multiprocess",
        "multiprocessing",
        "import os",
        "from os",
        "shutil",
        "import torch",
        "from torch",
        "import sklearn",
        "from sklearn",
    ]
    for comm in dangerous_commands:
        if comm in program:
            return False
    return True


def partial_undo_reliability_guard(saved_modules=None, faulthandler_was_enabled=False):
    """Restore everything disabled by reliability_guard (it runs inside the training process)."""
    for (mod, name), original in _originals.items():
        if original is _MISSING:
            if hasattr(mod, name):
                delattr(mod, name)  # attribute the guard created, e.g. os.lchmod on Linux
        else:
            setattr(mod, name, original)
    for name, module in (saved_modules or {}).items():
        if module is _MISSING:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module
    if faulthandler_was_enabled:
        faulthandler.enable()
    os.chdir(cwd)


def reliability_guard(maximum_memory_bytes: Optional[int] = None):
    """Disable destructive functions for safe code execution.

    WARNING: This is NOT a security sandbox. Use with caution.
    """
    import faulthandler
    import platform

    if maximum_memory_bytes is not None:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (maximum_memory_bytes, maximum_memory_bytes))
        resource.setrlimit(resource.RLIMIT_DATA, (maximum_memory_bytes, maximum_memory_bytes))
        if not platform.uname().system == "Darwin":
            resource.setrlimit(resource.RLIMIT_STACK, (maximum_memory_bytes, maximum_memory_bytes))

    faulthandler.disable()

    import builtins
    builtins.exit = None
    builtins.quit = None
    builtins.print = lambda *args, **kwargs: None

    os.makedirs(cache_wd, exist_ok=True)
    os.chdir(cache_wd)

    os.system = None
    os.putenv = None
    os.remove = None
    os.removedirs = None
    os.rmdir = None
    os.fchdir = None
    os.setuid = None
    os.forkpty = None
    os.killpg = None
    os.rename = None
    os.renames = None
    os.truncate = None
    os.replace = None
    os.unlink = None
    os.fchmod = None
    os.fchown = None
    os.chmod = None
    os.chown = None
    os.chroot = None
    os.lchflags = None
    os.lchmod = None
    os.lchown = None
    os.getcwd = None
    os.chdir = None

    shutil.rmtree = None
    shutil.move = None
    shutil.chown = None

    subprocess.Popen = None

    import sys
    sys.modules["ipdb"] = None
    sys.modules["joblib"] = None
    sys.modules["resource"] = None
    sys.modules["psutil"] = None
    sys.modules["tkinter"] = None
