"""Build and enable the validated paper-compatible squared-error criterion.

The historical pump-response models were trained with a Windows x64 UCRT whose
pow(x, 2) implementation differs in the last bit from the current system UCRT.
That difference controls two impurity stopping decisions in n54 and n458.  This
module builds a small Cython RegressionCriterion extension and loads the
validated SDK runtime without replacing system DLLs or scikit-learn files.
"""

import hashlib
import importlib.machinery
import importlib.util
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

DEFAULT_UCRT_PATH = Path(
    "D:/Windows Kits/10/Redist/10.0.22621.0/ucrt/DLLs/x64/ucrtbase.dll"
)
VALIDATED_UCRT_SHA256 = "91d027417ff2301b7135e864a5df6693488f8412ff87040f4897e0e03bc2577b"
SUPPORTED_SKLEARN_VERSION = "1.3.2"
EXTENSION_NAME = "_compatible_mse"
_SOURCE = Path(__file__).resolve().with_suffix(".pyx")
_REPOSITORY = Path(__file__).resolve().parents[3]


def resolve_ucrt_runtime(runtime_path=None):
    """Resolve and verify the validated x64 SDK UCRT runtime."""
    candidate = runtime_path or os.environ.get("RFLOMA_UCRT") or DEFAULT_UCRT_PATH
    path = Path(candidate).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Validated UCRT runtime not found: {path}. Set RFLOMA_UCRT or pass --ucrt."
        )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != VALIDATED_UCRT_SHA256:
        raise RuntimeError(
            f"UCRT runtime SHA-256 mismatch for {path}: got {digest}, "
            f"expected {VALIDATED_UCRT_SHA256}"
        )
    return path


def _build_directory():
    override = os.environ.get("WDN_COMPAT_MSE_BUILD_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return _REPOSITORY / "leak_detection" / "cache" / "compatible_mse"


def _check_sklearn():
    import sklearn

    if sklearn.__version__ != SUPPORTED_SKLEARN_VERSION:
        raise RuntimeError(
            f"Paper-compatible MSE requires scikit-learn {SUPPORTED_SKLEARN_VERSION}, "
            f"found {sklearn.__version__}"
        )


def _fingerprint():
    import numpy
    import sklearn

    source = _SOURCE.read_bytes()
    payload = b"|".join(
        (
            source,
            sys.version.encode("utf-8"),
            numpy.__version__.encode("utf-8"),
            sklearn.__version__.encode("utf-8"),
        )
    )
    return hashlib.sha256(payload).hexdigest()


def _find_extension(build_dir):
    matches = sorted(build_dir.glob(f"{EXTENSION_NAME}*.pyd"))
    return matches[0] if matches else None


def _compile_extension(build_dir):
    build_dir.mkdir(parents=True, exist_ok=True)
    target_source = build_dir / f"{EXTENSION_NAME}.pyx"
    target_source.write_bytes(_SOURCE.read_bytes())
    script = build_dir / "_build_compatible_mse.py"
    script.write_text(
        "import importlib.util, os, sys\n"
        "from pathlib import Path\n"
        "import numpy\n"
        "vendor = Path(importlib.util.find_spec('setuptools').origin).parent / '_vendor'\n"
        "sys.path.insert(0, str(vendor))\n"
        "from setuptools import setup, Extension\n"
        "from Cython.Build import cythonize\n"
        "os.chdir(Path(__file__).resolve().parent)\n"
        "setup(name='_compatible_mse', script_args=['build_ext', '--inplace', '--force'],\n"
        "      ext_modules=cythonize([Extension('_compatible_mse', ['_compatible_mse.pyx'],\n"
        "          include_dirs=[numpy.get_include()], extra_compile_args=['/fp:precise'])],\n"
        "          force=True, compiler_directives={'language_level': 3}))\n",
        encoding="utf-8",
    )
    try:
        result = subprocess.run(
            [sys.executable, "-B", str(script)],
            cwd=build_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as error:
        raise RuntimeError(f"Could not launch Cython build: {error}") from error
    if result.returncode != 0:
        raise RuntimeError(
            "Failed to build paper-compatible MSE extension. "
            "Ensure Cython 0.29.32 and MSVC Build Tools are available.\n"
            f"STDOUT:\n{result.stdout[-4000:]}\nSTDERR:\n{result.stderr[-4000:]}"
        )
    extension = _find_extension(build_dir)
    if extension is None:
        raise RuntimeError(f"Build completed without producing {EXTENSION_NAME}*.pyd in {build_dir}")
    return extension


def _load_extension(path):
    loader = importlib.machinery.ExtensionFileLoader(EXTENSION_NAME, str(path))
    spec = importlib.util.spec_from_loader(EXTENSION_NAME, loader)
    if spec is None:
        raise ImportError(f"Could not load extension spec from {path}")
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def ensure_compatible_mse(runtime_path=None, *, rebuild=False):
    """Return the configured Cython MSE module for the validated UCRT runtime."""
    _check_sklearn()
    runtime = resolve_ucrt_runtime(runtime_path)
    build_dir = _build_directory()
    fingerprint_file = build_dir / ".source_fingerprint"
    fingerprint = _fingerprint()
    extension = None
    if not rebuild and fingerprint_file.is_file() and fingerprint_file.read_text(encoding="utf-8") == fingerprint:
        extension = _find_extension(build_dir)
    if extension is None:
        extension = _compile_extension(build_dir)
        fingerprint_file.write_text(fingerprint, encoding="utf-8")
    module = _load_extension(extension)
    module.configure(str(runtime))
    return module


@contextmanager
def compatible_mse_training(runtime_path=None, *, rebuild=False):
    """Temporarily register CompatMSE for squared_error and restore it afterwards."""
    module = ensure_compatible_mse(runtime_path, rebuild=rebuild)
    from sklearn.tree import _classes

    registry = _classes.CRITERIA_REG
    sentinel = object()
    original = registry.get("squared_error", sentinel)
    registry["squared_error"] = module.CompatMSE
    try:
        yield module
    finally:
        if original is sentinel:
            registry.pop("squared_error", None)
        else:
            registry["squared_error"] = original
