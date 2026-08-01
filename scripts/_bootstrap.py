"""Make ``opfml`` importable when running scripts without installing the package.

Each script does ``import _bootstrap`` first. If you instead run
``pip install -e .`` this shim is harmless.
"""
import os
import sys

_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
