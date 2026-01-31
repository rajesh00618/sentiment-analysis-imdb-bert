"""
Check if required ML dependencies are installed and print versions.
Run: python scripts/check_deps.py
"""
import importlib
modules = ['torch', 'transformers', 'datasets']

for m in modules:
    try:
        mod = importlib.import_module(m)
        print(f"{m} version: {getattr(mod, '__version__', 'unknown')}")
    except Exception as e:
        print(f"{m} import error: {e}")
