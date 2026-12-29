"""Launch Portrait Fit from a stock Python installation."""
import os
import sys


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    os.environ.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    from portrait_fit.cli import main

    sys.exit(main())
