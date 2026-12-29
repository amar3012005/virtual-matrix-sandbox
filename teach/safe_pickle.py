"""Load a pickle containing only plain data (dicts/lists/str/numbers/numpy arrays). Anything else (any callable, class, module) is refused, so a downloaded
pickle cannot execute code while being read."""
import pickle, io
ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
           ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"), ("collections", "OrderedDict"), ("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple"), ("builtins", "set")}


class _U(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED: return super().find_class(module, name)
        raise pickle.UnpicklingError("refused %s.%s" % (module, name))


def load(path): return _U(io.BytesIO(open(path, "rb").read())).load()


def load_joblib(path):
    """joblib-format pickle (numpy arrays stored out of band) read with the same whitelist plus joblib's own array wrapper."""
    from joblib import numpy_pickle as NP
    allowed = ALLOWED | {("joblib.numpy_pickle", "NumpyArrayWrapper")}
    class U(NP.NumpyUnpickler):
        def find_class(self, module, name):
            if (module, name) in allowed: return super().find_class(module, name)
            raise pickle.UnpicklingError("refused %s.%s" % (module, name))
    with open(path, "rb") as f: return U(path, f, ensure_native_byte_order=True).load()
