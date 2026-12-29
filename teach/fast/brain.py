"""One shared SONIC brain for many robots.  Ten separate copies slow each other down about ten times (they fight for the same matrix unit and memory),
so one process holds the network and answers all robots together.  Same weights, same arithmetic as model_encoder.onnx (mode 0, G1 motion) + model_decoder.onnx."""
import os, time, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); NPZ = os.path.join(ROOT, "teach", "out", "fast", "brain.npz")


def export(path=NPZ):
    """once: copy the weights out of the two onnx files (needs the onnx package)"""
    import onnx; from onnx import numpy_helper as h; from teach.sonic import DIR
    g = onnx.load(os.path.join(DIR, "model_encoder.onnx")).graph; I = {i.name: h.to_array(i) for i in g.initializer}; C = {n.output[0]: h.to_array(n.attribute[0].t) for n in g.node if n.op_type == "Constant"}; O = {}
    for j, k in enumerate((0, 2, 4, 6, 8)): O["eW%d" % j] = I["module.encoders.g1.module.%d.weight" % k].T; O["eb%d" % j] = I["module.encoders.g1.module.%d.bias" % k]
    for j in (1, 2, 3, 4): O["q%d" % j] = C["/quantizer/Constant_%d_output_0" % j]
    g = onnx.load(os.path.join(DIR, "model_decoder.onnx")).graph; I = {i.name: h.to_array(i) for i in g.initializer}; C = {n.output[0]: h.to_array(n.attribute[0].t) for n in g.node if n.op_type == "Constant"}
    for j in range(9): O["dW%d" % j] = I["onnx::MatMul_%d" % (151 + j)]; O["db%d" % j] = I["module.decoders.g1_dyn.module.%d.bias" % (2 * j)]
    cut = [int(C["/Constant_%d_output_0" % k][0]) for k in (1, 2, 5, 6)]; O["cut"] = np.minimum(cut, 994)
    os.makedirs(os.path.dirname(path), exist_ok=True); np.savez(path, **O); return O["cut"]


class Brain:
    def __init__(self):
        Z = np.load(NPZ); f = lambda a: np.ascontiguousarray(a, np.float32)
        self.E = [(f(Z["eW%d" % j]), f(Z["eb%d" % j])) for j in range(5)]; self.D = [(f(Z["dW%d" % j]), f(Z["db%d" % j])) for j in range(9)]; self.q = [f(Z["q%d" % j]) for j in (1, 2, 3, 4)]; self.cut = Z["cut"]
    @staticmethod
    def _net(L, x):
        for i, (W, b) in enumerate(L):
            x = x @ W; x += b
            if i < len(L) - 1: x = x / (1 + np.exp(-x))
        return x
    def tokens(self, e):
        """e: (n, 1247) encoder inputs, mode 0"""
        a = np.concatenate([e[:, 4:584].reshape(-1, 10, 58), e[:, 590:650].reshape(-1, 10, 6)], -1)
        s, m, o, d = self.q; z = self._net(self.E, a.reshape(len(e), 640)).reshape(-1, 2, 32); return (np.round(np.tanh(z + s) * m - o) / d).reshape(len(e), 64)
    def act(self, o):
        a, b, c, d = self.cut; return self._net(self.D, np.concatenate([o[:, a:b], o[:, c:d]], 1))[:, :29]


SLOTS = 16


def serve(pipes, ready):
    """the shared brain process: collects whatever robots are waiting, answers them in one go on the graphics chip (processor if there is none)"""
    import torch; from multiprocessing.connection import wait
    b = Brain(); dev = "mps" if torch.backends.mps.is_available() else "cpu"; t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(dev); L = torch.nn.functional
    E = [(t(w.T), t(c)) for w, c in b.E]; D = [(t(w.T), t(c)) for w, c in b.D]; s, m, o, d = map(t, b.q); c0, c1, c2, c3 = b.cut; X = np.zeros((SLOTS, 1247 + 994), np.float32); live = {p: i for i, p in enumerate(pipes)}

    def net(N, x):
        for i, (w, c) in enumerate(N):
            x = L.linear(x, w, c)
            if i < len(N) - 1: x = L.silu(x)
        return x

    def think():      # always the full fixed-size batch, each robot in its own row, so an answer does not depend on who else is asking
        with torch.inference_mode():
            x = torch.from_numpy(X).to(dev); e, q = x[:, :1247], x[:, 1247:]; a = torch.cat([e[:, 4:584].reshape(-1, 10, 58), e[:, 590:650].reshape(-1, 10, 6)], -1)
            k = (torch.round(torch.tanh(net(E, a.reshape(SLOTS, 640)).reshape(-1, 2, 32) + s) * m - o) / d).reshape(SLOTS, 64); q = torch.cat([k, q[:, 64:]], 1); return net(D, torch.cat([q[:, c0:c1], q[:, c2:c3]], 1))[:, :29].cpu().numpy()
    for _ in range(5): think()
    ready.set()
    while live:
        got = []
        for p in wait(list(live)):
            try: X[live[p]] = np.frombuffer(p.recv_bytes(), np.float32); got.append(p)
            except (EOFError, OSError): live.pop(p)
        if got:
            Y = think()
            for p in got:
                try: p.send_bytes(Y[live[p]].tobytes())
                except OSError: live.pop(p)


class Ask:
    """stands in for the two onnx sessions inside a robot: the encoder call is remembered, the decoder call sends both and waits for the shared brain"""
    def __init__(self, pipe): self.p = pipe; self.e = None; self.zero = np.zeros((1, 64), np.float32)
    def pair(self):
        A = self
        class Enc:
            def run(s, n, f): A.e = next(iter(f.values()))[0]; return [A.zero]
        class Dec:
            def run(s, n, f): A.p.send_bytes(np.concatenate([A.e, next(iter(f.values()))[0]]).astype(np.float32).tobytes()); return [np.frombuffer(A.p.recv_bytes(), np.float32)[None]]
        return Enc(), Dec()
