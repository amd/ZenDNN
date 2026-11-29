# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ******************************************************************************
"""Problems: the lines of a benchdnn --op=conv input file, as the planner matches them.

A line is: name, n, ic, ih, iw, oc, kh, kw, sh, sw, ph, pw [, dt, post, algo, layout, threads,
iters, warmup] (benchdnn/conv/conv_benchdnn.cpp).
"""
from dataclasses import dataclass, field

# dt: (family, src, dst)
DTYPES = {
    "u8s8u8": ("int8", "u8", "u8"), "u8s8s8": ("int8", "u8", "s8"),
    "u8s8f32": ("int8", "u8", "f32"), "u8s8bf16": ("int8", "u8", "bf16"),
    "s8s8s8": ("int8", "s8", "s8"), "s8s8u8": ("int8", "s8", "u8"),
    "bf16": ("bf16", "bf16", "bf16"), "bf16f32": ("bf16", "bf16", "f32"),
}


@dataclass
class Problem:
    name: str
    n: int
    ic: int
    ih: int
    iw: int
    oc: int
    kh: int
    kw: int
    sh: int
    sw: int
    ph: int
    pw: int
    dt: str = "u8s8u8"
    post: str = "relu"
    rest: list = field(default_factory=list)

    @property
    def oh(self):
        return (self.ih + 2 * self.ph - self.kh) // self.sh + 1

    @property
    def ow(self):
        return (self.iw + 2 * self.pw - self.kw) // self.sw + 1

    def line(self, algo="native"):
        """The benchdnn line of the problem on algo."""
        fields = [self.name, self.n, self.ic, self.ih, self.iw, self.oc, self.kh, self.kw,
                  self.sh, self.sw, self.ph, self.pw, self.dt, self.post, algo]
        return ", ".join(str(x) for x in fields)

    def match(self, threads):
        """The tuning-file match of the problem on threads threads (every match key)."""
        family, src, dst = DTYPES[self.dt]
        return {"family": family, "src": src, "dst": dst, "n": self.n, "ih": self.ih,
                "iw": self.iw, "ic": self.ic, "oh": self.oh, "ow": self.ow, "oc": self.oc,
                "kh": self.kh, "kw": self.kw, "sh": self.sh, "sw": self.sw, "dh": 1, "dw": 1,
                "pt": self.ph, "pl": self.pw, "pb": self.ph, "pr": self.pw, "threads": threads}

    def key(self):
        """The workload: its shape, types and post-op (two layers of one shape and other post-ops
        are two workloads, which share one planner match)."""
        return (self.dt, self.n, self.ic, self.ih, self.iw, self.oc, self.kh, self.kw, self.sh,
                self.sw, self.ph, self.pw, self.post)


def parse_line(line):
    f = [x.strip() for x in line.split(",")]
    if len(f) < 12 or line.lstrip().startswith("#"):
        return None
    vals = [int(x) for x in f[1:12]]
    p = Problem(f[0], *vals)
    if len(f) > 12 and f[12]:
        p.dt = f[12]
    if p.dt not in DTYPES:
        raise ValueError(f"{p.name}: {p.dt} is no type of the native convolution "
                         f"({', '.join(DTYPES)})")
    if len(f) > 13 and f[13]:
        p.post = f[13]
    p.rest = f[14:]
    return p


def load(path):
    """The problems of a benchdnn conv input file, repeated workloads dropped."""
    out, seen = [], set()
    with open(path) as f:
        for line in f:
            p = parse_line(line)
            if p is not None and p.key() not in seen:
                seen.add(p.key())
                out.append(p)
    return out
