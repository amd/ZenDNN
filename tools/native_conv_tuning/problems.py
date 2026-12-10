# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ******************************************************************************
"""Problems: the lines of a benchdnn --op=conv input file, as the planner matches them.

A line is: name, n, ic, ih, iw, oc, kh, kw, sh, sw, ph, pw [, dt, post, algo, layout, threads,
iters, warmup] [, key=value ...] (benchdnn/doc/conv.md): ph is P or T:B, pw P or L:R, and the
key=value fields (dil=D[:D], groups=G, depthwise=0|1, wcache=0|1|2, inplace=0|1) go anywhere
after the twelfth. wcache and inplace, how the calls hold the filter, leave the workload as it is:
a line keeps them, the key and the match do not take them.
"""
import re
import sys
from dataclasses import dataclass, field

from . import families

# dt: (family, src, dst), from the family modules.
DTYPES = families.dtypes()
# The types benchdnn runs that the native convolution has no kernels of.
OTHER_DTYPES = ("f32",)
ALGOS = ("native", "native_direct", "onednn", "reference")
LAYOUTS = ("oihw", "ohwi", "hwio")
INT32_MAX = (1 << 31) - 1
INT64_MAX = (1 << 63) - 1


class OtherType(ValueError):
    """A line of a type benchdnn runs that the native convolution has no kernels of."""


def _int(s):
    """The integer s as benchdnn's to_int reads it: a sign and digits, of int64."""
    if not re.fullmatch(r"[+-]?[0-9]+", s) or not -INT64_MAX - 1 <= int(s) <= INT64_MAX:
        raise ValueError(f"'{s}' is not an integer")
    return int(s)


def _count(s, low, what):
    """A threads, iters or warmup_iters field: an integer of low to INT32_MAX."""
    v = _int(s)
    if not low <= v <= INT32_MAX:
        raise ValueError(f"{what} {s} is out of range ({low} to {INT32_MAX})")
    return v


def _pair(s):
    """(a, b) of "A:B", or (a, a) of "A" (blanks about the colon allowed)."""
    a, colon, b = (x.strip() for x in s.partition(":"))
    return (_int(a), _int(b) if colon else _int(a))


def _error(p):
    """Why p is no convolution benchdnn runs (its config_error); empty when it is one."""
    if not p.name or any(c in " \t\r\n" for c in p.name):
        return "the name is empty or holds a blank"
    if min(p.n, p.ic, p.ih, p.iw, p.oc, p.kh, p.kw, p.sh, p.sw) < 1:
        return "sizes and strides must be at least 1"
    if min(p.pt, p.pb, p.pl, p.pr) < 0:
        return "pads must not be negative"
    if min(p.dh, p.dw) < 1:
        return "dil must be at least 1"
    if p.groups < 1:
        return "groups must be at least 1"
    if max(p.n, p.ic, p.ih, p.iw, p.oc, p.kh, p.kw, p.sh, p.sw, p.pt, p.pb, p.pl, p.pr, p.dh,
           p.dw, p.groups) > INT32_MAX:
        return "a size, stride, pad, dil or groups is past INT32_MAX"
    if p.algo and p.algo not in ALGOS:
        return f"unknown algo '{p.algo}' (native, onednn, reference)"
    if p.layout not in LAYOUTS:
        return f"unknown layout '{p.layout}' (oihw, ohwi, hwio)"
    if p.depthwise and p.groups != 1:
        return "depthwise sets the groups (one per input channel)"
    if p.depthwise and p.oc % p.ic:
        return "a depthwise oc must be a multiple of ic"
    if p.ic % p.groups or p.oc % p.groups:
        return "groups must divide ic and oc"
    if (p.ih + p.pt + p.pb < (p.kh - 1) * p.dh + 1
            or p.iw + p.pl + p.pr < (p.kw - 1) * p.dw + 1):
        return "the filter is larger than the padded input"
    g = p.ic if p.depthwise else p.groups
    if max(p.n * p.ih * p.iw * p.ic, p.n * p.oh * p.ow * p.oc,
           p.kh * p.kw * (p.ic // g) * p.oc) * 4 > INT64_MAX:
        return "the tensors' bytes do not fit 64 bits"
    return ""


def _pair_text(a, b):
    return str(a) if a == b else f"{a}:{b}"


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
    pt: int
    pb: int
    pl: int
    pr: int
    dt: str = "u8s8u8"
    post: str = "relu"
    rest: list = field(default_factory=list)
    dh: int = 1
    dw: int = 1
    groups: int = 1
    depthwise: bool = False
    # The calls' weight cache type (0, 1 or 2); None for the library's.
    wcache: object = None
    # The filter in a buffer that holds its packed layout, which the calls state.
    inplace: bool = False
    algo: str = ""
    layout: str = "oihw"
    # The line's own threads field (0: OpenMP's); None for none.
    threads: object = None

    @property
    def oh(self):
        return (self.ih + self.pt + self.pb - (self.kh - 1) * self.dh - 1) // self.sh + 1

    @property
    def ow(self):
        return (self.iw + self.pl + self.pr - (self.kw - 1) * self.dw - 1) // self.sw + 1

    @property
    def padded(self):
        return any((self.pt, self.pb, self.pl, self.pr))

    def line(self, algo="native"):
        """The benchdnn line of the problem on algo (its filter layout, where not the line's
        default, kept: a grouped line asking oihw is refused as benchdnn's would be)."""
        fields = [self.name, self.n, self.ic, self.ih, self.iw, self.oc, self.kh, self.kw,
                  self.sh, self.sw, _pair_text(self.pt, self.pb), _pair_text(self.pl, self.pr),
                  self.dt, self.post, algo]
        if self.layout != ("hwio" if self.groups > 1 or self.depthwise else "oihw"):
            fields.append(self.layout)
        if (self.dh, self.dw) != (1, 1):
            fields.append("dil=" + _pair_text(self.dh, self.dw))
        if self.groups != 1:
            fields.append(f"groups={self.groups}")
        if self.depthwise:
            fields.append("depthwise=1")
        if self.wcache is not None:
            fields.append(f"wcache={self.wcache}")
        if self.inplace:
            fields.append("inplace=1")
        return ", ".join(str(x) for x in fields)

    def match(self, threads):
        """The tuning-file match of the problem on threads threads (every match key)."""
        family, src, dst = DTYPES[self.dt]
        return {"family": family, "src": src, "dst": dst, "n": self.n, "ih": self.ih,
                "iw": self.iw, "ic": self.ic, "oh": self.oh, "ow": self.ow, "oc": self.oc,
                "kh": self.kh, "kw": self.kw, "sh": self.sh, "sw": self.sw, "dh": self.dh,
                "dw": self.dw, "pt": self.pt, "pl": self.pl, "pb": self.pb, "pr": self.pr,
                "threads": threads}

    def key(self):
        """The workload: its shape, types and post-op (two layers of one shape and other post-ops
        are two workloads, which share one planner match)."""
        return (self.dt, self.n, self.ic, self.ih, self.iw, self.oc, self.kh, self.kw, self.sh,
                self.sw, self.pt, self.pb, self.pl, self.pr, self.dh, self.dw, self.groups,
                self.depthwise, self.post)


def parse_line(line):
    f = [x.strip() for x in line.split(",")]
    if len(f) < 12 or line.lstrip().startswith("#"):
        return None
    pt, pb = _pair(f[10])
    pl, pr = _pair(f[11])
    p = Problem(f[0], *(_int(x) for x in f[1:10]), pt, pb, pl, pr)
    opt, keys = [], []
    for x in f[12:]:
        key, eq, value = (s.strip() for s in x.partition("="))
        if not eq:
            opt.append(x)
            continue
        if key in keys:
            raise ValueError(f"{p.name}: {key} is given twice")
        keys.append(key)
        if key == "dil":
            p.dh, p.dw = _pair(value)
        elif key == "groups":
            p.groups = _int(value)
        elif key == "depthwise" and value in ("0", "1"):
            p.depthwise = value == "1"
        elif key == "wcache" and value in ("0", "1", "2"):
            p.wcache = int(value)
        elif key == "inplace" and value in ("0", "1"):
            p.inplace = value == "1"
        else:
            raise ValueError(f"{p.name}: unknown field '{x}' (dil=D[:D], groups=G, depthwise=0|1, "
                             "wcache=0|1|2, inplace=0|1)")
    if len(opt) > 7:
        raise ValueError(f"{p.name}: more than 7 fields after pw (dt, post, algo, layout, "
                         "threads, iters, warmup_iters)")

    def has(k):
        return k < len(opt) and opt[k]
    if has(0):
        p.dt = opt[0]
    if has(1):
        p.post = opt[1]
    if has(2):
        p.algo = opt[2]
    if has(3):
        p.layout = opt[3]
    elif p.groups > 1 or p.depthwise:
        p.layout = "hwio"
    if has(4):
        p.threads = _count(opt[4], 0, "threads")
    if has(5):
        _count(opt[5], 1, "iters")
    if has(6):
        _count(opt[6], 0, "warmup_iters")
    p.rest = opt[2:]
    why = _error(p)
    if why:
        raise ValueError(f"{p.name}: {why}")
    if p.dt not in DTYPES:
        error = OtherType if p.dt in OTHER_DTYPES else ValueError
        raise error(f"{p.name}: {p.dt} is no type of the native convolution "
                    f"({', '.join(DTYPES)})")
    return p


def other_threads(problems, threads):
    """The names of the problems whose own threads field is not threads (0 is OpenMP's, which a
    run of threads threads sets)."""
    return [p.name for p in problems if p.threads not in (None, 0, threads)]


def load(path, threads=None):
    """The problems of a benchdnn conv input file, repeated workloads dropped, and a line of
    OTHER_DTYPES skipped with a note on stderr. With threads, ValueError for a line whose own
    threads are other (other_threads), every line checked before the repeats are dropped."""
    out, seen, every = [], set(), []
    with open(path) as f:
        for line in f:
            try:
                p = parse_line(line)
            except OtherType as e:
                print(f"{path}: skipped: {e}", file=sys.stderr)
                continue
            if p is None:
                continue
            every.append(p)
            if p.key() not in seen:
                seen.add(p.key())
                out.append(p)
    other = other_threads(every, threads) if threads is not None else []
    if other:
        raise ValueError(f"{path}: {', '.join(other)} name threads other than {threads}: tune "
                         "them with their own --threads")
    return out
