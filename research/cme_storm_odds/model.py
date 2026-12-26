"""The model of independent causes: its inputs, its odds, its fit and its parameter file.

A window stays above a depth y only if every possible cause does. The causes are independent of each other:

    P(depth <= y) = O(y)^(hours/36) * P(y) * product over the CMEs of [1 - r a (1 - C(y))]

    O    activity that no CME of the catalogue explains, in 36 hours
    P    the disturbance that is already in progress
    C    the disturbance of a CME that reaches the Earth; r is the chance that it does, a the chance that it arrives in
         the window

O, P and C have the form 1 / (1 + exp(-k e)). For P and C e = log(y/m). For O e = ((y/m)^0.6 - 1) / 0.6, which gives it a
shorter tail. Every log(m) is a constant plus a weighted sum of inputs. The program that is served,
src/cme_storm_odds/CMEStormOdds.jl, computes the same odds from the same parameter file.
"""
import tomllib
from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize

from settings import ARRIVAL, REACH, SPREAD
from tables import expected_arrival

# ---------------------------------------------------------------- frozen choices
# Inputs of O and of C in the three versions.
OTHER = ("yearly_field", "season", "state", "field", "wind_speed", "recurrence", "electric_field")
SIZE = ("margin", "ions", "fresh", "fresh_speed", "yearly_field")
FORMS = {
    "1": (("storm_share", "season", "state", "field", "wind_speed"), ("margin", "ions", "fresh", "fresh_speed")),
    "2": (OTHER, SIZE + ("soon", "soon_field")),
    "2.1": (OTHER, SIZE),
}
RIDGE = dict(other=3., progress=3., size=1.)     # half of this number times the square of a weight is added to the loss
WEIGHT = dict(random=1 / 12, catalogue=1 / 6, realtime=1 / 6)     # weight of a window in the fit; windows share storms
FLOOR = 20.                                      # nT; a smaller depth counts only as "below 20 nT"
TAIL = .6                                        # exponent of O
# nT; the field counts as measured up to the first value and then bends towards the second one. See README.md.
LIMITS = (20., 50.)


# ---------------------------------------------------------------- small formulas
def logistic(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def stretch(d):
    """The variable e of O for d = log(y/m), and its derivative."""
    s = np.exp(np.clip(TAIL * d, -30, 30))
    return (s - 1) / TAIL, s


def bent(x, limits):
    if limits is None:
        return x
    knee, top = limits
    return np.where(x <= knee, x, knee + (top - knee) * (1 - np.exp(-(np.maximum(x, knee) - knee) / (top - knee))))


def zero(x):
    """The values as numbers, with zero in the place of a missing one."""
    return np.nan_to_num(np.asarray(x, float))


def log(x):
    """Logarithm that stays finite when a factor of the likelihood vanishes."""
    return np.log(np.maximum(x, 1e-300))


# ---------------------------------------------------------------- windows as numbers
class Numbers(NamedTuple):
    """Windows in the form that the odds and the fit need. The last four arrays hold one value for each CME."""
    depth: np.ndarray
    weight: np.ndarray
    length: np.ndarray        # in units of 36 hours
    other: np.ndarray         # inputs of O
    progress: np.ndarray      # input of P
    row: np.ndarray           # window to which the CME belongs
    reach: np.ndarray         # logarithm of the odds that the CME disturbs the Earth, without the offset
    in_time: np.ndarray       # chance that it arrives in the window
    size: np.ndarray          # inputs of C


def join(parts):
    """Puts several sets of windows together."""
    first_row = np.cumsum([0] + [len(d.length) for d in parts])
    columns = {name: [getattr(d, name) for d in parts] for name in Numbers._fields}
    columns["row"] = [rows + first for rows, first in zip(columns["row"], first_row)]
    return Numbers(**{name: np.concatenate(x) for name, x in columns.items()})


# ---------------------------------------------------------------- the model
class Model:
    """One version of the model. Its parameters stand in one array; `at` gives the place of each of them:

    log median of O, its weights, log shape of O; log median, weight and log shape of P; offset of the reach;
    log median, weights and log shape of C.
    """

    def __init__(self, version, limits=LIMITS):
        self.version, self.limits = version, limits
        self.other, self.size = FORMS[version]
        n, m = len(self.other), len(self.size)
        self.at = dict(other=slice(1, n + 1), other_shape=n + 1, progress=n + 2, expected=n + 3, progress_shape=n + 4,
                       reach=n + 5, size=n + 6, size_weights=slice(n + 7, n + 7 + m), size_shape=n + 7 + m)
        self.length = n + m + 8
        # The strength of O and C is proportional to the mean field of a year. This weight is 1 and is not fitted.
        self.fixed = []
        if "yearly_field" in self.other:
            self.fixed = [1 + self.other.index("yearly_field"), n + 7 + self.size.index("yearly_field")]
        self.free = np.setdiff1d(np.arange(self.length), self.fixed)

    def names(self):
        return ["other: log median", *("other: " + k for k in self.other), "other: log shape",
                "in progress: log median", "in progress: expected size", "in progress: log shape", "reach: offset",
                "CME: log median", *("CME: " + k for k in self.size), "CME: log shape"]

    def start(self):
        """The values with which the first search begins."""
        p, a = np.zeros(self.length), self.at
        p[0], p[a["other_shape"]] = np.log(28.), .6
        p[a["progress"]], p[a["progress_shape"]] = np.log(26.), 1.6
        p[a["reach"]] = -.2
        p[a["size"]], p[a["size_shape"]] = np.log(30.), 1.1
        p[self.fixed] = 1.
        return p

    # ------------------------------------------------------------ inputs
    def numbers(self, T, weight=1.):
        """The inputs of the windows T on the scales of the model. A missing input counts as an ordinary value.

        The optional column "no_simulations" marks windows for which the list of simulations seemed to be down.
        """
        c, row = T.c, T.c["row"]
        no_simulations = T["no_simulations"][row] if "no_simulations" in T.w else False
        memory = np.exp(-(T["opens"] - T["t"]) / 24)               # the measured state loses its meaning within a day
        yearly = zero(np.log(T["yearly_field"] / 5.5))
        speed, fresh = np.log(c["speed"] / 600), np.exp(-np.maximum(zero(c["age"]), 0) / 24)
        other = dict(
            yearly_field=yearly,
            storm_share=np.log((np.nan_to_num(T["storm_share"], nan=.03) + .005) / .03),
            season=T["season"],
            state=memory,
            field=zero((bent(T["field"], self.limits) - 5) / 5) * memory,
            wind_speed=zero((T["speed"] - 420) / 100) * memory,
            recurrence=zero(T["recurrence"] / 20),
            electric_field=np.log1p(np.maximum(zero(T["electric"]), 0) / .5) * memory,
        )
        field = np.maximum(np.nan_to_num(T["field"], nan=5.), 1)
        size = dict(
            margin=np.clip(c["margin"], -20, 20) / 20,
            ions=np.clip(zero(T["ions"] + .6), -.7, 4)[row],
            fresh=fresh,
            fresh_speed=speed * fresh,
            yearly_field=yearly[row],
            soon=memory[row],
            soon_field=(np.log(field / 6) * memory)[row],
        )
        return Numbers(
            depth=T["depth"],
            weight=np.full(T.n, weight),
            length=(T["closes"] - T["opens"]) / 36,
            other=np.stack([other[k] for k in self.other], 1),
            progress=np.log(np.maximum(np.nan_to_num(T["in_progress"], nan=15.), 10) / 25),
            row=row,
            reach=self.reach(c, speed, no_simulations),
            in_time=self.in_time(c, T["opens"][row], T["closes"][row]),
            size=np.stack([size[k] for k in self.size], 1),
        )

    @staticmethod
    def reach(c, speed, no_simulations=False):
        """Logarithm of the odds that a CME disturbs the Earth, before the offset is added."""
        m = np.clip(c["margin"], -40, 40) / 20
        hit, run = zero(c["hit"]), zero(c["run"])
        s = REACH["standard"]
        standard = s[0] + s[1] * m + s[2] * np.maximum(m, 0) + s[3] * hit + s[4] * run * (1 - hit) \
            + s[5] * zero(c["glancing"]) * hit + s[6] * speed
        # A CME without a simulation, while it is young or while the list is down: the simulation may still come.
        w = REACH["waiting"]
        waiting = w[0] + w[1] * m + w[2] * np.maximum(m, 0) + w[3] * np.log(np.maximum(c["speed"], 50) / 600)
        return np.where((run == 0) & ((zero(c["age"]) < REACH["waiting_hours"]) | no_simulations), waiting, standard)

    @staticmethod
    def in_time(c, opens, closes):
        """Chance that a CME arrives in its window."""
        arrival = expected_arrival(c["arrival_speed"], c["arrival_run"])
        before_end = logistic((closes - arrival - ARRIVAL["end_shift"]) / ARRIVAL["softness"])
        before_opening = logistic((opens - arrival - ARRIVAL["opening_shift"]) / ARRIVAL["softness"])
        return np.maximum(before_end - before_opening, 0)

    # ------------------------------------------------------------ odds
    def terms(self, p, d):
        """Log median and shape of O, P and C, and the chance that each CME reaches the Earth."""
        a = self.at
        other = p[0] + d.other @ p[a["other"]], np.exp(p[a["other_shape"]])
        progress = p[a["progress"]] + d.progress * p[a["expected"]], np.exp(p[a["progress_shape"]])
        size = p[a["size"]] + d.size @ p[a["size_weights"]], np.exp(p[a["size_shape"]])
        return other, progress, size, logistic(d.reach + p[a["reach"]])

    def odds(self, p, d, depths):
        """Chance of a storm deeper than each of the depths (nT), one row for each window."""
        (mo, ko), (mp, kp), (mc, kc), reach = self.terms(p, d)
        chance = d.in_time * reach
        out = np.empty((len(d.length), len(depths)))
        for j, u in enumerate(np.log(depths)):
            quiet = d.length * log(logistic(ko * stretch(u - mo)[0])) + log(logistic(kp * (u - mp)))
            deeper = 1 - logistic(kc * (u - mc))
            out[:, j] = 1 - np.exp(quiet + np.bincount(d.row, np.log(1 - chance * deeper), len(quiet)))
        return out

    # ------------------------------------------------------------ fit
    def penalty(self):
        w, a = np.zeros(self.length), self.at
        w[a["other"]], w[a["expected"]], w[a["size_weights"]] = RIDGE["other"], RIDGE["progress"], RIDGE["size"]
        return w

    def loss(self, p, d):
        """Minus the logarithm of the likelihood of the depths, plus the penalty of the weights, and its gradient.

        With u = log(depth) the density is exp(L) h. L is the sum of the logarithms of the factors of P(depth <= y), and
        h = dL/du is the sum of the rates of the causes. A window below FLOOR counts with exp(L) at FLOOR.
        """
        (mo, ko), (mp, kp), (mc, kc), reach = self.terms(p, d)
        a, row, n, wt, x = self.at, d.row, len(d.length), d.weight, d.length
        u, seen = np.log(np.maximum(d.depth, FLOOR)), d.depth > FLOOR

        # O and P: the variable e, its derivative s and the value of the function
        eo, so = stretch(u - mo)
        ep = u - mp
        O, P = logistic(ko * eo), logistic(kp * ep)
        # C: value F and its complement S; w is the chance that the CME comes, G its factor
        ec = u[row] - mc
        F = logistic(kc * ec)
        S, Q = 1 - F, F * (1 - F)
        w = d.in_time * reach
        G = 1 - w * S
        L = np.bincount(row, np.log(G), n) + x * log(O) + log(P)
        h = np.bincount(row, w * kc * Q / G, n) + x * ko * (1 - O) * so + kp * (1 - P)
        penalty = self.penalty()
        value = -(wt * (L + np.where(seen, log(h), 0))).sum() + .5 * penalty @ (p * p)

        g = penalty * p
        i = np.where(seen, 1 / np.maximum(h, 1e-300), 0)          # derivative of log(h)
        # O: `q` is the derivative with respect to the log median
        q = wt * x * (1 - O) * ko * so * (-1 + i * (ko * O * so - TAIL))
        g[0] -= q.sum()
        g[a["other"]] -= d.other.T @ q
        g[a["other_shape"]] -= (wt * x * ko * (1 - O) * (eo + i * so * (1 - ko * eo * O))).sum()
        # P: the same with s = 1 and without an exponent
        q = wt * (1 - P) * kp * (-1 + i * kp * P)
        g[a["progress"]] -= q.sum()
        g[a["expected"]] -= d.progress @ q
        g[a["progress_shape"]] -= (wt * kp * (1 - P) * (ep + i * (1 - kp * ep * P))).sum()
        # C: derivatives of L + log(h) with respect to w and to F
        i, wt = i[row], wt[row]
        by_w = -S / G + i * kc * Q / G ** 2
        by_F = w / G + i * w * kc * ((1 - 2 * F) / G - Q * w / G ** 2)
        g[a["reach"]] -= (wt * by_w * w * (1 - reach)).sum()
        q = wt * kc * Q * by_F
        g[a["size"]] += q.sum()
        g[a["size_weights"]] += q @ d.size
        g[a["size_shape"]] -= (wt * kc * Q * (ec * by_F + i * w / G)).sum()
        g[self.fixed] = 0.
        return value, g

    def curvature(self, p, d):
        """Second derivatives of the loss for the free parameters, from differences of the gradient."""
        steps = 1e-4 * np.eye(self.length)[self.free]
        H = np.stack([(self.loss(p + e, d)[1] - self.loss(p - e, d)[1])[self.free] / 2e-4 for e in steps])
        return (H + H.T) / 2

    def directions(self, H):
        """Steps in which the loss is nearly round: the main axes of the curvature H, each one standard error long."""
        w, V = np.linalg.eigh(H)
        D = np.zeros((self.length, self.length))
        D[np.ix_(self.free, self.free)] = V / np.sqrt(np.maximum(w, 1e-2))
        return D

    def minimise(self, d, p, D=None):
        """Smallest loss from the start values p. The search takes its steps along the columns of D."""
        D = np.eye(self.length) if D is None else D

        def loss(z):
            value, g = self.loss(p + D @ z, d)
            return value, D.T @ g

        limits = dict(maxiter=600, maxfun=1200, ftol=1e-10, gtol=1e-3)
        return p + D @ minimize(loss, np.zeros(self.length), jac=True, method="L-BFGS-B", options=limits).x


# ---------------------------------------------------------------- parameter file
def read_parameters(path):
    """The model, the parameters and the whole content of a file.

    The odds of version 1 are those of its test. The field had no limit then, because its file has none.
    """
    with open(path, "rb") as f:
        z = tomllib.load(f)
    other, progress, size = z["other_activity"], z["storm_in_progress"], z["cme_size"]
    inputs = [set(part) - {"log_median", "log_shape", "tail"} for part in (other, size)]
    version = next((v for v, form in FORMS.items() if inputs == [set(form[0]), set(form[1])]), None)
    if version is None:
        raise ValueError(f"{path}: these inputs belong to no version of the model")
    for part, frozen in (("cme_reach", REACH), ("cme_arrival", ARRIVAL)):
        for name, value in frozen.items():
            if not np.array_equal(z[part][name], value):
                raise ValueError(f"{path}: {part}.{name} differs from the frozen value")
    M = Model(version, LIMITS if "limits" in z else None)
    p = [other["log_median"], *(other[k] for k in M.other), other["log_shape"],
         progress["log_median"], progress["expected_size"], progress["log_shape"], z["cme_reach"]["offset"],
         size["log_median"], *(size[k] for k in M.size), size["log_shape"]]
    return M, np.array(p, float), z


PARAMETER_FILE = """\
# Parameters of the storm forecast after a coronal mass ejection, version 2.1 (CMEStormOdds.jl).
format = 2
note = "{note}"

# Activity that no CME of the catalogue explains; valid for 36 hours, other lengths by the power length/36.
# Inputs: log(yearly field / 5.5 nT); two storm seasons per year; age of the measured state exp(-h/24), h = hours until the window opens; and, multiplied by it, (field - 5)/5,
# (speed - 420)/100 and log(1 + electric field / 0.5 mV/m); minus the mean Dst one solar rotation before the window / 20 nT.
[other_activity]
{other}
tail = 0.6

# Disturbance that is already in progress.
[storm_in_progress]
{progress}
tail = 0.0

# Size of the disturbance caused by a CME that reaches the Earth.
[cme_size]
{size}
tail = 0.0

# Chance that a CME reaches the Earth (logit). standard: constant, margin/20 deg, the same above zero, predicted arrival, simulation without arrival, glancing blow, log(speed/600).
# waiting: constant, margin/20 deg, the same above zero, log(speed/600); used while a young CME has no simulation on file.
[cme_reach]
{reach}

# Arrival: hours from 21.5 solar radii = exp(log_transit_600) * (speed/600)^transit_exponent, averaged with the simulated arrival plus simulation_shift hours.
[cme_arrival]
{arrival}

{spread}

# The field counts as measured up to field_knee and then bends smoothly towards field_limit (nT).
[limits]
{limits}

# Yearly field (nT) that is used while its source does not answer: value on the day after the last window of the fit.
[fallback]
{fallback}

# Range of the state inputs that holds 99.9 % of the windows of the fit. Outside it the forecast is an extrapolation and the program says so.
[range_of_fit]
{ranges}
"""


def write_parameters(path, p, note, fallback, ranges):
    """Writes the parameters p of version 2.1 in the form that CMEStormOdds.jl reads.

    `fallback` is the yearly field at the end of the fit, and `ranges` holds the range of every state input in the
    windows of the fit.
    """
    M = Model("2.1")
    a = M.at

    def text(x):
        return "[" + ", ".join(map(text, x)) + "]" if isinstance(x, tuple) else repr(float(x))

    def lines(**values):
        return "\n".join(f"{name} = {text(x)}" for name, x in values.items())

    spread = [f"# Hours to add to the expected arrival, from {s['events']} disturbances before 2023.\n[arrival_{name}]\n"
              + lines(centre=s["centre"], range68=s["range68"], range90=s["range90"]) for name, s in SPREAD.items()]
    content = PARAMETER_FILE.format(
        note=note,
        other=lines(log_median=p[0], **dict(zip(M.other, p[a["other"]])), log_shape=p[a["other_shape"]]),
        progress=lines(log_median=p[a["progress"]], expected_size=p[a["expected"]], log_shape=p[a["progress_shape"]]),
        size=lines(log_median=p[a["size"]], **dict(zip(M.size, p[a["size_weights"]])), log_shape=p[a["size_shape"]]),
        reach=lines(offset=p[a["reach"]], **REACH),
        arrival=lines(**ARRIVAL),
        spread="\n\n".join(spread),
        limits=lines(field_knee=LIMITS[0], field_limit=LIMITS[1]),
        fallback=lines(yearly_field=fallback),
        ranges="\n".join("%s = [%.4g, %.4g]" % (name, *x) for name, x in ranges.items()),
    )
    with open(path, "w", newline="\n") as f:
        f.write(content)
