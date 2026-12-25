"""M9.3 noisy sensing for the data-centre world (pre-registered in docs/PREREG_M9_3.md).

DCNoisySensor reads each server temperature as clamp(true + bias + e, 0, 100),
with e a uniform integer in [-noise, +noise] from a seeded RNG. Loads, up/down
flags and demand are read exactly (digital values). The executor and verifier
keep using the TRUE state; nothing here can execute anything.

TempBelief keeps an interval per temperature (M5 ideas): the observation box
intersected with the box predicted by the known model from the previous
belief and the action taken. Because a hotter temperature is never better in
this world (restart needs <= 60, crash above 90, goal needs <= 70), the robust
agent plans and stops on the HOTTEST corner of its belief.
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

from .datacentre import DCState, step

Interval = Tuple[int, int]


class DCNoisySensor:
    def __init__(self, noise: int = 0, bias: int = 0, seed: str = "dcsense") -> None:
        for name, v in (("noise", noise), ("bias", bias)):
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"{name} must be an int")
        if not 0 <= noise <= 50 or not -50 <= bias <= 50:
            raise ValueError("noise must be 0-50 and bias -50..50")
        self.noise, self.bias = noise, bias
        self._rng = random.Random(seed)
        self.readings = 0

    def read(self, true_state: DCState) -> DCState:
        temps = []
        for t in true_state.temps:
            e = self._rng.randint(-self.noise, self.noise) if self.noise else 0
            temps.append(max(0, min(100, t + self.bias + e)))
        self.readings += 1
        return DCState(tuple(temps), true_state.loads, true_state.up, true_state.demand)


def observation_box(reading: DCState, bound: int) -> List[Interval]:
    if isinstance(bound, bool) or not isinstance(bound, int) or bound < 0:
        raise ValueError("bound must be a non-negative int")
    return [(max(0, t - bound), min(100, t + bound)) for t in reading.temps]


def corner(box: List[Interval], reading: DCState, hot: bool) -> DCState:
    temps = tuple(hi if hot else lo for lo, hi in box)
    return DCState(temps, reading.loads, reading.up, reading.demand)


class TempBelief:
    """Interval belief over temperatures with predict / intersect / reset."""

    def __init__(self, bound: int) -> None:
        observation_box(DCState((0,), (0,), (True,), 0), bound)  # validates bound
        self.bound = bound
        self.box: Optional[List[Interval]] = None
        self.alerts = 0
        self._prev: Optional[DCState] = None  # previous reading (exact loads/up)

    def update(self, reading: DCState, executed_action: Optional[str]) -> List[Interval]:
        return self._update_with_obs(observation_box(reading, self.bound), reading, executed_action)

    def _update_with_obs(self, obs: List[Interval], reading: DCState,
                         executed_action: Optional[str]) -> List[Interval]:
        if self.box is None:
            self.box = obs
            self._prev = reading
            return self.box
        pred = self._predict(executed_action, reading)
        new: List[Interval] = []
        for k, ((plo, phi), (olo, ohi)) in enumerate(zip(pred, obs)):
            lo, hi = max(plo, olo), min(phi, ohi)
            if lo > hi:
                self.alerts += 1
                lo, hi = olo, ohi
            new.append((lo, hi))
        self.box = new
        self._prev = reading
        return self.box

    def _predict(self, action: Optional[str], reading: DCState) -> List[Interval]:
        assert self.box is not None and self._prev is not None
        if action is None:
            return list(self.box)
        try:
            s_lo = step(corner(self.box, self._prev, hot=False), action)
            s_hi = step(corner(self.box, self._prev, hot=True), action)
        except ValueError:
            self.alerts += 1
            return [(0, 100)] * len(reading.temps)
        out: List[Interval] = []
        for k in range(len(reading.temps)):
            matches = [s.temps[k] for s in (s_lo, s_hi) if s.up[k] == reading.up[k]]
            if not matches:
                self.alerts += 1
                out.append((0, 100))
            elif len(matches) == 1:
                # the belief allowed either outcome (crash or not): no prediction for this
                # server, so the observation interval is used alone (not a model error)
                out.append((0, 100))
            else:
                out.append((min(matches), max(matches)))
        return out


def hull_boxes(a: List[Interval], b: List[Interval]) -> List[Interval]:
    """Smallest box containing both (M9.5)."""
    return [(min(lo1, lo2), max(hi1, hi2)) for (lo1, hi1), (lo2, hi2) in zip(a, b)]


class DualTempBelief(TempBelief):
    """M9.5: two independent temperature sensors.

    Normal mode intersects the two observation boxes (sound if both sensors are
    within the bound). If the intersection is empty for any server, the sensors
    cannot both be right: count a disagreement, LATCH into hull mode for good, and
    reset this step to the hull (sound if at least one sensor is within the bound).
    The fused box is then combined with the prediction exactly as in TempBelief.
    """

    def __init__(self, bound: int) -> None:
        super().__init__(bound)
        self.latched = False
        self.disagreements = 0

    def update_pair(self, reading_a: DCState, reading_b: DCState,
                    executed_action: Optional[str]) -> List[Interval]:
        if (reading_a.loads, reading_a.up, reading_a.demand) != (reading_b.loads, reading_b.up, reading_b.demand):
            raise ValueError("the two readings must agree on exact (digital) values")
        a, b = observation_box(reading_a, self.bound), observation_box(reading_b, self.bound)
        reset = False
        if not self.latched:
            fused = [(max(lo1, lo2), min(hi1, hi2)) for (lo1, hi1), (lo2, hi2) in zip(a, b)]
            if any(lo > hi for lo, hi in fused):
                self.disagreements += 1
                self.latched = True
                reset = True
        if self.latched:
            fused = hull_boxes(a, b)
        if reset:
            self.box = None  # the earlier (intersected) belief may exclude the truth
        return self._update_with_obs(fused, reading_a, executed_action)
