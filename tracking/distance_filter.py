"""Per-track distance filtering (issue #9, ⑦ filter).

Each ``track_id`` keeps its own exponential moving average, so two bumps in the
same frame never share state — the failure mode called out in
``docs/interface.md`` ⑦.  Rules:

* ``distance is None`` does **not** update the state and returns ``None``: an
  invalid frame must not pull the estimate towards zero;
* a target that stays detected but unmeasurable keeps its state alive, so a
  single bad frame neither resets nor drops it;
* a state untouched for more than ``max_age`` frames is removed, matching the
  tracker dropping the track.

``begin_frame()`` / ``end_frame()`` bracket one frame so the ageing rule has a
clock; :func:`filter_distance` keeps the documented one-argument-pair
signature for ad-hoc use and never ages states.
"""


class DistanceFilter:
    """Independent EMA state per ``track_id``."""

    def __init__(self, alpha=0.5, max_age=5):
        alpha = float(alpha)
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.max_age = int(max_age)
        self._values = {}
        self._last_frame = {}
        self._frame = 0

    def begin_frame(self):
        """Start a new frame; call once before filtering that frame's targets."""
        self._frame += 1

    def end_frame(self):
        """Drop the state of targets unseen for more than ``max_age`` frames."""
        for track_id in [
            track_id
            for track_id, frame in self._last_frame.items()
            if self._frame - frame > self.max_age
        ]:
            del self._values[track_id]
            del self._last_frame[track_id]

    def filter_distance(self, track_id, distance):
        """Return the smoothed distance for ``track_id``, or ``None`` if invalid."""
        if distance is None:
            if track_id in self._last_frame:
                self._last_frame[track_id] = self._frame
            return None
        state = self._values.get(track_id)
        if state is None:
            self._values[track_id] = dict(distance)
        else:
            for key, value in distance.items():
                smoothed = self.alpha * value + (1.0 - self.alpha) * state[key]
                state[key] = smoothed
        self._last_frame[track_id] = self._frame
        return dict(self._values[track_id])

    def reset(self):
        self._values.clear()
        self._last_frame.clear()
        self._frame = 0


_default_filter = DistanceFilter()


def filter_distance(track_id, distance):
    """Module-level wrapper matching ``docs/interface.md`` ⑦."""
    return _default_filter.filter_distance(track_id, distance)
