"""Live sensor compensation for TRVs that regulate their own valves."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from ..utils.device_utils import SETPOINT_OFFSET_MAX, SETPOINT_OFFSET_MIN
from ..utils.temp_utils import ha_temp_to_celsius

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

_MAX_READING_AGE_SECONDS = 30 * 60  # Allow slow battery-powered sensors to report unchanged values.
_OFFSET_DWELL_SECONDS = 5 * 60
_NEW_SAMPLE_WEIGHT = 0.25


def _read_temperature(hass: HomeAssistant, eid: str, now: datetime) -> float | None:
    state = hass.states.get(eid)
    if state is None or state.state in ("unknown", "unavailable"):
        return None
    if (now - state.last_reported).total_seconds() > _MAX_READING_AGE_SECONDS:
        return None
    raw = state.attributes.get("current_temperature") if eid.startswith("climate.") else state.state
    try:
        value = ha_temp_to_celsius(hass, float(raw), entity_id=eid)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


@dataclass(frozen=True)
class TRVOffset:
    celsius: float
    fallback: bool = False


@dataclass
class _Reading:
    room_sensor: str
    pair: tuple[float, float] | None = None
    filtered: float = 0.0
    applied: TRVOffset | None = None
    applied_at: float = 0.0
    setback_offset: TRVOffset | None = None
    setback_at: float = 0.0
    setback_ceiling_ha: float | None = None


class TRVOffsetTracker:
    """Keep the filter and the last applied offset between coordinator cycles."""

    def __init__(self, now: Callable[[], float], utcnow: Callable[[], datetime]) -> None:
        self._now = now
        self._utcnow = utcnow
        self._readings: dict[str, _Reading] = {}

    def estimate(
        self, hass: HomeAssistant, eid: str, room_sensor: str, fallback: float, *, power_boost: float = 0.0
    ) -> TRVOffset:
        record = self._record(eid, room_sensor)
        record.setback_offset = None
        record.setback_ceiling_ha = None
        return self._estimate(hass, eid, record, fallback, power_boost, record.applied, record.applied_at)

    def estimate_setback(
        self, hass: HomeAssistant, eid: str, room_sensor: str, fallback: float, ceiling_ha: float | None
    ) -> tuple[float, float | None]:
        """Use sensor bias only, holding the entry ceiling until active heating resumes."""
        record = self._record(eid, room_sensor)
        if record.setback_offset is None:
            record.setback_ceiling_ha = ceiling_ha
        record.applied = None
        value = self._estimate(hass, eid, record, fallback, 0.0, record.setback_offset, record.setback_at)
        if value != record.setback_offset:
            record.setback_offset = value
            record.setback_at = self._now()
        return value.celsius, record.setback_ceiling_ha

    def _record(self, eid: str, room_sensor: str) -> _Reading:
        record = self._readings.get(eid)
        if record is None or record.room_sensor != room_sensor:
            record = self._readings[eid] = _Reading(room_sensor)
        return record

    def _estimate(
        self,
        hass: HomeAssistant,
        eid: str,
        record: _Reading,
        fallback: float,
        power_boost: float,
        applied: TRVOffset | None,
        applied_at: float,
    ) -> TRVOffset:
        now = self._utcnow()
        device = _read_temperature(hass, eid, now)
        room = _read_temperature(hass, record.room_sensor, now)
        if device is None or room is None:
            record.pair = None
            return TRVOffset(fallback, fallback=True)

        pair = (device, room)
        if pair != record.pair:
            delta = max(SETPOINT_OFFSET_MIN, min(SETPOINT_OFFSET_MAX, device - room))
            if record.pair is None:
                record.filtered = delta
            else:
                record.filtered += _NEW_SAMPLE_WEIGHT * (delta - record.filtered)
            record.pair = pair

        # Dwell only the offset, not the target: schedule changes and overrides still apply immediately.
        if applied is not None and not applied.fallback and self._now() - applied_at < _OFFSET_DWELL_SECONDS:
            return applied
        total = max(SETPOINT_OFFSET_MIN, min(SETPOINT_OFFSET_MAX, record.filtered + power_boost))
        return TRVOffset(round(total, 2))

    def note_applied(self, eid: str, value: TRVOffset) -> None:
        record = self._readings[eid]
        if record.applied != value:
            record.applied = value
            record.applied_at = self._now()

    def applied(self, eid: str, room_sensor: str) -> TRVOffset | None:
        record = self._readings.get(eid)
        return record.applied if record is not None and record.room_sensor == room_sensor else None

    def current_offset(self, eid: str, room_sensor: str) -> TRVOffset | None:
        """Return the offset currently in effect (active heating or setback)."""
        record = self._readings.get(eid)
        if record is None or record.room_sensor != room_sensor:
            return None
        return record.applied if record.applied is not None else record.setback_offset

    def forget(self, eid: str) -> None:
        self._readings.pop(eid, None)

    def prune(self, keep: set[str]) -> None:
        self._readings = {eid: record for eid, record in self._readings.items() if eid in keep}
