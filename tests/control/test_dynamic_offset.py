"""Dynamic TRV setpoints use live sensor bias and an optional power boost."""

from datetime import UTC, datetime, timedelta

import pytest
from homeassistant.core import State

from custom_components.roommind.const import MODE_HEATING, MODE_IDLE, TargetTemps
from custom_components.roommind.control.mpc_controller import MPCController
from custom_components.roommind.control.thermal_model import RoomModelManager
from custom_components.roommind.managers.heat_source_orchestrator import DeviceCommand, HeatSourcePlan
from custom_components.roommind.managers.trv_offset_tracker import TRVOffset, TRVOffsetTracker

from .conftest import build_hass, make_room
from .test_setpoint_offset import _sent

TRV = "climate.dev"
SENSOR = "sensor.room"
NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _device(current, *, temperature=19.0, reported=NOW, maximum=30.0):
    return State(
        TRV,
        "heat",
        {
            "hvac_modes": ["heat", "off"],
            "min_temp": 5.0,
            "max_temp": maximum,
            "target_temp_step": 0.5,
            "temperature": temperature,
            "current_temperature": current,
        },
        last_reported=reported,
    )


@pytest.mark.parametrize("orchestrated", [False, True])
@pytest.mark.asyncio
async def test_dynamic_offset_applies_to_preheat_and_leaves_idle_alone(orchestrated):
    hass = build_hass()
    states = {TRV: _device(23.1), SENSOR: State(SENSOR, "20.5", last_reported=NOW)}
    hass.states.get = states.get
    room = make_room(thermostats=[TRV], climate_mode="heat_only")
    room["temperature_sensor"] = SENSOR
    room["devices"][0].update(setpoint_mode="dynamic_offset", setpoint_offset=-1.0, idle_action="low")
    tracker = TRVOffsetTracker(lambda: 1000.0, lambda: NOW)
    controller = MPCController(hass, room, model_manager=RoomModelManager(), trv_offsets=tracker)
    controller._lead_heat = 22.0
    plan = (
        HeatSourcePlan([DeviceCommand(TRV, "primary", "thermostat", True, 1.0, "test")], "primary", "test")
        if orchestrated
        else None
    )
    targets = TargetTemps(heat=21.0, cool=None)

    await controller.async_apply(MODE_HEATING, targets, current_temp=20.5, heat_source_plan=plan)
    assert _sent(hass) == [24.5]
    assert tracker.applied(TRV, SENSOR) == TRVOffset(2.6)

    states[TRV] = _device(30.0, temperature=24.5)
    await controller.async_apply(MODE_HEATING, targets, current_temp=20.5, heat_source_plan=plan)
    assert _sent(hass) == [24.5]  # New sensor bias alone doesn't send within the dwell.

    await controller.async_apply(
        MODE_HEATING, TargetTemps(heat=23.0, cool=None), current_temp=20.5, heat_source_plan=plan
    )
    assert _sent(hass)[-1] == 25.5  # A target change takes effect immediately, using the held offset.

    states[TRV] = _device(None, temperature=25.5)
    await controller.async_apply(MODE_HEATING, targets, current_temp=20.5, heat_source_plan=plan)
    assert _sent(hass)[-1] == 21.0
    assert tracker.applied(TRV, SENSOR) == TRVOffset(-1.0, fallback=True)

    hass.services.async_call.reset_mock()
    await controller.async_apply(MODE_IDLE, targets, current_temp=20.5)
    assert _sent(hass) == [5.0]
    assert controller.dynamic_offset_active_eids == set()


def test_tracker_smooths_new_pairs_and_holds_offset_without_reusing_stale_values():
    hass = build_hass()
    states = {TRV: _device(22.0), SENSOR: State(SENSOR, "20.0", last_reported=NOW)}
    hass.states.get = states.get
    seconds = 0.0
    tracker = TRVOffsetTracker(lambda: seconds, lambda: NOW + timedelta(seconds=seconds))
    first = tracker.estimate(hass, TRV, SENSOR, 0.5)
    assert first == TRVOffset(2.0)
    tracker.note_applied(TRV, first)

    seconds = 60.0
    states[TRV] = _device(26.0)
    assert tracker.estimate(hass, TRV, SENSOR, 0.5) == first
    seconds = 300.0
    assert tracker.estimate(hass, TRV, SENSOR, 0.5) == TRVOffset(3.0)
    assert tracker.estimate(hass, TRV, SENSOR, 0.5) == TRVOffset(3.0)

    seconds = 1801.0
    states[TRV] = _device(26.0, reported=NOW + timedelta(seconds=seconds))
    assert tracker.estimate(hass, TRV, SENSOR, 0.5) == TRVOffset(0.5, fallback=True)


@pytest.mark.parametrize("orchestrated", [False, True])
@pytest.mark.asyncio
async def test_dynamic_power_boost_scales_and_respects_dwell_and_fallback(orchestrated):
    hass = build_hass()
    states = {TRV: _device(22.0), SENSOR: State(SENSOR, "20.0", last_reported=NOW)}
    hass.states.get = states.get
    seconds = 0.0
    tracker = TRVOffsetTracker(lambda: seconds, lambda: NOW + timedelta(seconds=seconds))
    room = make_room(thermostats=[TRV], climate_mode="heat_only")
    room["temperature_sensor"] = SENSOR
    room["devices"][0].update(
        setpoint_mode="dynamic_offset",
        dynamic_power_boost=3.0,
        setpoint_offset=-1.0,
        idle_action="setback",
        setback_offset=2.0,
    )
    controller = MPCController(hass, room, model_manager=RoomModelManager(), trv_offsets=tracker)
    targets = TargetTemps(heat=21.0, cool=None)

    async def heat(power):
        plan = (
            HeatSourcePlan([DeviceCommand(TRV, "primary", "thermostat", True, power, "test")], "primary", "test")
            if orchestrated
            else None
        )
        await controller.async_apply(
            MODE_HEATING,
            targets,
            power_fraction=1.0 if orchestrated else power,
            current_temp=20.0,
            heat_source_plan=plan,
        )

    await heat(0.5)
    assert _sent(hass) == [24.5]
    assert tracker.applied(TRV, SENSOR) == TRVOffset(3.5)
    states[TRV] = _device(22.0, temperature=24.5)
    seconds = 299.0
    await heat(1.0)
    assert _sent(hass) == [24.5]
    seconds = 300.0
    await heat(1.0)
    assert _sent(hass) == [24.5, 26.0]
    seconds = 600.0
    states[TRV] = _device(22.0, temperature=26.0, maximum=25.0)
    await heat(1.0)
    assert _sent(hass)[-1] == 24.5  # The device-limit guard leaves one setpoint step below max.
    states[TRV] = _device(None, temperature=24.5, maximum=25.0)
    await heat(1.0)
    assert _sent(hass)[-1] == 20.0
    assert tracker.applied(TRV, SENSOR) == TRVOffset(-1.0, fallback=True)

    await controller.async_apply(MODE_IDLE, targets, current_temp=21.0)
    assert _sent(hass)[-1] == 18.0


def test_tracker_converts_units_rejects_nonfinite_and_bounds_offset():
    hass = build_hass()
    states = {TRV: _device(22.0), SENSOR: State(SENSOR, "68", {"unit_of_measurement": "°F"}, last_reported=NOW)}
    hass.states.get = states.get
    tracker = TRVOffsetTracker(lambda: 1000.0, lambda: NOW)
    assert tracker.estimate(hass, TRV, SENSOR, 0.0) == TRVOffset(2.0)
    states[TRV] = _device(float("nan"))
    assert tracker.estimate(hass, TRV, SENSOR, 0.0) == TRVOffset(0.0, fallback=True)
    states[TRV] = _device(40.0)
    assert tracker.estimate(hass, TRV, SENSOR, 0.0, power_boost=3.0) == TRVOffset(10.0)


@pytest.mark.parametrize("parked", [False, True])
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.asyncio
async def test_dynamic_setback_uses_sensor_bias_without_boost_and_never_raises_active_setpoint(parked, missing):
    hass = build_hass()
    states = {TRV: _device(18.0, temperature=24.0), SENSOR: State(SENSOR, "20.0", last_reported=NOW)}
    hass.states.get = states.get
    tracker = TRVOffsetTracker(lambda: 0.0, lambda: NOW)
    room = make_room(thermostats=[TRV], climate_mode="heat_only")
    room["temperature_sensor"] = SENSOR
    room["devices"][0].update(
        setpoint_mode="dynamic_offset",
        dynamic_power_boost=1.0,
        setpoint_offset=3.0,
        idle_action="setback",
        setback_offset=2.0,
    )
    targets = TargetTemps(heat=21.0, cool=None)

    def controller():
        return MPCController(hass, room, model_manager=RoomModelManager(), trv_offsets=tracker)

    await controller().async_apply(MODE_HEATING, targets, current_temp=20.0)
    assert _sent(hass) == [20.0]
    if missing:
        # The TRV hasn't echoed the heating command yet. Its +3 fallback would send 22 °C.
        states[TRV] = _device(None, temperature=24.0)
    plan = (
        HeatSourcePlan([DeviceCommand(TRV, "primary", "thermostat", False, 0.0, "test")], "secondary", "test")
        if parked
        else None
    )
    mode = MODE_HEATING if parked else MODE_IDLE
    expected = 20.0 if missing else 17.0
    ctrl = controller()
    await ctrl.async_apply(mode, targets, current_temp=21.0, heat_source_plan=plan)
    # With missing data the capped value equals the cached heating command;
    # upstream Setback does not send the same command twice.
    assert _sent(hass) == ([20.0] if missing else [20.0, expected])
    assert ctrl.dynamic_offset_setback_eids == {TRV}
    assert tracker.applied(TRV, SENSOR) is None

    # Keep the transition ceiling across updates even if the device reports higher.
    states[TRV] = _device(None if missing else 18.0, temperature=26.0)
    ctrl = controller()
    before = len(_sent(hass))
    await ctrl.async_apply(mode, targets, current_temp=21.0, heat_source_plan=plan)
    assert all(value <= expected for value in _sent(hass)[before:])
    assert ctrl.dynamic_offset_setback_eids == {TRV}


@pytest.mark.asyncio
async def test_dynamic_offset_preserved_and_applied_during_compressor_hold():
    hass = build_hass()
    states = {TRV: _device(23.0, temperature=19.0), SENSOR: State(SENSOR, "20.0", last_reported=NOW)}
    hass.states.get = states.get
    tracker = TRVOffsetTracker(lambda: 1000.0, lambda: NOW)
    room = make_room(thermostats=[TRV], climate_mode="heat_only")
    room["temperature_sensor"] = SENSOR
    room["devices"][0].update(setpoint_mode="dynamic_offset", setpoint_offset=-1.0)

    def controller():
        return MPCController(hass, room, model_manager=RoomModelManager(), trv_offsets=tracker)

    await controller().async_apply(MODE_HEATING, TargetTemps(heat=21.0, cool=None), current_temp=20.0)
    assert _sent(hass) == [24.0]
    assert tracker.applied(TRV, SENSOR) == TRVOffset(3.0)

    states[TRV] = _device(23.0, temperature=24.0)
    held = controller()
    await held.async_apply(
        MODE_IDLE, TargetTemps(heat=19.0, cool=None), current_temp=21.0, compressor_forced_on={TRV}
    )
    assert held.dynamic_offset_active_eids == {TRV}
    assert tracker.applied(TRV, SENSOR) == TRVOffset(3.0)
    assert _sent(hass)[-1] == 22.0
