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
        setpoint_mode="dynamic_offset", dynamic_power_boost=3.0, setpoint_offset=-1.0, idle_action="target_minus_2"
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
    assert _sent(hass)[-1] == 25.0
    states[TRV] = _device(None, temperature=25.0)
    await heat(1.0)
    assert _sent(hass)[-1] == 20.0
    assert tracker.applied(TRV, SENSOR) == TRVOffset(-1.0, fallback=True)

    await controller.async_apply(MODE_IDLE, targets, current_temp=21.0)
    assert _sent(hass)[-1] == 19.0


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


@pytest.mark.parametrize(
    ("heat_target", "apply_kwargs", "expected"),
    [
        (21.0, {}, 19.0),
        (21.2, {}, 19.0),
        (6.0, {}, 5.0),
        (21.0, {"force_off": True}, None),
        (21.0, {"window_paused": True}, None),
        (21.0, {"compressor_forced_off": {TRV}}, None),
        (21.0, {"current_temp": None}, None),
        (None, {}, None),
    ],
)
@pytest.mark.asyncio
async def test_target_minus_two_idle_action(heat_target, apply_kwargs, expected):
    from custom_components.roommind.control.mpc_controller import clear_command_cache

    clear_command_cache()
    hass = build_hass()
    hass.states.get = {TRV: _device(23.0, temperature=22.0)}.get
    room = make_room(thermostats=[TRV], climate_mode="heat_only")
    room["devices"][0].update(setpoint_mode="dynamic_offset", setpoint_offset=3.0, idle_action="target_minus_2")
    controller = MPCController(hass, room, model_manager=RoomModelManager())

    await controller.async_apply(
        MODE_IDLE, TargetTemps(heat=heat_target, cool=None), **{"current_temp": 21.0, **apply_kwargs}
    )

    turned_off = any(
        c.args[1] == "set_hvac_mode" and c.args[2].get("hvac_mode") == "off"
        for c in hass.services.async_call.call_args_list
    )
    if expected is None:
        assert turned_off
        assert 19.0 not in _sent(hass)
    else:
        assert not turned_off
        assert _sent(hass) == [expected]


@pytest.mark.asyncio
async def test_target_minus_two_preserves_cooling_side_of_range():
    hass = build_hass()
    trv = _device(21.0)
    attrs = {**trv.attributes, "target_temp_low": 21.0, "target_temp_high": 25.0}
    del attrs["temperature"]
    hass.states.get = {TRV: State(TRV, "heat", attrs)}.get
    room = make_room(thermostats=[TRV], climate_mode="heat_only")
    room["devices"][0]["idle_action"] = "target_minus_2"
    controller = MPCController(hass, room, model_manager=RoomModelManager())

    await controller.async_apply(MODE_IDLE, TargetTemps(heat=21.0, cool=None), current_temp=21.0)

    assert [c.args[1:3] for c in hass.services.async_call.call_args_list] == [
        ("set_temperature", {"entity_id": TRV, "target_temp_low": 19.0, "target_temp_high": 25.0})
    ]


@pytest.mark.asyncio
async def test_target_minus_two_clamps_to_device_minimum():
    hass = build_hass()
    trv = _device(23.0, temperature=22.0)
    hass.states.get = {
        TRV: State(TRV, trv.state, {**trv.attributes, "min_temp": 6.0}),
    }.get
    room = make_room(thermostats=[TRV], climate_mode="heat_only")
    room["devices"][0]["idle_action"] = "target_minus_2"
    controller = MPCController(hass, room, model_manager=RoomModelManager())

    await controller.async_apply(MODE_IDLE, TargetTemps(heat=7.0, cool=None), current_temp=7.0)

    assert _sent(hass) == [6.0]
