"""Physical relations and balances of the modelled system.

The energy balances themselves, the constants they are written in, and the
heat flows that enter them - separated from how the parameters in them are
identified (features/) and from how they are numerically integrated
(domain/dynamics.py). Everything here is a statement about the physics, so it
is equally available to the identifiers that fit these models, to the filter
that estimates their states and to the planner that acts on them.
"""

import numpy as np
from scipy.special import expit, ndtr, ndtri

from domain.models import (
    TANK_SENSOR_RESOLUTION_K,
    BoilerThermalModel,
    BuildingThermalModel,
    DewPointModel,
    FloorCircuitModel,
)

# Physical constants (water), not fit parameters.
RHO_WATER_KG_PER_L = 1.0
CP_WATER_J_PER_KG_K = 4186.0


def water_j_per_k(volume_l):
    """The heat capacity of volume_l litres of water (J/K). Scalars or
    arrays."""

    return RHO_WATER_KG_PER_L * volume_l * CP_WATER_J_PER_KG_K


def water_w_per_k(flow_lpm):
    """The heat water flowing at flow_lpm (L/min) carries per K (W/K):
    m_dot c_p. Scalars or arrays."""

    return flow_lpm / 60.0 * RHO_WATER_KG_PER_L * CP_WATER_J_PER_KG_K


# The climate the mains water follows (deg C): KNMI's 1991-2020 normals for De
# Bilt, the annual mean and the mean of the coldest (January) and warmest (July)
# months - the Netherlands' reference station, and within a degree of this
# installation's region. See mains_water_temperature_c.
CLIMATE_ANNUAL_MEAN_C = 10.5
CLIMATE_COLDEST_MONTH_C = 3.6
CLIMATE_WARMEST_MONTH_C = 18.2

# The temperature hot water is used at (deg C): EN 16147 rates a tank's hot
# water as V40, its volume mixed with mains water to 40 degC, a shower's
# temperature. Mixed from a tank above it, a draw takes the heat that lifts its
# whole volume from the mains to this, whatever the tank's own temperature.
MIXED_TAP_WATER_C = 40.0

# Physical constants of indoor air at room conditions, not fit parameters.
RHO_AIR_KG_PER_M3 = 1.2
CP_AIR_J_PER_KG_K = 1005.0

# Sensible heat released by one adult at rest / light activity (ASHRAE
# Fundamentals, Handbook chapter on internal heat gain). Only the sensible part
# enters a temperature balance; the ~45 W latent part adds moisture, which does
# not affect this ODE - stated here as an explicit modelling assumption rather
# than silently dropped.
Q_PERSON_SENSIBLE_W = 75.0

# The surface resistance on either side of a floor with the heat flowing down
# (m2K/W, NEN-EN-ISO 6946): above it in the room, below it in the crawl space.
FLOOR_SURFACE_RESISTANCE_M2K_PER_W = 0.17

# Share of the sun through open glazing that the floor absorbs (the PVC on the
# screed); the rest is taken up by the furnishings and walls' light surfaces,
# which pass it to the air within minutes. An assumption, not a fit: freed, the
# share is not identified (0.36-0.91 over the folds, Jun-Nov 2026). Fixed,
# 0.5 and 0.65 score alike and 0.8 worse in summer; at 0.65 the held-out error,
# living room plus the rest, fell 2-5% against all the sun in the rooms' heavy
# nodes, the living room's 4 h into a floor run 7-19%.
SUN_ON_FLOOR_SHARE = 0.65

# Share of a floor's surface exchange with its room that is convection, with
# the room's air; the rest is radiation, with its walls and furnishings. EN
# 1264's heated floor gives off 10.8 W/m2K in all, some 5.5 of it by
# radiation: about half each. Taken the same for a cooled floor (assumption:
# convection under a cold floor is weaker). Only where the air is a node of
# its own (see BuildingThermalModel.ua_living_air_w_per_k). Real data, seven
# walk-forward folds Aug-Nov 2026 against all of it to the room's walls: the
# living room with the floor active 4% better (each of the six folds with
# runs), 4 h into a heating run -0.11 K off against -0.15 K, the thermostat's
# floor share and the surface conductance off their bounds; the living room
# overall 0.6% better, the rest 0.6% worse. A wall thermostat sits in that
# rising air: it warmed 1.5 times as fast in a run as a sensor on a cabinet.
FLOOR_CONVECTIVE_SHARE = 0.5


def tank_state_space(
    volume_l: float,
    ua_top_w_per_k: float,
    ua_bottom_w_per_k: float,
    ua_mix_w_per_k: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Continuous state-space matrices for dx/dt = A x + B u.

    x = [T_top, T_bottom], u = [T_ambient, Q_in]. Equal top/bottom volume split is the
    simplest unbiased assumption available: there is no sensor for the thermocline
    position, so both nodes share one capacity C_node.
    """

    c_node = water_j_per_k(volume_l / 2.0)

    a = (
        np.array(
            [
                [-(ua_mix_w_per_k + ua_top_w_per_k), ua_mix_w_per_k],
                [ua_mix_w_per_k, -(ua_mix_w_per_k + ua_bottom_w_per_k)],
            ]
        )
        / c_node
    )

    b = (
        np.array(
            [
                [ua_top_w_per_k, 0.0],
                [ua_bottom_w_per_k, 1.0],
            ]
        )
        / c_node
    )

    return a, b


# How long the tank sensors' difference is averaged before it is held (s): at
# rest each sensor flips between neighbouring steps (TANK_SENSOR_RESOLUTION_K)
# every 16 s or so, and held from minute means a single flip stayed in the
# layer for good (real data, 31 Oct 2026: a 16 s flip of the bottom sensor to
# 45.5 degC held 0.33 K more, read as 0.72 kWh drawn). Averaged over ten
# minutes, the difference did not grow at rest without draws (90 days to 31
# Oct 2026, 79 rests: median -0.03 K/h), so what it holds is the draws'; a
# draw's layer shows in full ten minutes on.
TANK_SPREAD_WINDOW_S = 600.0


def tank_stratification_k(top_c, bottom_c, mixing, seconds=None) -> np.ndarray:
    """The stratification the cold layer below the tank's sensors is read from
    (K, see BoilerThermalModel.mixed_temperature): the top sensor less the
    bottom one, averaged over TANK_SPREAD_WINDOW_S up to each reading where
    their times are given (`seconds`, s, rising), held at its largest since
    the tank was last mixed. Arrays in time order; mixing where the tank
    heats.

    Tapping fills that layer from the bottom and only mixing empties it, so at
    rest it does not shrink - whereas the sensors' difference does, whenever
    the top steps down a sensor step (TANK_SENSOR_RESOLUTION_K) on standing
    loss. Read from the difference itself, a tank at rest warmed 1.2 K the
    moment its top stepped from 46.5 to 46.0 degC over a 45.5 degC bottom, and
    cooled 1.7 K again on the bottom's next step (real data, 30 September
    2026). While the tank heats, the difference as it is: what a run leaves is
    where the layer starts from after it. Before the first mixing the readings
    show, held from the first reading: the layer before them is not known.
    Missing readings hold what was held.
    """

    spread = np.asarray(top_c, dtype=float) - np.asarray(bottom_c, dtype=float)
    mixing = np.asarray(mixing, dtype=bool)

    if seconds is not None:
        seconds = np.asarray(seconds, dtype=float)
        first = np.searchsorted(seconds, seconds - TANK_SPREAD_WINDOW_S, side="right")
        # From the tank's last mixing on only: a run heats it from the bottom,
        # and the difference it leaves behind is none of a layer's.
        mixed = np.maximum.accumulate(np.where(mixing, np.arange(len(mixing)), -1))
        first = np.maximum(first, mixed + 1)
        first = np.where(mixing, np.arange(len(mixing)), first)
        read = ~np.isnan(spread)
        total = np.r_[0.0, np.cumsum(np.where(read, spread, 0.0))]
        count = np.r_[0, np.cumsum(read)]
        last = np.arange(1, len(spread) + 1)
        n = count[last] - count[first]
        spread = np.divide(
            total[last] - total[first],
            n,
            out=np.full(len(spread), np.nan),
            where=n > 0,
        )

    held = spread.copy()

    for i in range(1, len(held)):
        if not (mixing[i] or mixing[i - 1]):
            held[i] = np.fmax(held[i - 1], spread[i])

    return held


def tank_sensor_temperatures(
    model: BoilerThermalModel, hot_c, mixed_c, mains_c, width_l=None
) -> tuple[np.ndarray, np.ndarray]:
    """(top, bottom) the tank's sensors read (deg C) with its heat at mixed_c:
    water at hot_c above the mains water (mains_c) that draws let in at the
    bottom, as much of it as the heat drawn says - the mixed temperature is
    the volumes' mean - and the two apart over a front (thermocline)
    model.thermocline_width_l thick, the water mixed there as it came in. A
    sensor reads the water at its height: the volume below it
    (model.top/bottom_sensor_volume_l). A run stirs the tank to one
    temperature, which is hot_c = mixed_c here. width_l is the front's
    thickness where it is known otherwise (see tank_front), else the
    model's.

    Between runs the sensors stay where the run left them until the front
    reaches them: over 116 rests after runs (Jun-Oct 2026) the bottom first
    fell with 40-60 % of the tank's heat drawn, the top with 60-80 %. Read
    off the plan's tank this way, the sensors came out 0.9 K off on rests
    the fit had not seen, against 5.7 (top) and 2.3 K (bottom) for the mixed
    temperature itself. Scalars or arrays."""

    hot = np.asarray(hot_c, dtype=float)
    span = hot - mains_c
    cold_l = model.volume_l * np.clip(
        np.divide(hot - mixed_c, span, out=np.zeros_like(span), where=span > 0),
        0.0,
        1.0,
    )

    width = model.thermocline_width_l if width_l is None else width_l

    def at(volume_below_l):
        return mains_c + span * ndtr((volume_below_l - cold_l) / width)

    return at(model.top_sensor_volume_l), at(model.bottom_sensor_volume_l)


def tank_front(
    model: BoilerThermalModel,
    hot_c: float,
    top_c: float,
    bottom_c: float,
    mains_c: float,
) -> tuple[float, float] | None:
    """(mixed_c, width_l): the tank's mean temperature (deg C) and its
    front's thickness (L) that put both sensors where they read, its hot
    water at hot_c above the mains water (see tank_sensor_temperatures) -
    two readings, two unknowns. A draw thickens or sharpens the front, as
    it mixes at the inlet, which one thickness for every rest cannot follow
    (real data, 30 Oct 2026 after a shower: 42.5/27.0 degC read, the
    thickness fitted over all rests put the top at 39.4). None where both
    sensors are not inside the front - one in the hot water or the cold
    reads where it lies no more than that it is past it - and without the
    sensors' heights identified."""

    span = hot_c - mains_c
    top_l, bottom_l = model.top_sensor_volume_l, model.bottom_sensor_volume_l

    if span <= 0.0 or top_l is None or bottom_l is None:
        return None

    shares = (np.array([top_c, bottom_c]) - mains_c) / span

    # A share a sensor step from either end tells nothing of the front.
    margin = TANK_SENSOR_RESOLUTION_K / span

    if np.any(shares <= margin) or np.any(shares >= 1.0 - margin):
        return None

    top_z, bottom_z = ndtri(shares)

    if top_z <= bottom_z:
        return None

    width_l = (top_l - bottom_l) / (top_z - bottom_z)
    cold_l = top_l - top_z * width_l

    return hot_c - span * float(np.clip(cold_l / model.volume_l, 0.0, 1.0)), width_l


# A start dead time was tried for this planning model and rejected: no heat into
# the tank for a run's first 15 minutes, since real runs show the supply water
# 7-11 degC colder than the tank for ~10 minutes (the loop between heat pump and
# boiler cools down between runs, so heat first flows out of the tank). Scored
# per real run with BoilerThermalIdentifier._planner_run_errors() (72 runs over
# 90 days), it cut the error after the first 15-minute step from ~7.0 K to
# ~2.3 K - but with a heat input the heat pump actually delivers (4.8-6.2 kW)
# every run ended 4-6 K too cold, and matching run ends needed ~7.6 kW, more
# than measured calorimetric output: a fit factor, not physical heat input -
# mid-run the sensors read the tank being stirred from the bottom, where the
# plate exchanger's heat enters, not its mean. Capturing both the start dip and the
# run total needs more than the two-sensor average of a stratified tank.
def lumped_tank_state_space(
    volume_l: float,
    ua_total_w_per_k: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Continuous state-space for a single lumped tank node: dT/dt = A T + B u,
    u = [T_ambient, Q_in_effective, Q_tap_forecast].

    Used only for MPC planning (and validating that planning model), not for
    the calibrated two-node identification model. Mixing during active heating
    was found to saturate at the sampling-resolution ceiling (UA_mix_active
    pinned at its bound), meaning the tank is practically fully mixed within
    one MPC step - so a single node using the well-identified UA_top+UA_bottom
    sum is a defensible simplification. It also keeps these dynamics linear in
    the binary boiler_on decision: the full two-node model would need a
    disjunctive/big-M reformulation to let UA_mix switch with boiler_on, for
    precision in the individual UA_top/UA_bottom split that isn't there anyway.

    Q_tap_forecast is an additional heat-sink term (cold mains water entering,
    warm water drawn out) - the third B column carries a negative coefficient
    since, unlike Q_in, it removes energy from the tank: C dT/dt = Q_in -
    UA*(T-T_ambient) - Q_tap.
    """

    c_total = water_j_per_k(volume_l)

    a = np.array([[-ua_total_w_per_k / c_total]])
    b = np.array([[ua_total_w_per_k / c_total, 1.0 / c_total, -1.0 / c_total]])

    return a, b


def night_share(local_hour, start_hour: float, end_hour: float, spread_h: float):
    """Share (0-1) of nights a household's habit of the night - asleep, the
    windows open - is under way at a local hour of the day (0-24): begun
    around start_hour in the evening (one past midnight counted on past 24)
    and over around end_hour in the morning, each night within spread_h (h)
    of them. Counted on from noon, so a night is one stretch across
    midnight."""

    hour = np.asarray(local_hour, dtype=float)
    hour = np.where(hour < 12.0, hour + 24.0, hour)

    return expit((hour - start_hour) / spread_h) * expit(
        (end_hour + 24.0 - hour) / spread_h
    )


def envelope_conductance_w_per_k(
    model: BuildingThermalModel, day_outdoor_c, local_hour, wind_m_per_s=0.0
):
    """The envelope's conductance (W/K) at a local hour of the day (0-24), on
    a day whose mean outdoor temperature (deg C, over the last 24 hours) is
    day_outdoor_c: the conductance with the windows shut, plus the open
    windows' on the share of nights they are open, while they are (see
    BuildingThermalModel.ua_window_w_per_k). Both shares are logistic: in the
    day - none on cold days, every night on hot ones, the occupants opening
    them to cool the house down - and in the hour, around the household's
    own times of opening and closing them. Their other airing, irregular (a
    bedroom window on an autumn night), is the rooms' heat habit's (see
    BuildingThermalIdentifier.room_heat_habit). And the wind's through a
    window left ajar overnight, whatever the day, at wind_m_per_s (m/s) in
    the same hours (see BuildingThermalModel.ua_wind_w_per_k_per_m_s)."""

    nights = expit(
        (np.asarray(day_outdoor_c, dtype=float) - model.window_half_day_c)
        / model.window_spread_k
    )
    open_now = night_share(
        local_hour,
        model.window_open_hour,
        model.window_close_hour,
        model.window_hour_spread_h,
    )

    return (
        model.ua_envelope_w_per_k
        + model.ua_window_w_per_k * nights * open_now
        + model.ua_wind_w_per_k_per_m_s
        * np.asarray(wind_m_per_s, dtype=float)
        * open_now
    )


def zone_state_space(
    model: BuildingThermalModel,
    ua_envelope_w_per_k: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Continuous state-space of the zone for dx/dt = A x + B u - what the
    Kalman filter, a rollout and the MPC all drive (see BuildingThermalModel).

    x = [T_living, T_rest, T_slab_living, T_slab_rest] and, where the floor
    has a screed, [T_screed_living, T_screed_rest] after them - the screed's
    upper halves, where it has two (see
    BuildingThermalModel.screed_layer_w_per_k), and its lower halves, the
    pipes', [T_pipes_living, T_pipes_rest] after them; and the living room's
    air, where it has a node of its own (see
    BuildingThermalModel.ua_living_air_w_per_k), last;
    u = [T_outdoor, Q_internal, Q_living, Q_rest, Q_floor, Q_floor_moved,
    Q_living_air, Q_sun_living, Q_sun_rest, T_ground].

    Q_internal and Q_floor are the dwelling's, divided by floor area; Q_living
    and Q_rest land in that room alone: the sun its glazing lets through behind
    lowered shutters, which warm and pass it on from the window, and the
    occupants' heat that is there beyond its floor area's share (asleep, in the
    bedrooms; awake, with what they switch on, in the living room).
    Q_sun_living and Q_sun_rest are the sun through each floor's open glazing:
    SUN_ON_FLOOR_SHARE of it falls on its floor's surface, the rest on lighter
    surfaces that pass it to the air - the living room's air node, where it
    has one, else the room. The floor's heat enters each floor's screed - its pipes'
    half where it has two, which passes it up to the half its room sees and
    down to the concrete - or without one its slab, the surface its room
    sees. Q_floor_moved is
    the floor's heat that lands under the living room beyond its area share,
    out of the rest's: where rooms have closed their loops, the water heats
    only the floors still open (see floor_heat_moved_w) - zero with every loop
    open. The rest's slab exchanges with the living room below it too,
    through its ceiling; the living room's slab with the ground below it,
    through the ground floor's insulation (see
    BuildingThermalModel.ua_ground_w_per_k). Q_living_air is the heat of the
    occupants awake in the living room: it warms the air around them first,
    the thermostat's, which passes it on to the room - or without an air node
    the room itself.
    With that node the living room's floor surface exchanges with it too, by
    FLOOR_CONVECTIVE_SHARE of its conductance, and with the room by the rest.

    The envelope at ua_envelope_w_per_k where given - its conductance that
    day (see envelope_conductance_w_per_k) - else at the model's own.
    """

    if ua_envelope_w_per_k is None:
        ua_envelope_w_per_k = model.ua_envelope_w_per_k

    share = model.living_area_fraction
    shares = np.array([share, 1.0 - share])
    c = zone_heat_capacities(model)

    ua_surface = model.ua_air_mass_w_per_k * shares
    ua_down = model.screed_to_slab_w_per_k * shares
    ua_env = ua_envelope_w_per_k * np.array(
        [model.living_envelope_fraction, 1.0 - model.living_envelope_fraction]
    )
    ua_rooms = model.ua_rooms_w_per_k
    screed = bool(model.screed_capacity_j_per_k)
    layer = model.screed_layer_w_per_k * shares if screed else np.zeros(2)
    layered = bool(layer[0])
    size = zone_size(model)

    a = np.zeros((size, size))
    b = np.zeros((size, 10))

    for room, other in ((0, 1), (1, 0)):
        slab = room + 2
        top = room + 4 if screed else slab
        # Where the water's heat enters and the concrete takes it on.
        pipes = room + 6 if layered else top
        c_room, c_slab, c_top, c_pipes = c[room], c[slab], c[top], c[pipes]

        a[room, room] = -(ua_env[room] + ua_rooms + ua_surface[room]) / c_room
        a[room, other] = ua_rooms / c_room
        a[room, top] = ua_surface[room] / c_room
        a[top, room] = ua_surface[room] / c_top
        a[top, top] = -ua_surface[room] / c_top

        b[room, 0] = ua_env[room] / c_room
        b[room, 1] = shares[room] / c_room
        b[room, 2 + room] = 1.0 / c_room
        b[pipes, 4] = shares[room] / c_pipes
        b[pipes, 5] = (1.0 if room == 0 else -1.0) / c_pipes
        b[top, 7 + room] = SUN_ON_FLOOR_SHARE / c_top

        if layered:
            a[top, top] -= layer[room] / c_top
            a[top, pipes] = layer[room] / c_top
            a[pipes, top] = layer[room] / c_pipes
            a[pipes, pipes] = -layer[room] / c_pipes

        if screed:
            a[pipes, pipes] -= ua_down[room] / c_pipes
            a[pipes, slab] = ua_down[room] / c_pipes
            a[slab, pipes] = ua_down[room] / c_slab
            a[slab, slab] = -ua_down[room] / c_slab

    ground = model.ua_ground_w_per_k
    a[2, 2] -= ground / c[2]
    b[2, 9] = ground / c[2]

    ceiling = model.ua_ceiling_w_per_k
    a[0, 0] -= ceiling / c[0]
    a[0, 3] += ceiling / c[0]
    a[3, 3] -= ceiling / c[3]
    a[3, 0] += ceiling / c[3]

    air = zone_living_air(model)
    b[1, 8] = (1.0 - SUN_ON_FLOOR_SHARE) / c[1]

    if air is None:
        b[0, 6] = 1.0 / c[0]
        b[0, 7] = (1.0 - SUN_ON_FLOOR_SHARE) / c[0]
    else:
        ua_air = model.ua_living_air_w_per_k
        a[0, 0] -= ua_air / c[0]
        a[0, air] = ua_air / c[0]
        a[air, 0] = ua_air / c[air]
        a[air, air] = -ua_air / c[air]
        # The floor's convective share warms that air, not the walls.
        top = _surfaces(model)[0]
        ua_convective = FLOOR_CONVECTIVE_SHARE * ua_surface[0]
        a[0, 0] += ua_convective / c[0]
        a[0, top] -= ua_convective / c[0]
        a[top, 0] -= ua_convective / c[top]
        a[air, air] -= ua_convective / c[air]
        a[air, top] = ua_convective / c[air]
        a[top, air] = ua_convective / c[top]
        b[air, 6] = 1.0 / c[air]
        b[air, 7] = (1.0 - SUN_ON_FLOOR_SHARE) / c[air]

    return a, b


def zone_heat_capacities(model: BuildingThermalModel) -> np.ndarray:
    """Each of the zone's states' heat capacity (J/K, see zone_state_space):
    the rooms, the slabs less their screeds, the screeds - in halves where
    they have two - and the living room's air where it is a node of its
    own."""

    share = model.living_area_fraction
    shares = np.array([share, 1.0 - share])
    c_screed = model.screed_capacity_j_per_k * shares
    c_slab = model.c_mass_j_per_k * shares - c_screed

    if np.any(c_slab <= 0.0):
        raise ValueError("The screed holds more heat than the slabs it lies on.")

    parts = [model.c_air_j_per_k * shares, c_slab]
    layers = zone_layers(model)

    if layers == 6:
        parts.append(c_screed)
    elif layers == 8:
        parts += [0.5 * c_screed, 0.5 * c_screed]

    if zone_living_air(model) is not None:
        parts.append([model.c_living_air_j_per_k])

    return np.concatenate(parts)


def zone_heat_shortfall_j(
    model: BuildingThermalModel, state, target_c: float, living_fraction: float
) -> float:
    """The heat (J) the floor must deliver to bring the thermostat's room's
    parts - its air, slab and screed - from `state` to target_c, through
    loops with living_fraction of their water under it (see
    floor_living_fraction): their shortfall over the share of the heat that
    reaches them, the rest landing under the other rooms whose loops are
    open. Zero where they are there already, and where its own loops are
    closed: no run's floor heat reaches it then."""

    if living_fraction <= 0.0:
        return 0.0

    capacities = zone_heat_capacities(model)
    # The states alternate the living room's and the rest's (see
    # zone_state_space).
    living = np.arange(len(capacities)) % 2 == 0
    short = float(capacities[living] @ (target_c - np.asarray(state)[living]))

    return max(short, 0.0) / living_fraction


def zone_size(model: BuildingThermalModel) -> int:
    """How many states the zone has (see zone_state_space)."""

    return zone_layers(model) + (zone_living_air(model) is not None)


def zone_layers(model: BuildingThermalModel) -> int:
    """How many of the zone's states are its rooms and floors' layers, the
    living room's air left out (see zone_state_space)."""

    if not model.screed_capacity_j_per_k:
        return 4

    return 8 if model.screed_layer_w_per_k else 6


def zone_living_air(model: BuildingThermalModel) -> int | None:
    """The living room's air's state, the last, where it is a node of its
    own (see BuildingThermalModel.ua_living_air_w_per_k)."""

    return zone_layers(model) if model.ua_living_air_w_per_k else None


def _surfaces(model: BuildingThermalModel) -> tuple[int, int]:
    """Each floor's top layer, the surface its room sees."""

    return ZONE_SCREED_STATES if model.screed_capacity_j_per_k else ZONE_SLAB_STATES


def zone_observations(model: BuildingThermalModel) -> np.ndarray:
    """What the zone's thermometers read of its state, one row each: the
    living room's thermostat and the rest of the house's sensors averaged by
    floor area.

    Each reads its room's air: a share following the floor's surface (an
    operative reading) was redundant over a year's fit (Nov 2026: equal
    out-of-sample error held at 0, no parameter at a bound). A measurement
    equation, not a heat balance: it moves no energy.
    """

    rows = np.zeros((2, zone_size(model)))
    rows[0, 0] = rows[1, 1] = 1.0

    # The thermostat sits in the living room's air, not in its walls.
    air = zone_living_air(model)

    if air is not None:
        rows[0, air], rows[0, 0] = rows[0, 0], 0.0

    return rows


def zone_observation(model: BuildingThermalModel) -> np.ndarray:
    """Row vector h with T = h x: what the thermostat reads, the temperature
    comfort is set in and judged on."""

    return zone_observations(model)[0]


def zone_slab(model: BuildingThermalModel) -> np.ndarray:
    """Row vector of the slabs' mean temperature, by floor area: the
    building's thermal mass."""

    share = model.living_area_fraction
    row = np.zeros(zone_size(model))
    row[list(ZONE_SLAB_STATES)] = [share, 1.0 - share]

    return row


def zone_floor(
    model: BuildingThermalModel, living_fraction: float | None = None
) -> np.ndarray:
    """Row vector of the temperature the floor circuit delivers its heat
    against, the one water running through both floors: their screeds' mean
    - the pipes' halves where they have two - by the share of the water under
    each (see floor_living_fraction; by floor area, every loop open, without
    one), or without screeds their slabs'."""

    share = model.living_area_fraction if living_fraction is None else living_fraction
    row = np.zeros(zone_size(model))
    pipes = ZONE_PIPE_STATES if zone_layers(model) == 8 else _surfaces(model)
    row[list(pipes)] = [share, 1.0 - share]

    return row


def floor_living_fraction(open_living, open_rest, living_area_fraction: float):
    """The share of the floor circuit's water - its heat, and the screed it
    sees - that runs under the living room: by open loop area, taking every
    loop to take as much per m2. open_living and open_rest are each floor's
    open loop area as a share of the zone's floor area: (living_area_fraction,
    1 - it) with every loop open. With none open nothing flows, and floor
    area keeps it defined - as where none was measured (NaN)."""

    open_living = np.asarray(open_living, dtype=float)
    open_total = open_living + np.asarray(open_rest, dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(
            open_total > 0.0, open_living / open_total, living_area_fraction
        )


def floor_heat_moved_w(floor_w, living_fraction, living_area_fraction: float):
    """The floor's heat under the living room beyond its floor-area share
    (W), out of the rest's: zone_state_space's Q_floor_moved. Zero with
    every loop open."""

    return floor_w * (living_fraction - living_area_fraction)


# The zone's slab and screed states (see zone_state_space): each must stay
# above the dew point while cooling - a screed is the floor's surface, the
# rest's slab the living room's ceiling.
ZONE_SLAB_STATES = (2, 3)
ZONE_SCREED_STATES = (4, 5)
# The screed's lower halves, the pipes', where it has two.
ZONE_PIPE_STATES = (6, 7)


def floor_heat_w(
    flow_lpm: np.ndarray,
    supply_temperature_c: np.ndarray,
    return_temperature_c: np.ndarray,
) -> np.ndarray:
    """Calorimetric heat delivered to the floor circuit: Q = m_dot * cp * dT.

    Signed by construction: during heating the supply is warmer than the return
    and Q is positive, during cooling it is colder and Q is negative. That is
    precisely why one model covers both modes - no mode flag enters here.
    """

    return water_w_per_k(flow_lpm) * (supply_temperature_c - return_temperature_c)


def floor_loops_conductance_w_per_k(pipe_ua_w_per_k, open_fraction, flow_lpm):
    """From the supply water to the floor (W/K), the water cooling through
    the loops included: Q = G (supply - floor). The loops taken as one heat
    exchanger against one floor temperature (effectiveness-NTU, see
    floor_pipe_conductance_w_per_k), G = m_dot c_p (1 - exp(-open UA /
    (m_dot c_p))): the pipes' UA, every loop open, by the open share of the
    floor area, and the flow through those open. Closing loops leaves the
    pump's flow to fewer of them, so each cools its water less (26 Oct 2026:
    18.0 to 16.0 L/min with 57% of the floor open). No flow, none.
    """

    capacity_w_per_k = water_w_per_k(np.asarray(flow_lpm, dtype=float))

    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(
            capacity_w_per_k > 0.0,
            capacity_w_per_k
            * (1.0 - np.exp(-open_fraction * pipe_ua_w_per_k / capacity_w_per_k)),
            0.0,
        )


def floor_circuit_conductance_w_per_k(
    model: FloorCircuitModel, open_fraction=1.0, flow_lpm=None
):
    """The floor circuit's conductance (see floor_loops_conductance_w_per_k):
    at the flow its runs ran at without one. A model from before its pipes'
    UA was identified scales its conductance by the open share alone."""

    if not model.pipe_ua_w_per_k:
        return model.conductance_w_per_k * open_fraction

    return floor_loops_conductance_w_per_k(
        model.pipe_ua_w_per_k,
        open_fraction,
        model.flow_lpm if flow_lpm is None else flow_lpm,
    )


def floor_pipe_conductance_w_per_k(
    flow_lpm: np.ndarray,
    supply_temperature_c: np.ndarray,
    return_temperature_c: np.ndarray,
    mass_temperature_c: np.ndarray,
) -> np.ndarray:
    """The conductance from the water to the mass that a run's temperatures
    imply (W/K), the loop taken as a heat exchanger against one temperature:
    return = mass + (supply - mass) * exp(-UA / (m_dot * cp)) (effectiveness-
    NTU). Either sign of heat. NaN where the return does not lie between the
    supply and the mass, which no conductance explains.
    """

    capacity_w_per_k = water_w_per_k(flow_lpm)
    remaining = (return_temperature_c - mass_temperature_c) / (
        supply_temperature_c - mass_temperature_c
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(
            (remaining > 0.0) & (remaining < 1.0),
            -capacity_w_per_k * np.log(remaining),
            np.nan,
        )


def solar_gain_w(
    a_eff_m2: float,
    shutter_open_fraction: np.ndarray,
    facade_irradiance: np.ndarray,
) -> np.ndarray:
    """Q_sol = A_eff * f_shutter * I_facade.

    A roller shutter covers the glass from the top down, so the *unobstructed
    glass area* scales linearly with its open position - the linearity is
    geometric, not an assumed response curve. A fully closed shutter is taken as
    fully opaque; real slat gaps transmit a few percent, which would show up as
    an underprediction on sunny days with the shutter shut, and only then is
    there evidence for a residual-transmittance parameter.
    """

    return a_eff_m2 * shutter_open_fraction * facade_irradiance


def extension_shaded_fraction(
    sun_from_normal_deg: np.ndarray,
    east_depth_ratio: float,
    west_depth_ratio: float,
) -> np.ndarray:
    """Share of a glazing's width in the shadow of the side walls of the
    neighbours' extensions on either side of it, for the direct sun only.

    A wall perpendicular to the facade at the glazing's edge, at least as
    tall as the glazing (a single-storey extension beside ground-floor glass),
    casts a shadow depth * tan(gamma) wide across it, gamma the sun's
    horizontal angle from the facade's normal (positive towards the west):
    the east wall shades in the morning, the west wall in the afternoon. The
    sky the walls hide takes a fixed share of the diffuse light, which the
    effective aperture already absorbs.
    """

    gamma = np.radians(np.asarray(sun_from_normal_deg, dtype=float))
    ratio = np.where(gamma > 0.0, west_depth_ratio, east_depth_ratio)
    # From 90 degrees the sun is behind the facade, which has no direct sun
    # left to shade.
    shadow = np.where(np.abs(gamma) < np.pi / 2.0, ratio * np.tan(np.abs(gamma)), 1.0)

    return np.clip(shadow, 0.0, 1.0)


# How sharply the obstructions' edge takes the beam off the glass (deg of the
# sun's elevation): sharper than the data resolves - the morning sun climbs
# 1.5-3 degrees a quarter hour - and smooth for the fit's gradient.
HORIZON_EDGE_DEG = 1.0


def horizon_visible_fraction(
    sun_elevation_deg: np.ndarray,
    sun_from_normal_deg: np.ndarray,
    horizon_east_deg: float,
    horizon_west_deg: float,
) -> np.ndarray:
    """Share of the direct sun that clears the obstructions in front of a
    ground-floor glazing - the houses or trees across the street - which hide
    the sky up to horizon_east_deg above the horizon with the sun east of the
    facade's normal, the morning, and up to horizon_west_deg west of it (see
    BuildingThermalModel.horizon_east_deg). The diffuse sky they hide is a
    fixed share, which the effective aperture already absorbs."""

    horizon = np.where(
        np.asarray(sun_from_normal_deg, dtype=float) < 0.0,
        horizon_east_deg,
        horizon_west_deg,
    )

    return expit(
        (np.asarray(sun_elevation_deg, dtype=float) - horizon) / HORIZON_EDGE_DEG
    )


def internal_gain_w(
    baseload_w: np.ndarray,
    internal_gain_fraction: float,
    occupants: np.ndarray,
    standby_w: float = 0.0,
) -> np.ndarray:
    """Q_int = min(P, P_standby) + f_indoor * max(P - P_standby, 0)
    + n_occupants * Q_PERSON_SENSIBLE_W.

    Household electricity ends up as heat, so the measured baseload power is a
    direct measurement of appliance and lighting gain rather than something to
    fit. The standby that runs day and night (the fridge, the network) stays in
    the dwelling whole; of what is switched on above it only a share does -
    the cooker's heat partly goes up the hood, the washing machine's and the
    dishwasher's down the drain - and that share is identified. A standby of 0
    takes the whole baseload at the share, as a model saved before it.
    """

    baseload_w = np.asarray(baseload_w, dtype=float)

    return (
        np.minimum(baseload_w, standby_w)
        + internal_gain_fraction * np.clip(baseload_w - standby_w, 0.0, None)
        + occupants * Q_PERSON_SENSIBLE_W
    )


# Magnus over water (Sonntag's coefficients), in both directions: the relation
# the Xiaomi sensors report their dew point by (their dew point is this formula
# on their own temperature and humidity to within 0.05 K on real data), so an
# indoor sensor's dew point and one computed from Open-Meteo's humidity are the
# same quantity.
MAGNUS_A = 17.62
MAGNUS_B_C = 243.12
MAGNUS_E0_PA = 611.2


def vapour_pressure_pa(dew_point_c):
    """The partial pressure of water vapour in air with this dew point (Pa):
    the saturation pressure there. Scalars or arrays."""

    return MAGNUS_E0_PA * np.exp(MAGNUS_A * dew_point_c / (MAGNUS_B_C + dew_point_c))


def dew_point_c(vapour_pressure_pa):
    """The dew point of air holding water vapour at this pressure (deg C)."""

    g = np.log(vapour_pressure_pa / MAGNUS_E0_PA)

    return MAGNUS_B_C * g / (MAGNUS_A - g)


def dew_point_from_humidity_c(temperature_c, relative_humidity_pct):
    """The dew point of air at this temperature and relative humidity (deg C)."""

    return dew_point_c(vapour_pressure_pa(temperature_c) * relative_humidity_pct / 100)


def indoor_dew_point_c(
    model: DewPointModel,
    dew_point_now_c,
    outdoor_dew_point_c,
    dt_hours: float,
) -> np.ndarray:
    """The indoor dew point at the start of each step, from the one now and the
    outdoor dew point over each step (steps along the last axis; one run per
    leading index, so many starts can be run at once).

    A moisture balance in vapour pressure, which is what ventilation mixes
    linearly: de/dt = (e_out + delta_e - e) / tau. tau is the ventilation's
    time constant stretched by what walls and furnishings buffer; delta_e is
    the surplus the occupants' own moisture keeps indoors, their production
    over the ventilation. Held constant over each step, so each advances
    exactly: e[k+1] = e[k] + (1 - exp(-dt / tau)) (e_out[k] + delta_e - e[k]).
    """

    weight = 1.0 - np.exp(-dt_hours / model.time_constant_hours)
    outdoor = vapour_pressure_pa(np.asarray(outdoor_dew_point_c, dtype=float))
    e = vapour_pressure_pa(np.asarray(dew_point_now_c, dtype=float))
    pressures = []

    for k in range(outdoor.shape[-1]):
        pressures.append(e)
        e = e + weight * (outdoor[..., k] + model.moisture_surplus_pa - e)

    return dew_point_c(np.stack(pressures, axis=-1))


def ground_floor_conductance_w_per_k(area_m2: float, rc: float | None) -> float:
    """From a ground floor's slab to the ground below it (W/K): its area over
    the floor's thermal resistance and both surface resistances. Zero without
    a floor on the ground."""

    if rc is None:
        return 0.0

    return area_m2 / (rc + 2.0 * FLOOR_SURFACE_RESISTANCE_M2K_PER_W)


def ground_temperature_c(day_of_year):
    """The ground's temperature under the house (deg C): the year's air
    temperature cycle damped and delayed by the ground, as the mains water
    takes it on (see mains_water_temperature_c). Assumed for the crawl space
    under the floor, which is not measured."""

    return np.vectorize(mains_water_temperature_c, otypes=[float])(day_of_year)


def mains_water_temperature_c(day_of_year: int) -> float:
    """The cold mains water a tap draw lets into the tank (deg C) on that day:
    Burch and Christensen's correlation (NREL, 2007; EnergyPlus's
    Site:WaterMainsTemperature), the year's air temperature cycle damped and
    delayed by the ground the mains run through, in its own degrees F. Not
    measured here, and not readable from the tank either: the bottom sensor
    sits above the cold layer and was still falling 2 K a minute when the
    largest draws ended. Below the lowest it read in such draws in every month
    (Aug-Oct 2026: 17.3, 16.7 and 15.5 degC against 17.5, 17.8 and 16.5).
    """

    annual_f = CLIMATE_ANNUAL_MEAN_C * 9.0 / 5.0 + 32.0
    swing_f = (CLIMATE_WARMEST_MONTH_C - CLIMATE_COLDEST_MONTH_C) * 9.0 / 5.0
    ratio = 0.4 + 0.01 * (annual_f - 44.0)
    lag_days = 35.0 - 1.0 * (annual_f - 44.0)
    mains_f = (annual_f + 6.0) + ratio * swing_f / 2.0 * np.sin(
        np.radians(0.986 * (day_of_year - 15.0 - lag_days) - 90.0)
    )

    return float((mains_f - 32.0) * 5.0 / 9.0)
