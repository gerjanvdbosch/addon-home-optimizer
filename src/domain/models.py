"""The models identified from measurements.

Parameters only - every one with a physical meaning and a unit. The balances
they appear in live in domain/physics.py, so a calibrated model can be
evaluated by the planner without dragging in the identification that produced
it.
"""

from dataclasses import dataclass
from typing import ClassVar, Literal

import numpy as np

# The tank sensors report in steps of this (K; every reading on real data lies
# on a 0.5 K grid), and at rest they flip between two neighbouring steps: a
# difference of one step is no stratification the sensors can show.
TANK_SENSOR_RESOLUTION_K = 0.5
# In the order they are calibrated (see app.bootstrap): space_heating is
# fitted against the building model's estimate of the floor's mass.
IdentificationType = Literal[
    "boiler",
    "cop_dhw",
    "cop_heating",
    "cop_cooling",
    "building",
    "solar",
    "space_heating",
    "space_cooling",
    "dew_point",
    "price_import",
    "price_export",
]


@dataclass
class BoilerThermalModel:
    volume_l: float
    # The tank's heat loss to its surroundings (W/K), at its mixed temperature:
    # one node, as the plan heats it (see
    # BoilerThermalIdentifier._identify_standing_loss).
    ua_w_per_k: float
    # The heat a run puts in, its ramp included (W): measured, the mean over
    # every run. Planning falls back on it where neither the COP model's heat
    # line nor q_in_steady_w is known.
    q_in_nominal_w: float
    # Identified from heating runs where the booster heater took over (see
    # BoilerThermalIdentifier._identify_booster): the highest tank temperature
    # the heat pump reaches on its own, the tank's maximum (where the thermostat
    # cuts the booster out - the setpoint those runs used), and the booster's
    # heat input as the tank takes it up (W). None until such a run has been
    # observed - the optimizer
    # then plans without the booster, and with a default tank maximum (see
    # optimizer.DEFAULT_MAX_TANK_TEMPERATURE_C).
    heat_pump_max_tank_temperature_c: float | None = None
    max_tank_temperature_c: float | None = None
    booster_heat_w: float | None = None
    # The heat pump's electrical draw while the booster runs (W), identified
    # alongside it: the element's heat plus the circulation pump and controls
    # (real data: 2.19 kW drawn, the grid meter 2.23 kW up as it switches on,
    # 1.74-1.87 kW read by the flow sensor uncorrected - see flow_gain). None
    # counts the booster's heat as its draw.
    booster_electrical_w: float | None = None
    # How far the settled tank ends above the SWW setpoint of a heat pump run
    # that stopped by itself on it (K; see
    # BoilerThermalIdentifier._identify_setpoint_overshoot): the heat the run
    # still puts in beyond its setpoint, which planning counts. None until such
    # a run has been observed.
    setpoint_overshoot_k: float | None = None
    # The heat the compressor puts into the tank once it is up to speed (W),
    # and how long it takes to get there after a start (s). Measured
    # calorimetrically rather than fitted to the temperature trajectory (see
    # BoilerThermalIdentifier._identify_heat_input_ramp): a compressor
    # modulates up over the first minutes of a run, so one constant either
    # overstates the start or understates the rest. Planning uses both. None
    # until runs have shown them.
    q_in_steady_w: float | None = None
    q_in_ramp_seconds: float | None = None
    # The water's true flow per L/min the heat pump's flow sensor reads (-):
    # the sensor under-reads, so flow times the supply's rise over the return
    # puts less heat in than the water carries. Every calorimetric heat - the
    # tank's, the floor's, the COP's - is the reading times it (see
    # BoilerThermalIdentifier.prepare and saved_flow_gain). Identified on the
    # tank where all of it heats (see BoilerThermalIdentifier.
    # _identify_flow_gain), and a flow's, not a temperature's: real data,
    # legionella runs Jun-Oct 2026, the same at the compressor's 2.9 K rise
    # (1.12) as at the booster's 1.4 K (1.13), a sensor offset fitted 0.03 K;
    # the grid meter rose 2.23 kW as the 2 kW booster switched on where the
    # reading gave 1.74-1.87 kW; and the supply read 62.5 degC over a 61 degC
    # tank, so no temperature sensor reads low. None reads the flow as it is.
    flow_gain: float | None = None
    # How much hotter the heat pump's supply runs than the tank it charges, at
    # the tank's energy temperature, once past a run's first step (K; see
    # BoilerThermalIdentifier._identify_supply_margin). None until runs with a
    # supply temperature have been observed.
    supply_margin_k: float | None = None
    # The layer the two sensors do not show (see
    # BoilerThermalIdentifier._identify_cold_layer): after tapping, cold water
    # fills the tank from the bottom, so two point sensors in the stratified
    # tank misstate its mean. Its share of the volume, how far its temperature
    # lies above the tank's surroundings (K; an effective temperature: cold
    # water below the sensors, warmer water above where a run's circulation
    # draws, and the loop to the plate exchanger cooled to the surroundings
    # since the last run, which a run stirs in), and
    # the stratification (top minus bottom sensor as tank_stratification_k holds
    # it, beyond one sensor step, K) at which it is full.
    # None until runs have shown it; the sensors' average then stands for the
    # tank.
    cold_layer_fraction: float | None = None
    cold_layer_above_ambient_k: float | None = None
    cold_layer_spread_k: float | None = None
    # How much warmer than the top sensor the layer can be (K): the water above
    # it, which a draw passes out through the outlet last and the sensor no
    # longer shows. None caps the layer at the top sensor.
    cold_layer_above_top_k: float | None = None
    # Where the sensors sit, as the water volume below each (l), and how
    # thick the front between the hot water and the mains water draws let in
    # is (l): what turns the tank's heat into what its sensors read (see
    # physics.tank_sensor_temperatures; BoilerThermalIdentifier.
    # _identify_thermocline). None until rests after runs have shown them.
    top_sensor_volume_l: float | None = None
    bottom_sensor_volume_l: float | None = None
    thermocline_width_l: float | None = None

    def mixed_temperature(self, top_c, bottom_c, ambient_c, stratification_k=None):
        """The tank's mean temperature (deg C): what mixing it gives, and so
        what a plan starts from. The layer counts in proportion to the
        stratification, up to full at cold_layer_spread_k: held since the tank
        was last mixed (see physics.tank_stratification_k), or without that
        history the sensors' own difference now. Only beyond one sensor step
        (TANK_SENSOR_RESOLUTION_K): the sensors of a tank at rest flip a step
        apart, which read as stratification dropped the tank 1.4 K on every flip
        (real data, 28 September 2026). The layer's temperature follows the
        tank's surroundings (ambient_c, deg C): read as one constant, it put
        the tank before October's runs 0.9 K too warm (2.6 K on 21 October)
        while the surroundings cooled from 25 to 21 degC. Never warmer than the
        top sensor by more than cold_layer_above_top_k: a draw that took the
        top below the surroundings pushed most of the warm water above it out
        through the outlet there, and the layer at the surroundings put an
        emptied tank 3.4 K above its run's heat balance (real data, 29 October
        2026: sensors 15.25/14.75, balance 14.4 degC). Capped at the top sensor
        itself, the 5 emptied tanks of Jun-Nov 2026 all came out below their
        balance, which lay 0.1-1.7 K above the top sensor: a little warm water
        stays above it (the 21 November shower still ran warm with the top
        sensor at the mains). Each predicted from a fit without it, -3.4 SoC
        %-points on average became -1.4 (4 of 5 closer), the other runs
        unchanged. Scalars or arrays."""

        average = (top_c + bottom_c) / 2.0

        if stratification_k is None:
            stratification_k = top_c - bottom_c

        if (
            self.cold_layer_fraction is None
            or self.cold_layer_above_ambient_k is None
            or not self.cold_layer_spread_k
        ):
            return average

        share = np.clip(
            (stratification_k - TANK_SENSOR_RESOLUTION_K) / self.cold_layer_spread_k,
            0.0,
            1.0,
        )

        layer_c = np.minimum(
            ambient_c + self.cold_layer_above_ambient_k,
            top_c + (self.cold_layer_above_top_k or 0.0),
        )

        return average - self.cold_layer_fraction * share * (average - layer_c)

    def heat_at(self, cop: "HeatPumpCOPModel | None", outdoor_c: float | None) -> float:
        """The heat a running compressor puts into the tank at this outdoor
        temperature (W): the COP model's compressor map (see
        HeatPumpCOPModel.heat_input_w), or without it or an outdoor
        temperature the tank's own calorimetric heat (q_in_steady_w) - else
        q_in_nominal_w, an average over whole runs that includes their ramp
        and so understates a running compressor. All of them from the flow
        the water really has (see flow_gain)."""

        if cop is None or outdoor_c is None or not cop.heat_input_known:
            return self.q_in_steady_w or self.q_in_nominal_w

        return float(cop.heat_input_w(outdoor_c))

    def ramp_seconds_at(
        self,
        cop: "HeatPumpCOPModel | None",
        outdoor_c: float | None,
        start_defrost: bool = True,
    ) -> float | None:
        """How long a compressor started for the tank takes to rise linearly
        to its heat (s) at this outdoor temperature: the ramp that leaves the
        COP model's start-up shortfall there short of its heat line (see
        HeatPumpCOPModel.start_shortfall_at_zero_outdoor_j), with the heat a
        defrost in the start-up is expected to take back (see
        HeatPumpCOPModel.start_defrost_j) unless start_defrost is False - a
        restart after a defrost, or a run past its start-up without one -
        else the COP model's or the tank's own ramp timed from the run's
        start."""

        if (
            cop is not None
            and outdoor_c is not None
            and cop.start_shortfall_at_zero_outdoor_j
            and cop.heat_input_known
        ):
            shortfall_j = (
                cop.start_shortfall_at_zero_outdoor_j
                + cop.start_shortfall_per_outdoor_j_per_k * outdoor_c
                + (cop.start_defrost_j(outdoor_c) if start_defrost else 0.0)
            )
            return max(2.0 * shortfall_j / float(cop.heat_input_w(outdoor_c)), 0.0)

        return (cop and cop.start_ramp_seconds) or self.q_in_ramp_seconds


@dataclass
class DewPointModel:
    """How the indoor dew point follows the outdoor one (see
    physics.indoor_dew_point_c)."""

    # How long ventilation takes to carry a change of outdoor humidity
    # indoors, stretched by what walls and furnishings buffer (hours).
    time_constant_hours: float
    # The vapour pressure the occupants' own moisture keeps indoors above the
    # outdoor air's (Pa).
    moisture_surplus_pa: float


@dataclass
class PriceModel:
    """How a dynamic price follows the clock and the weather (see
    features.price): the typical price of a quarter hour, moved by how much
    more sun and wind there is than is typical for it."""

    # Medians per local quarter hour of the day (96 columns), for a weekday
    # (row 0) and a day off (row 1: weekend or public holiday), over the last
    # weeks before the fit: the price (EUR/kWh), Solcast's p50 (kW) and the
    # wind's capacity factor (-).
    price_profile: np.ndarray
    solar_profile_kw: np.ndarray
    wind_profile: np.ndarray
    # What a kW of own PV forecast and a unit of capacity factor above their
    # typical do to the price (EUR/kWh per kW and EUR/kWh): the merit order,
    # supply that costs nothing pushing dearer plants out. At most 0. The own
    # panels and the local wind stand in for the country's, so the scale is
    # this installation's.
    solar_eur_per_kwh_per_kw: float
    wind_eur_per_kwh: float
    # The share of a day's mean price beyond all that which the next day still
    # has (0-1): what fuel costs, the plants out of service and the season's
    # demand hold a day's level up or down lasts longer than a day. 0 for a
    # model fitted before it.
    level_persistence: float = 0.0
    # The same for how each quarter hour lay off its day's mean: a dear evening
    # peak or a deep noon trough partly returns. 0 for a model fitted before it.
    shape_persistence: float = 0.0


@dataclass
class BuildingThermalModel:
    """Grey-box model of the dwelling as two rooms, each over its own floor
    slab: the room the thermostat is in (the living room) and the rest of the
    house.

    x = [T_living, T_rest, T_slab_living, T_slab_rest], each room

        C_room  dT_room/dt  = UA_env,room (T_out - T_room)
                              + UA_rooms (T_other - T_room)
                              + UA_am,room (T_slab - T_room) + Q_int,room + Q_sol,room
        C_slab  dT_slab/dt  = UA_am,room (T_room - T_slab) + Q_floor,room

    and the rest's slab is the living room's ceiling as well:
    UA_ceiling (T_slab_rest - T_living) warms the living room and cools that
    slab by as much.

    A room node is its air, furnishings and internal walls, which follow one
    another closely; a slab node is the screed and the floor it lies on, with
    the floor circuit in it, coupled to its room only through its surface.
    Q_floor enters the slabs because the pipes run in the screed; Q_int and the
    sun the room's glazing lets in warm the room: the sun lands on furnishings
    and internal walls, which pass it to the air within the hour.

    Two rooms because the one the thermostat is in is the one comfort is set
    in, and it does not follow the house's average: in the sun it warms within
    the hour (real data, 4 Oct 2026: the living room 1.65 K in three hours, the
    bedrooms above it hardly), and it lies on the ground floor with a slab of
    its own, the bedrooms on another. Cross-validated on two halves of 55 days
    (6 h rollouts), the living room was predicted to 0.144 and 0.112 K against
    0.257 and 0.208 K taking the house's average for it, the average as well as
    before (0.110/0.130 K against 0.111/0.131 K). One slab shared by both
    instead let the ground floor's heat reach the bedrooms through it, and the
    coupling between the rooms fell to its bound.

    The capacities, the slab coupling and the gains are the dwelling's totals,
    divided over the two by floor area (living_area_fraction): the same
    construction throughout, and the floor circuit's heat by area too - its
    split between the floors is not measured. The envelope is split by a
    fitted share: the living room has the front and back facades, the rest the
    roof.

    All of the measured floor heat enters the slabs: every room is in the
    zone, the pipe run from the shed is insulated and buried, and the run
    through the attic exchanges too little with it to matter. One model serves
    both heating and cooling: Q_floor is a measured calorimetric input carrying
    its own sign. Mode-dependence lives in the COP model and in the
    condensation limit, not in this balance.
    """

    # The dwelling's envelope conductance, both rooms together (W/K), its
    # windows shut (see physics.envelope_conductance_w_per_k).
    ua_envelope_w_per_k: float
    # Slab surface to room, both rooms together (W/K).
    ua_air_mass_w_per_k: float
    # Room nodes, both together (J/K).
    c_air_j_per_k: float
    # Slabs, both together (J/K).
    c_mass_j_per_k: float
    # Effective solar aperture of the living room's south glazing (m2): glass
    # area times g-value times an incidence/soiling factor, identified as one
    # lumped parameter because those factors only ever appear as their product.
    a_eff_m2: float
    # Fraction of the baseload electrical power - every appliance but the heat
    # pump - released as heat in the zone, the whole dwelling: of what is
    # switched on above the standby (asleep_baseload_w), which stays in whole
    # (see physics.internal_gain_w). Real data, three folds Jun-Nov 2026:
    # 0.32-0.45, the cooker's heat partly up the hood, the washing's down the
    # drain; held out the living room 0.0825/0.116/0.094 K -> 0.082/0.111/
    # 0.095, the rest 0.087/0.163/0.115 -> 0.085/0.152/0.115 against the
    # whole baseload at one share.
    internal_gain_fraction: float
    # The same aperture for the rest of the house's south glazing (m2).
    a_eff_rest_m2: float
    # Between the two rooms' air: the stairs and the doors (W/K).
    ua_rooms_w_per_k: float
    # Share of the envelope conductance that is the living room's.
    living_envelope_fraction: float
    # The living room's share of the zone's floor area: configured, not fitted.
    living_area_fraction: float
    # Share of the open glazing's solar gain that still reaches the room behind
    # a lowered external shutter: the dark slats absorb the sun and part of
    # that heat crosses the window inward, with what the light slits between
    # them let through.
    closed_shutter_gain_fraction: float
    # The PV array's output per W/m2 on its own plane (an area times its
    # efficiency, m2), from the calibration's sunny hours: what turns its
    # measured output back into the light it had (see
    # BuildingThermalIdentifier.prepare). Zero corrects nothing.
    pv_power_per_irradiance_m2: float = 0.0
    # The neighbours' extensions on either side of the thermostat's room's
    # glazing, on a terraced house's ground floor: each one's depth over that
    # glazing's width, how fast its side wall shades the glass as the sun moves
    # off the facade's normal (see physics.extension_shaded_fraction). Zero is
    # no extension there. Fitted unless configured (see
    # SouthGlazing.extensions).
    extension_east_depth_ratio: float = 0.0
    extension_west_depth_ratio: float = 0.0
    # The horizon the houses or trees across the street make on either side
    # of the facade's normal, east (the morning) and west (degrees of the
    # sun's elevation): the direct sun reaches both floors' glazing only above
    # it (see physics.horizon_visible_fraction). The same angle for the rest,
    # upstairs: seen from glass a floor (~2.9 m) higher, an obstruction at a
    # distance d stands lower by tan a = tan a_ground - 2.9 / d, and d is far
    # enough for that to be lost in the fit - the angle upstairs, read off
    # the data with d free, went to d's open end (real data, Nov-Dec 2026:
    # the rest on sunny days 0.150 K off from 07:00 to 19:00 with no horizon
    # upstairs, 0.121 at d = 25 m, 0.106 at the same angle). Without it the
    # low winter sun, 14.6 degrees at noon in December, put the rest 0.2-0.27
    # K too warm on sunny days. Zero is an open horizon - and a model saved
    # before it.
    horizon_east_deg: float = 0.0
    horizon_west_deg: float = 0.0
    # The screed the floor's pipes lie in, each floor's top layer: its heat
    # capacity (J/K), part of the slabs' c_mass_j_per_k, and its conductance
    # down to the concrete below (W/K). The water heats it first and it
    # passes the heat on within the hour, so a run's heat falls as it warms;
    # its surface is the floor the rooms see (see physics.zone_state_space).
    # Read off the floor's runs, not the rooms (see
    # BuildingThermalIdentifier._fit_screed). 0.0 for none: the floor's heat
    # then enters the slabs directly - and a model saved before it.
    screed_capacity_j_per_k: float = 0.0
    screed_to_slab_w_per_k: float = 0.0
    # The floor pipes' UA to it (W/K, every loop open), read off the runs with
    # the screed - from each run's start, as a plan follows the floor (see
    # BuildingThermalIdentifier._fit_screed) - and the floor circuit's (see
    # features.floor). 0.0 without a screed - and a model saved before it.
    screed_pipe_ua_w_per_k: float = 0.0
    # Between the screed's lower half, the pipes', and its upper half, the
    # floor's surface (W/K, the whole floor): the pipes lie low in the screed,
    # so their heat crosses it before the rooms see it (real data, 15 runs Oct
    # 2026: one screed node had the living room +0.17 K an hour into a run
    # against +0.04 K measured). Two equal halves, the simplest discretization
    # of conduction through a layer: about 2 lambda A / d - for 8.7 cm of
    # cement screed (lambda 1.3 W/mK) over 84 m2 some 2500 W/K. Fitted on the
    # rooms, where the delay shows; the water sees the screed as one node
    # above some 2000 W/K (see BuildingThermalIdentifier._fit_screed). 0.0 is
    # one node - and a model saved before it.
    screed_layer_w_per_k: float = 0.0
    # From the rest's slab down to the living room through its ceiling (W/K):
    # the upper floor's screed, with the floor heating in it, lies on the
    # concrete floor that is the living room's ceiling. Zero is no floor of
    # the rest's above the living room - and a model saved before it.
    ua_ceiling_w_per_k: float = 0.0
    # From the living room's slab down through the insulated ground floor to
    # the ground below it (W/K): configured (see BuildingConfig.ground_floor_rc),
    # not fitted - free, folds fitted 0-6 +- 6 W/K (Oct-Nov 2026). Zero is no
    # floor on the ground - and a model saved before it.
    ua_ground_w_per_k: float = 0.0
    # Share of the occupants' heat that is in the rest of the house while they
    # sleep: the bedrooms are there. By day it lands by floor area. None is by
    # floor area at night too - a model saved before it.
    asleep_in_rest_fraction: float | None = None
    # Share of the household's heat while awake that is in the living room:
    # the occupants', and that of what they switch on above the standby left
    # on asleep (asleep_baseload_w) - cooking, the television, the lights.
    # The kitchen is in it, and by day the household lives there. Real data,
    # Jun-Nov 2026, two folds: 0.78 and 0.87 (std error 0.02-0.04); the
    # living room's rise after a dark floor run, 4/8 h on, came out -0.08/
    # -0.13 K off against -0.14/-0.23 K by floor area. None is by floor area
    # - a model saved before it.
    awake_in_living_fraction: float | None = None
    # The living room's air as a node of its own (see
    # physics.zone_state_space): what the occupants awake in it warm first,
    # and what its thermostat reads. Its conductance to the room's walls and
    # furnishings (W/K), fitted, and its heat capacity (J/K), the air's own
    # (rho c_p V), configured: the air sits Q / UA above them. Real data,
    # Jun-Nov 2026, three folds: 560-710 W/K (std error 60-110), the air
    # ~0.2 K above the walls with two people in it, gone within minutes of
    # their leaving - the room's fast 0.1-0.2 K drop at bedtime, -0.03 K with
    # nobody home. Fed what they switch on as well (an oven's 1-2 kW) it ran
    # to any bound: that heat is in the kitchen and up the hood, not at the
    # thermostat. 0.0 is no node - and a model saved before it.
    ua_living_air_w_per_k: float = 0.0
    c_living_air_j_per_k: float = 0.0
    # The household's own hours of sleep (local; past midnight counted on
    # past 24, see physics.night_share): gone to bed around asleep_from_hour,
    # up around asleep_until_hour, each night within asleep_spread_h (h) of
    # them.
    asleep_from_hour: float = 23.0
    asleep_until_hour: float = 7.0
    asleep_spread_h: float = 0.25
    # The same on the nights before a day off - Friday's and Saturday's (see
    # BuildingThermalIdentifier.prepare): a household that works sleeps in
    # at the weekend. Real data, 365 d to 8 Nov 2026: up at 06:22 on the
    # other nights, 08:08 on these, against 06:52 for all of them, which put
    # the occupants awake in the living room early on a day off. Walk-forward
    # (fitted up to 18 and 25 Oct and 1 Nov 2026, scored on the week after):
    # the living room 11 h ahead 0.105/0.118/0.223 -> 0.104/0.121/0.203 K,
    # from 05 to 09 h 0.062/0.100/0.159 -> 0.060/0.098/0.146 K. None is the
    # other nights' hours - a model saved before them.
    weekend_asleep_from_hour: float | None = None
    weekend_asleep_until_hour: float | None = None
    # The baseload asleep (W): the standby that runs day and night - the
    # fridge, the network - spread through the dwelling by floor area.
    asleep_baseload_w: float = 0.0
    # Windows opened overnight to cool the house on warm days (see
    # physics.envelope_conductance_w_per_k): what the open windows add to the
    # envelope's conductance (W/K, the air's rho * c_p times the airflow
    # through them), on the share of nights they are open - half of them on a
    # day whose mean outdoor temperature is window_half_day_c (deg C), most
    # within window_spread_k (K) of it - from window_open_hour in the evening
    # to window_close_hour in the morning (local hours; an opening past
    # midnight counts on past 24), each night within window_hour_spread_h
    # (h) of them. The filter's missing loss, real data Jun-Oct 2026, both
    # rooms alike: overnight some 0 W/K on days below 14 degC, 10-20 at
    # 14-17, 50 at 17-20 and 65 above 20 degC; none by day. Zero is none -
    # and a model saved before it.
    ua_window_w_per_k: float = 0.0
    window_half_day_c: float = 0.0
    window_spread_k: float = 1.0
    window_open_hour: float = 23.0
    window_close_hour: float = 7.0
    window_hour_spread_h: float = 1.0
    # Wind through a window left ajar overnight - a bedroom's, every night of
    # the year (see physics.envelope_conductance_w_per_k): what each m/s of
    # wind adds to the envelope's conductance (W/K per m/s, the air's rho *
    # c_p times the airflow it drives through the opening) in the windows'
    # hours. Without it the envelope held the mean: free rollouts from the
    # evening's run end, 28 nights 27 Oct-1 Dec 2026, the living room at 07:00
    # 0.025 K too warm per km/h of the night's wind (r 0.71) and none per K
    # of the indoor-outdoor difference (r 0.00) - 0.3 K too warm on the windy
    # nights of 25 Nov and 30 Nov-1 Dec. Fitted up to 15 Nov and scored on
    # the fortnight after: 3.9 W/K per m/s, those nights 0.190 -> 0.145 K off
    # at 07:00, the living room 0.093 -> 0.088 K and the rest 0.082 -> 0.080
    # K over 6 h; at every hour the wind instead, 2.1, and half that gain.
    # Fitted up to 1 Nov - before the living-only runs (see
    # BuildingThermalIdentifier.calibrate), the base 0.33 K off already -
    # 7.0, the rest 0.083 -> 0.073 but the living room 0.118 -> 0.135 K.
    # Zero is none - and a model saved before it.
    ua_wind_w_per_k_per_m_s: float = 0.0


# Exact by definition of the Kelvin scale (0 degC = 273.15 K) - used
# wherever a Celsius temperature must enter a formula (like COP) that is
# only valid on an absolute temperature scale.
KELVIN_OFFSET_C = 273.15


@dataclass
class FloorCircuitModel:
    """How the heat pump runs the floor circuit by itself, heating or cooling
    (see features.floor): the supply temperature it chooses, the heat
    that brings into the floor, and the least it can bring."""

    # Its heating curve, supply = a + b * T_outdoor (deg C, K per K).
    supply_at_zero_outdoor_c: float
    supply_per_outdoor_k: float
    # From the supply water to the floor it heats (W/K), the water cooling
    # through the loop included: to the screed the pipes lie in where the
    # building has one (see BuildingThermalModel.screed_capacity_j_per_k),
    # else to its slabs. Every loop open, at flow_lpm; at another flow or
    # through part of the loops see physics.floor_circuit_conductance_w_per_k.
    conductance_w_per_k: float
    # The pipes' own conductance to the floor (W/K), every loop open: what
    # conductance_w_per_k is at its flow, before the water cools along them.
    # 0.0 for a model from before it was identified.
    pipe_ua_w_per_k: float = 0.0
    # The flow its runs ran at (L/min, the median of their settled readings).
    flow_lpm: float = 0.0
    # Heating only: the coolest supply a settled run holds (deg C), the
    # controller's own floor on its flow setpoint (the Ecodan's auto-adaptive
    # minimum supply, set to 24 degC). Asked for less heat than that brings
    # into a cool floor, it brings that anyway. 0.0 for cooling and for a
    # model from before it was identified: nothing bounds the supply then.
    min_supply_c: float = 0.0

    def supply_c(self, outdoor_c):
        return self.supply_at_zero_outdoor_c + self.supply_per_outdoor_k * outdoor_c

    def heat_w(self, outdoor_c, mass_c):
        """The heat a run delivers into the floor (W), negative cooling."""

        return self.conductance_w_per_k * (self.supply_c(outdoor_c) - mass_c)


@dataclass
class HeatPumpCOPModel:
    # COP=1 is the theoretical floor for any heat pump (no better than pure
    # resistive heating), and COP=10 a generous ceiling far above what a real
    # residential compressor achieves even at its most favorable operating
    # point. Together they clamp what this model may predict (see
    # clamped_cop). They are deliberately NOT a filter on measurements: a
    # measured COP around 1 is exactly what booster-heater rows look like
    # (real data: 0.99), so filtering on the floor silently dropped some of
    # them and let others through - those rows are excluded explicitly
    # instead (see HeatPumpCOPIdentifier.prepare).
    # Cooling has no ceiling of its own: down to a lift of zero (outdoor at
    # the supply) the Carnot form with its approaches meets its runs - held
    # out per day, the power 3% under the measured at a lift below 3 K,
    # against 3% over when held to the best EER seen (its 95th percentile;
    # equal over all lifts, real data, 28 days Jun-Aug 2026). Below zero no
    # run has gone yet: there it rises on to MAX_COP.
    MIN_COP: ClassVar[float] = 1.0
    MAX_COP: ClassVar[float] = 10.0

    # The two supply temperatures this model reports a thermal output for, and
    # the reference points MPCOptimizer fits its linear electrical-power-vs-
    # tank-temperature approximation through (see
    # MPCOptimizer._power_line_coefficients) - the normal active-heating
    # operating range for a DHW cycle on this installation. They belong with
    # the model because q_th_at_power_fit_low_w/high_w below are defined AT
    # them: the fields have no meaning without these two numbers. DHW only: a
    # heating model leaves these fields at their defaults (see
    # HeatPumpCOPIdentifier.calibrate()).
    POWER_FIT_T_LOW_C: ClassVar[float] = 30.0
    POWER_FIT_T_HIGH_C: ClassVar[float] = 60.0
    # A run's start-up from a compressor at rest (s): the readings the steady
    # lines leave out, and where a defrost is the start's own (see
    # start_defrost_max): the coil dips as the compressor rises (real data,
    # Sep-Dec 2026: hot water's start defrosts 11-16 minutes in).
    START_UP_SECONDS: ClassVar[float] = 15.0 * 60.0

    eta_carnot: float
    # The approaches of the water-side plate exchanger and the outdoor coil
    # (K), named for heating, where the plate condenses and the coil
    # evaporates. Cooling reverses both roles on the same two exchangers.
    delta_t_cond: float
    delta_t_evap: float
    # Whether this describes cooling: the useful output is then the heat
    # taken from the chilled water, so cop() is the cooling EER.
    cooling: bool = False
    # Thermal output (W) at POWER_FIT_T_LOW_C/HIGH_C above, from
    # a line fitted to real calorimetric data so that it reproduces measured
    # electrical power (see HeatPumpCOPIdentifier._fit_q_th_line()) - used
    # by MPCOptimizer instead of BoilerThermalModel's fixed q_in_nominal_w
    # when estimating electrical power: real data confirmed Q_th is not
    # constant across a compressor run (it rises from a low start, peaks
    # mid-cycle, then falls as the compressor modulates down approaching
    # setpoint), so q_in_nominal_w (the mean over whole runs, ramp
    # included) understated real electrical draw
    # through the middle of a cycle. Not read by cop() itself (default 0.0
    # is harmless there, e.g. for a trial fit's parameter vector).
    #
    # At 0 degC outdoor, rising by q_th_per_outdoor_w_per_k per K warmer: a
    # compressor at a fixed speed moves a fixed volume of refrigerant vapour,
    # and warmer outdoor air evaporates it at a higher pressure, so denser -
    # more refrigerant, more heat (real data at 57 Hz: 6.45 kW at 15-18 degC
    # outdoor, 7.1 kW above 21 degC). Left out, a line fitted on summer runs
    # planned autumn runs 5% too high at their real supply temperature.
    q_th_at_power_fit_low_w: float = 0.0
    q_th_at_power_fit_high_w: float = 0.0
    q_th_per_outdoor_w_per_k: float = 0.0
    # The compressor speed a DHW run holds on average past its start-up (Hz)
    # at the outdoor temperatures it was seen at (degC, rising) - the speed its
    # heat is read at on the compressor map (see heat_input_w) - and the speed
    # the power lines above are given at. The outdoor unit caps its
    # speed by its own outdoor reading, higher in colder air to make up for
    # the thinner vapour (real data, Jun-Nov 2026: 48 Hz above 26.5 degC in 15
    # runs, 60 Hz down to 5.8 degC in 122, 70 Hz below 4.8 degC in 3), and a
    # run capped at 70 turns back from there (66 Hz on average). A compressor
    # moves a fixed volume per turn, so heat and power follow the speed at
    # the same temperatures (lines fitted on the 60 Hz runs alone and scaled
    # read the others' power 3.5 and 7% low, where unscaled it was 16% high
    # and 15% low) while the COP stays what the temperatures make it (70 Hz:
    # 2% from the model). One line for all speeds also read autumn's heat
    # 4% high, its outdoor slope flattened by summer's slow runs (49 runs,
    # each fitted on the days before it: +4.2% against +0.1%).
    # Between the temperatures seen the speed is interpolated, beyond them
    # held. Empty until calibrated: the lines as they are.
    speed_outdoor_c: tuple[float, ...] = ()
    speed_hz: tuple[float, ...] = ()
    reference_speed_hz: float = 0.0
    # The electrical power over a DHW run's first planning step (W), measured
    # (see HeatPumpCOPIdentifier._start_up): the compressor comes up
    # to speed and the loop warms, so the heat lags the power, and the steady
    # COP above does not hold there (real data: 0.75 kW for 3.0 kW of heat, a
    # COP of 4 where the steady model gave 5.3). 0.0 until calibrated: planning
    # then costs that step on the power line too.
    start_step_power_w: float = 0.0
    # Heating only: the same power at the outdoor temperatures starts were
    # seen at (degC, rising), as steps never rising with the outdoor
    # temperature (see HeatPumpCOPIdentifier._start_power): the compressor
    # starts up faster in colder air (real data, 21 cold starts Oct-Dec 2026:
    # 730 W below -2 degC, 610 W above 5). Interpolated between the
    # temperatures seen, held beyond them. Empty until calibrated:
    # start_step_power_w.
    start_outdoor_c: tuple[float, ...] = ()
    start_powers_w: tuple[float, ...] = ()
    # How long the compressor takes to reach its heat after a run in this mode
    # starts (s), read off the energy the start-up leaves short (see
    # BoilerThermalIdentifier._identify_heat_input_ramp) - from minute
    # readings, timed from the run's own start. The boiler's own estimate from
    # 5-minute readings timed runs up to 5 minutes early, from the start of the
    # interval they switched on in (real data: 1005 s against 790-830 s per
    # minute). 0.0 until calibrated: DHW planning then uses the boiler's, a
    # floor run none (real cooling data: 530 s over 30 runs).
    start_ramp_seconds: float = 0.0
    # The heat (J) a DHW run's start-up leaves short of its heat (see
    # heat_input_w), at 0 degC outdoor and per K warmer - the
    # energy start_ramp_seconds is read off, run by run (see
    # HeatPumpCOPIdentifier._start_up). The compressor's speed rises the
    # same way every run (firmware: 36 Hz at 5 min, 60 Hz at 20), but in
    # colder air it delivers less heat on the way up (real data, 122 cold
    # starts Jun-Oct 2026: 48% of its steady heat 6 minutes in at 14 degC,
    # 62% at 22 degC; tank and loop temperature at the start explained
    # nothing beyond it). One median over all seasons planned October's
    # first step 0.15 kWh too warm; this line fitted on summer runs alone,
    # 0.04 kWh. 0.0 until calibrated, and for the other modes: planning then
    # uses start_ramp_seconds.
    start_shortfall_at_zero_outdoor_j: float = 0.0
    start_shortfall_per_outdoor_j_per_k: float = 0.0
    # The share of that shortfall a DHW run leaves short again after a
    # defrost, from where the defrost ended (-): the compressor stops in it
    # and rises again after, faster than from a start (real data, 5 defrosts
    # Oct 2026: median 0.31 of the run's own steady heat). The quarter after a
    # defrost came out 2.4 K too warm without it and 1.1 K with it - the rest
    # the runs' steady heat, 5% below the heat line those days. None until
    # runs have shown it: a whole start's then.
    defrost_restart_share: float | None = None
    # How long a DHW run's electrical power takes to rise to the power line
    # (s), taken as a linear rise from the start (see HeatPumpCOPIdentifier.
    # _power_ramp): the compressor's speed rising, 36 Hz from 4 minutes to
    # 60 Hz at 18 (real data, 97 cold starts Jul-Oct 2026: 19.6 min) - longer
    # than its heat's ramp, which the loop warming makes up front. Costs what
    # is left of it in a run under way; the start's own step draws
    # start_step_power_w. 0.0 until calibrated: on the power line then.
    start_power_ramp_seconds: float = 0.0
    # Where a run resumes that rise after a defrost (s into it): the
    # compressor comes back at its lowest speed and rises as from a start
    # (real data, 5 defrosts Oct 2026: 6.6 min). None until runs have shown
    # it: from the start of the rise.
    defrost_power_offset_seconds: float | None = None
    # How often a running compressor defrosts its outdoor coil (per hour of
    # running past its start-up): at most once per the controller's defrost
    # interval (max_rate, 1/h), where the air is cold enough that the coil
    # frosts throughout, falling off as it warms past the outdoor temperature
    # at which it does so half the time (half_outdoor_c, degC) over a spread
    # (width_k, K) - rate = max / (1 + exp((T - half) / width)); with the heat
    # each defrost costs the water against the run's steady heat (J): the
    # cycle reversed takes heat back from the water, and the compressor rises
    # again after (see HeatPumpCOPIdentifier._defrost). Mitsubishi defrosts
    # once the coil is cold and the compressor has run a set time since the
    # last (40 min and up on its split units; the Ecodan's is not published):
    # real data, Oct-Nov 2026, a defrost every 34-42 running minutes from -4
    # to +1 degC whatever the speed, 1.0-1.7 per running hour below 3 degC,
    # 0.3 at 3-4, under 0.2 above. Each mode its own: the controller's
    # trigger is the coil's approach as well as its interval, and the tank's
    # short runs at high speed met neither in the frost (real data, Nov 2026:
    # one defrost past the start-up in 7 runs below 4 degC, where the rate
    # shared with heating gave 7.4). Defrosts in a run's start-up are a
    # start's (see start_defrost_max). 0.0 until calibrated, and for
    # cooling: its outdoor coil is the condenser.
    defrost_max_rate_per_h: float = 0.0
    defrost_half_outdoor_c: float = 0.0
    defrost_width_k: float = 1.0
    defrost_heat_j: float = 0.0
    # The chance a start from rest defrosts within its start-up
    # (START_UP_SECONDS): at most start_defrost_max where it is cold, half
    # that at start_defrost_half_outdoor_c (degC), over a spread
    # start_defrost_width_k (K) - chance = max / (1 + exp((T - half) /
    # width)). The coil dips below the frost point as the compressor rises,
    # and the controller defrosts then once its interval has passed since the
    # last (real data, Sep-Dec 2026, hot water starts from rest: 6 of 6 at
    # 4-8 degC, 7 of 10 at 8-12, 2 of 6 at 12-16; a run handed over at speed
    # has no such dip). Each costs the water defrost_heat_j (0.53 kWh more
    # short over the start's 45 minutes than one without, against 0.56). 0.0
    # until calibrated (see HeatPumpCOPIdentifier._defrost).
    #
    # Heating: the chance a run hot water hands over defrosts within
    # handover_defrost_s. The hot water run has frosted the coil and
    # passed the controller's interval, and the compressor coming down to the
    # floor's least lets the coil dip (real data, Sep-Dec 2026, 74 hand-overs:
    # 21 of 27 at or below 7 degC, 5 of 27 at 7-10, none of 20 above, all 14-26
    # minutes in, where the rate above expects 0.08).
    start_defrost_max: float = 0.0
    start_defrost_half_outdoor_c: float = 0.0
    start_defrost_width_k: float = 1.0
    # Heating: from when until when after a hand-over that defrost comes (s),
    # at any time in between alike: the earliest and the latest seen (see
    # HeatPumpCOPIdentifier._handover_window; real data: 14-26 minutes). ()
    # until calibrated.
    handover_defrost_s: tuple[float, ...] = ()
    # Where the coil's own temperature is measured: the coil temperature
    # (degC) at and below which it frosts - the warmest it read the minute
    # before any defrost, so no defrost comes from a clear coil (real data,
    # Aug-Nov 2026: -2 degC, read on the liquid pipe, colder than the fins it
    # feeds) - and the share of a run's time past its start-up and outside
    # the defrosts' spans that it does (frost_shares, 0-1) at these forecast
    # outdoor temperatures (degC, rising), interpolated between and held
    # beyond: measured, never rising as the air warms. The share replaces the
    # line above: the defrost rate is defrost_max_rate_per_h times it. Against
    # the forecast, which is what the plan has: its error against the air at
    # the coil is in the share. Real data: ~1.0 below 2 degC, 0.45 at 2-4,
    # 0.15 at 4-8 - and the defrosts ~1.4 per frosted running hour in every
    # band. None and () without the coil's temperature.
    frost_coil_c: float | None = None
    frost_share_outdoor_c: tuple[float, ...] = ()
    frost_shares: tuple[float, ...] = ()
    # How much wider the outdoor coil's approach runs while it frosts (K), in
    # proportion to the share of its running time it does (frost_share): frost
    # and the meltwater a defrost leaves on the fins, freezing again at once,
    # insulate them and choke the air through them. Real data, Nov 2026,
    # readings outside defrosts and their recovery: at the same outdoor
    # temperature the COP ~12% under a clear coil's where the coil read at or
    # below the frost point, at 0 degC as at 6, and no further fall between
    # two defrosts. Fitted after the rest (see HeatPumpCOPIdentifier.
    # _fit_frost_approach); 0.0 without, and for cooling.
    frost_approach_k: float = 0.0
    # The heat (J) a heating run handed over by hot water gets beyond the
    # compressor's own in its first planning step: the water in the heat
    # pump and the pipes it shares with the tank, at the tank's temperature as
    # the valve turns, flows on into the floor rather than cooling where it
    # stands (see HeatPumpCOPIdentifier._start_up; real data, 9 hand-overs:
    # 0.25 kWh at the same compressor speed, the loop 31-34 K above the
    # floor's return each time, so one energy rather than a capacity). 0.0
    # until calibrated, and for the other modes.
    handover_heat_j: float = 0.0
    # The heat (W) the two approaches above were fitted at - the mean over
    # this mode's readings, or the DHW fit's where the coil's approach is
    # taken from it - and how much they grow per W moved beyond it (K/W): an
    # exchanger's approach is the heat through it over its conductance, so a
    # floor run at 3 kW has a smaller one than a tank run at 6.5 kW, and a
    # compressor at its lowest speed a better COP than the supply alone tells
    # (real heating data, 10 Oct-10 Nov 2026, at equal outdoor and return
    # temperature: 10% between 26 and 42 Hz, where the fixed approaches gave
    # 4%). Carried on the coil's side: the two enter the lift as their sum.
    # 0.0 until calibrated, and for the other modes: the fixed approaches.
    approach_heat_w: float = 0.0
    approach_per_heat_k_per_w: float = 0.0
    # The heat (W) a run moves at a compressor speed f (Hz), the temperature
    # T (degC) of what its evaporator draws the heat from and the temperature
    # S (degC) of what its condenser gives it to: c0 + c1 f + c2 T + c3 f T +
    # c4 S + c5 f S - a compressor moves a fixed volume per turn, of a vapour
    # denser the warmer T is, and less of it the higher the pressure it is
    # pushed to (S). One compressor, so one map for heating and hot water,
    # fitted on both: drawn from the outdoor air, given to the supply. Fitted
    # per mode the floor's runs (26-50 Hz) said little of the speed and hot
    # water's (48-70 Hz, 46 degC supply) nothing of the supply; together,
    # each week fitted on the weeks before it (real data, Oct-Dec 2026),
    # heating's heat per hour came out 289 W off against 344, hot water's
    # tank after a run 1.42 K against 1.38 (-1%/K of supply). Cooling draws
    # from the floor's water (its return; real cooling data, Jun-Aug 2026, 26
    # runs held out in turn: 247 W per run against 294 on the outdoor
    # temperature) and keeps its own, without S: its summer runs do not show
    # it. Empty until calibrated.
    speed_heat_w: tuple[float, ...] = ()
    # The supply (degC) the map is read at where the plan gives none: the
    # mean over this mode's readings it was fitted on - hot water's heat per
    # step does not follow its tank (within noise, real data), the floor's
    # least heat the supply it ends up at. 0.0 for cooling.
    heat_supply_c: float = 0.0
    # The share of that heat a frosting coil loses (0-1), in proportion to the
    # share of the time it frosts (frost_share): frost lowers the evaporating
    # temperature (see frost_approach_k), so the vapour the compressor draws
    # is thinner and it moves less of it per turn - for a fixed drop the same
    # ratio whatever the air, as the vapour's density falls about
    # exponentially with its temperature. The line above holds for a clear
    # coil. Real data, Aug-Nov 2026, 0-8 degC at equal speed: 17.5% (2.1% per
    # K of the 9 K frost approach, against 1.7% per K the line itself falls
    # with the air at 35 Hz); the line fitted on both, the heat came out 6%
    # low for a clear coil and 8% high for a frosting one. 0.0 without the
    # coil's temperature, and for the other modes: a hot water run, an hour
    # long, lays too little frost to show (fitted 0-5% against the map, its
    # tank after a run 1.46 K off against 1.42 without).
    frost_heat_loss: float = 0.0
    # The speed (Hz) runs hold once past their start at their least, at the
    # outdoor temperatures they were seen at (degC, rising): the outdoor
    # unit's own, in steps - heating's lowest, stepping up in colder air;
    # cooling's, which turns down little, stepping up in warmer (see
    # HeatPumpCOPIdentifier._held_speed_steps). Interpolated between the
    # temperatures seen, held beyond them. Empty until calibrated.
    held_speed_outdoor_c: tuple[float, ...] = ()
    held_speed_hz: tuple[float, ...] = ()
    # How far (K) the supply a heating run holds sits above the flow setpoint
    # the controller asks at its base rise over the return, falling linearly
    # to none at a rise of supply_overshoot_gone_rise_k (K) asked: the
    # controller turns the compressor down in steps and holds the supply in a
    # band at and above its setpoint, which a small rise asked overruns most
    # (real data, 20 Oct-16 Nov 2026: 0.47 K at a rise of 2.5 K asked, 0.35 at
    # 3, 0.09 at 3.5, none from 4). The heat the floor takes is the water's
    # flow times the rise asked plus this (see domain.ecodan.rise_heat_w).
    # 0.0 until calibrated, without the flow setpoint, and for the other
    # modes: the supply at the setpoint.
    supply_overshoot_k: float = 0.0
    supply_overshoot_gone_rise_k: float = 0.0

    @property
    def supply_overshoot(self) -> tuple[float, float]:
        """(supply_overshoot_k, supply_overshoot_gone_rise_k), as
        domain.ecodan takes them."""

        return self.supply_overshoot_k, self.supply_overshoot_gone_rise_k

    @staticmethod
    def heat_at_speed_w(
        speed_heat_w: tuple[float, ...], speed_hz, T_source, T_sink=0.0
    ):
        """The heat (W) a run moves at this compressor speed, drawing it from
        T_source and giving it to T_sink (degC), by the map speed_heat_w - a
        map without the sink's terms (cooling's) holds them at zero. Scalars
        or arrays."""

        c0, c1, c2, c3, c4, c5 = (*speed_heat_w, 0.0, 0.0)[:6]

        return (
            c0
            + c1 * speed_hz
            + (c2 + c3 * speed_hz) * T_source
            + (c4 + c5 * speed_hz) * T_sink
        )

    def speed_heat_w_at(self, speed_hz, T_outdoor, T_water=None, T_supply=None):
        """The heat (W) a run moves at this compressor speed and outdoor
        temperature, drawn from the outdoor air into the supply at T_supply
        (degC; heat_supply_c without one) heating - its coil frosting the
        share of the time it does there (see frost_heat_loss) - and from the
        floor's water at T_water (degC) cooling. Scalars or arrays."""

        return self.heat_at_speed_w(
            self.speed_heat_w,
            speed_hz,
            T_water if self.cooling else T_outdoor,
            self.heat_supply_c if T_supply is None else T_supply,
        ) * (1.0 - self.frost_heat_loss * self.frost_share(T_outdoor))

    def start_power_w(self, T_outdoor: float) -> float:
        """The power (W) of a start's first step at this outdoor temperature,
        see start_powers_w and start_step_power_w."""

        if not self.start_powers_w:
            return self.start_step_power_w

        return float(np.interp(T_outdoor, self.start_outdoor_c, self.start_powers_w))

    def cop(self, T_outdoor: float, T_supply: float, heat_w=None) -> float:
        """Carnot COP scaled by eta_carnot - see
        HeatPumpCOPIdentifier's class docstring (features/cop.py) for the
        physical derivation. Kept on the model itself, not just the
        identifier, so planning code (MPCOptimizer) can evaluate a
        calibrated model directly without depending on the identifier that
        produced it. Works equally on scalars or numpy arrays (T_outdoor,
        T_supply is plain arithmetic, no numpy-specific code needed) - used
        both by MPCOptimizer (scalars, one step at a time) and by
        HeatPumpCOPIdentifier._predict_cop (arrays, one call per fit
        iteration).

        At heat_w moved (W) where given, the approaches grown or shrunk with
        it (see approach_per_heat_k_per_w); without, at the heat they were
        fitted at.
        """

        delta_t_coil = self.delta_t_evap

        if self.frost_approach_k and not self.cooling:
            delta_t_coil = delta_t_coil + self.frost_approach_k * self.frost_share(
                T_outdoor
            )

        if heat_w is not None:
            delta_t_coil = delta_t_coil + self.approach_per_heat_k_per_w * (
                heat_w - self.approach_heat_w
            )

        if self.cooling:
            T_evap_K = T_supply - self.delta_t_cond + KELVIN_OFFSET_C
            T_cond_K = T_outdoor + delta_t_coil + KELVIN_OFFSET_C

            return self.eta_carnot * T_evap_K / (T_cond_K - T_evap_K)

        T_cond_K = T_supply + self.delta_t_cond + KELVIN_OFFSET_C
        T_evap_K = T_outdoor - delta_t_coil + KELVIN_OFFSET_C

        return self.eta_carnot * T_cond_K / (T_cond_K - T_evap_K)

    def clamped_cop(self, T_outdoor, T_supply, heat_w=None):
        """cop() held inside [MIN_COP, MAX_COP], so an outdoor/supply
        combination outside anything the model was fitted on cannot turn into
        an absurd power estimate. Scalars or arrays.

        A lift at or below zero - heat flowing the way it is moved by itself,
        say cooling a floor into night air colder than its water - needs no
        work: MAX_COP, not the negative (or infinite) ratio Carnot gives there,
        which the clip would otherwise turn into MIN_COP.
        """

        with np.errstate(divide="ignore"):
            cop = self.cop(np.asarray(T_outdoor, dtype=float), T_supply, heat_w)

        return np.clip(
            np.where(cop > 0.0, cop, self.MAX_COP), self.MIN_COP, self.MAX_COP
        )

    def planned_power_at_reference_points(self, T_outdoor):
        """Electrical power (W) at POWER_FIT_T_LOW_C and POWER_FIT_T_HIGH_C
        supply temperature - the two points MPCOptimizer's linear planning
        power line passes through (see MPCOptimizer._power_line_coefficients).
        Shared with HeatPumpCOPIdentifier.validate() so it scores exactly the
        line planning costs with. Scalars or arrays.
        """

        outdoor_w = self.q_th_per_outdoor_w_per_k * T_outdoor
        speed = self.speed_ratio(T_outdoor)

        return (
            speed
            * (self.q_th_at_power_fit_low_w + outdoor_w)
            / self.clamped_cop(T_outdoor, self.POWER_FIT_T_LOW_C),
            speed
            * (self.q_th_at_power_fit_high_w + outdoor_w)
            / self.clamped_cop(T_outdoor, self.POWER_FIT_T_HIGH_C),
        )

    def speed_ratio(self, T_outdoor):
        """The speed a DHW run holds at this outdoor temperature over the
        speed its lines are given at (see speed_hz). Scalars or arrays."""

        if not self.speed_hz:
            return 1.0

        return (
            np.interp(T_outdoor, self.speed_outdoor_c, self.speed_hz)
            / self.reference_speed_hz
        )

    def frost_share(self, outdoor_c):
        """The share of its running time the outdoor coil frosts at this
        outdoor temperature (0-1): measured where the coil's temperature is
        (see frost_shares), else by defrost_max_rate_per_h's line; 0 without
        either. Scalars or arrays."""

        if self.frost_shares:
            return np.interp(outdoor_c, self.frost_share_outdoor_c, self.frost_shares)

        if not self.defrost_max_rate_per_h:
            return 0.0 * outdoor_c

        z = np.clip(
            (outdoor_c - self.defrost_half_outdoor_c) / self.defrost_width_k,
            -60.0,
            60.0,
        )

        return 1.0 / (1.0 + np.exp(z))

    def defrost_rate_per_h(self, outdoor_c: float) -> float:
        """Defrosts per running hour at this outdoor temperature, see
        defrost_max_rate_per_h."""

        return float(self.defrost_max_rate_per_h * self.frost_share(outdoor_c))

    def defrost_heat_w(self, outdoor_c: float | None) -> float:
        """The heat a running compressor loses to defrosts at this outdoor
        temperature, as a mean over its running time (W). 0 without a fit or
        a temperature."""

        if outdoor_c is None or not self.defrost_heat_j:
            return 0.0

        return self.defrost_rate_per_h(outdoor_c) * self.defrost_heat_j / 3600.0

    def start_defrost_chance(self, outdoor_c: float) -> float:
        """The chance a start from rest defrosts in its start-up at this
        outdoor temperature (0-1), see start_defrost_max."""

        z = np.clip(
            (outdoor_c - self.start_defrost_half_outdoor_c)
            / self.start_defrost_width_k,
            -60.0,
            60.0,
        )

        return float(self.start_defrost_max / (1.0 + np.exp(z)))

    def handover_defrosts(self, outdoor_c: float) -> float:
        """The defrosts a heating run hot water hands over is expected to take
        within handover_defrost_s (see start_defrost_max) beyond those
        defrost_rate_per_h counts there already."""

        if not self.handover_defrost_s:
            return 0.0

        counted = (
            self.defrost_rate_per_h(outdoor_c) * self.handover_defrost_s[1] / 3600.0
        )

        return max(0.0, self.start_defrost_chance(outdoor_c) - counted)

    def handover_defrost_share(self, since_h: float, hours: float) -> float:
        """The share of handover_defrost_s in the `hours` from since_h after a
        hand-over (0-1). 0 without."""

        if not self.handover_defrost_s:
            return 0.0

        begin_h, end_h = (s / 3600.0 for s in self.handover_defrost_s)
        shared_h = min(since_h + hours, end_h) - max(since_h, begin_h)

        return max(0.0, shared_h) / (end_h - begin_h)

    def start_defrost_j(self, outdoor_c: float) -> float:
        """The heat a start from rest is expected to lose to a defrost in its
        start-up at this outdoor temperature (J)."""

        return self.start_defrost_chance(outdoor_c) * self.defrost_heat_j

    @property
    def heat_input_known(self) -> bool:
        """Whether heat_input_w has its map and the speed it reads it at."""

        return bool(self.speed_heat_w and self.speed_hz)

    def heat_input_w(self, T_outdoor):
        """The heat a DHW run puts into the tank past its start-up (W): the
        compressor map at the speed it holds there (see speed_heat_w and
        speed_hz), outside its defrosts, which are planned by their own chance
        (see defrost_heat_w and start_defrost_j). Scalars or arrays."""

        return self.speed_heat_w_at(
            np.interp(T_outdoor, self.speed_outdoor_c, self.speed_hz), T_outdoor
        )
