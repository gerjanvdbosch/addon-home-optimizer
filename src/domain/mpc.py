"""What the planner is given and what it hands back."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MPCConfig:
    step_hours: float = 0.25
    # Fallback electrical-power assumption for costing, used only when no
    # calibrated HeatPumpCOPModel or outdoor-temperature forecast is
    # available (see MPCOptimizer._electrical_power_w) - otherwise superseded
    # by the calibrated, outdoor-temperature-dependent COP model.
    boiler_electrical_power_w: float = 3000.0
    # The compressor's minimum runtime (0.5 hour), in every mode: it serves
    # the tank and the floor alike. The shortest complete runs the heat pump
    # made by itself are about as long (real cooling data: 20-30 min); longer
    # runs show the demand of their day, not a limit of the machine.
    compressor_min_runtime_steps: int = 2
    # A run the floor starts serves the floor at least this long (1 hour) - a
    # rule, not a fit: its first half hour goes into the compressor coming up
    # to speed, the loops coming up to its supply and the room thermostats
    # opening theirs, which the plan knows least of. Priced, half an hour of
    # floor ahead of hot water came out level with an hour and with the tank
    # first (real data, 14 Nov 2026: within 1 ct), and the user wants no such
    # run. A run the tank hands over may run a single step: it carries the
    # loop's heat into the floor.
    zone_min_runtime_steps: int = 4
    # The heat pump stays off this many steps after a run (0.5 hour). A start is not
    # free: real runs put an estimated 0.4-0.5 kWh into reheating the loops and
    # plate exchanger before the tank gains anything (estimated from how far the tank
    # settles above the setpoint after a run - see Optimization.publish_dhw), so
    # topping the tank up by a fraction of a degree right after a run costs far
    # more than it stores. It also makes a run end high enough by itself: the
    # plan knows it cannot top up afterwards.
    heat_pump_min_off_steps: int = 2
    # The flat prices (EUR/kWh) a plan uses where MPCInput carries none; the
    # installation's own come from Config.prices.
    import_price_eur_per_kwh: float = 0.23
    # What an exported kWh brings in (EUR/kWh), and so what the heat pump's own
    # solar really costs: the export it forgoes. Equal to the price under net
    # metering (salderen, in the Netherlands until 2027), which credits an
    # exported kWh at the price of an imported one - own sun is then no cheaper
    # than the grid. Priced at nothing instead, sun looked free, and a sunny
    # day ahead of a cloudy one had the plan heat the tank for tomorrow today:
    # 48 instead of 47 degC for a 45 degC target, with a fifth of the stored
    # heat lost by the next day. At most the price: exporting cannot pay more
    # than importing costs, or the plan would import to earn.
    export_price_eur_per_kwh: float = 0.07
    # What a compressor start costs the plan (EUR): a choice for few starts and
    # their wear, not a measurement. The energy of a start is hardly in it: the
    # plan prices its first step and ramp itself, and what that leaves out is
    # 1-3 ct (real data, Sep-Dec 2026). The plan then makes an extra start only
    # where it saves about 1 kWh or keeps a promise.
    weight_switching: float = 0.25
    weight_temperature_slack: float = 1000.0
    # What the tank short of its target costs, within tank_target_band_k of
    # it (EUR per K^2 per hour): a comfort choice, not physics, squared like
    # the zone's. A kelvin of this 200 l tank is 0.23 kWh, some 7 l of 40 degC
    # water: missed for a half-hour target, 0.5 EUR - about a run with its
    # start, so a run is made for a degree, not for a tenth. Further below,
    # weight_temperature_slack per kelvin, as the zone's band edges: the
    # target is a promise. Priced that way all the way up, a plan a tenth of
    # a degree short paid 100 EUR and started a run for it (real plan, 31 Oct
    # 2026: 41.2 against 41.3 degC, 6 kWh above the mains in the tank). A
    # degree is also within the tank's own estimate after a tap: one 0.5 K
    # sensor step moved it 1.7 K that day.
    weight_tank_target_eur_per_k2h: float = 1.0
    tank_target_band_k: float = 1.0
    # What a zone away from its wanted temperature costs (EUR per K^2 per
    # hour): a comfort choice, not physics. Squared, so a small dip costs next
    # to nothing and a large one a lot: 0.1 K for an hour half a cent, 1 K for
    # four hours 2 EUR. Holding the zone a degree warmer costs this house about
    # a cent an hour (some 280 W/K to outdoors and attic, a COP near 4.5), so
    # a running heat pump holds the target; a dip deepening to 0.4 K and back
    # over the four hours before the sun returns costs some 0.1 EUR, less than
    # the start and least run it saves (weight_switching and more).
    weight_comfort_eur_per_k2h: float = 0.5
    # A fallback, not the usual case (s): on real data a plan is proven optimal
    # in 1-8 s. Should a harder one come up, the best plan found by then is
    # used - better than a plan that never comes. 120 rather than 30: the Home
    # Assistant host is some four times slower, and on 4 Oct stopped at 30 s
    # with the optimal plan already found but not yet proven (replayed: proven
    # in 6.8 s here); on 14 Nov at 60 s still at the program's root (36 s
    # here, 29 of them its first branching), publishing about the previous
    # plan. 180 since the program plans only once an hour or so, the plan
    # carried on in between (see Optimization.program_due): at 120 every
    # morning's solve was cut off, up to 15 ct dearer (replays of six mornings,
    # 18 Dec 2026: 2 ct cheaper on average). The whole solve's, what follows
    # the limit included within the five minutes between jobs.
    solve_time_limit_s: float = 180.0
    # The most the solve's starting point may take (s; see
    # MPCOptimizer._warm_start): with all but the first step's decisions
    # fixed it took 0.2 s on real data, where the whole solve took 10 s - a
    # host slow enough to stop the whole solve at its limit still has it
    # many times over. Should it fail, the solve starts cold with its full
    # time, so a job takes at most the two limits together.
    warm_start_time_limit_s: float = 5.0
    # How soon an overdue legionella cycle must be done (h; see
    # Optimization._with_legionella): within a day, so it can wait for sun.
    legionella_overdue_hours: float = 24.0


@dataclass(frozen=True)
class MPCInput:
    solar_forecast_w: list[float]
    # Held constant across the horizon: the boiler's local ambient sensor has no
    # forecast (unlike outdoor temperature, which has Open-Meteo) and is indoors,
    # where conditions change slowly relative to a typical MPC horizon.
    ambient_temperature: float
    current_temp_top: float
    current_temp_bottom: float
    boiler_on_current: bool
    # The stratification the cold layer is read from now and just before the
    # DHW run under way began (K, see physics.tank_stratification_k); None
    # reads it from the sensors' difference then.
    current_stratification_k: float | None = None
    run_start_stratification_k: float | None = None
    target_temperature_top: tuple[float, ...] = ()
    # Forecasted expected additional heat-sink power (W) from tap draws (see
    # features/tap.py's TapForecaster), on top of the passive UA loss already in
    # the dynamics - empty means "no forecast available", treated as no draws
    # (the same assumption implicitly made before this field existed), not a
    # claim that none will occur. This forecast has known, real but modest
    # accuracy (see TapForecaster) - weight_tank_target_eur_per_k2h
    # absorbs the resulting forecast error, same as it already does for solar.
    # It also targets a quantity that is a mix of real tap draws and a known,
    # uncorrected temperature-dependent heat-transfer gap in the passive-loss
    # model (see BoilerThermalIdentifier.excess_loss_w's docstring) - not tap
    # draws alone.
    tap_forecast_w: tuple[float, ...] = ()
    # Open-Meteo outdoor-temperature forecast (deg C), aligned to the
    # horizon - the evaporator's heat source for an air-water heat pump (see
    # HeatPumpCOPModel.cop()), distinct from `ambient_temperature` above
    # (the boiler's own indoor location). Empty means "no forecast
    # available", falling back to the flat boiler_electrical_power_w
    # assumption for costing (see MPCOptimizer._electrical_power_w) rather
    # than inventing a temperature.
    outdoor_temperature_forecast: tuple[float, ...] = ()
    # Calibrated p10/p90 solar forecasts (W) aligned to the horizon, around
    # solar_forecast_w as p50 - grid import is then costed as an expectation
    # over these three scenarios (see optimizer.SOLAR_SCENARIO_WEIGHTS)
    # instead of assuming p50 comes true. Both empty means "no band
    # available": plan on solar_forecast_w alone.
    solar_p10_w: tuple[float, ...] = ()
    solar_p90_w: tuple[float, ...] = ()
    # Baseload forecast (W) aligned to the horizon: the rest of the house draws
    # this first, so only solar beyond it is available to the heat pump. Empty
    # means no forecast - all solar counts as available.
    baseload_forecast_w: tuple[float, ...] = ()
    # The band around baseload_forecast_w (W), aligned to the horizon: with the
    # solar band it sets the low and high scenarios of the surplus the heat
    # pump can use (see MPCOptimizer). Both empty means none.
    baseload_p10_w: tuple[float, ...] = ()
    baseload_p90_w: tuple[float, ...] = ()
    # How long the COMPRESSOR in the run in progress has been running (hours),
    # 0 when it is not - the run keeps going until its minimum runtime has
    # passed (see MPCOptimizer). Compressor time, not run time: the resistive
    # booster finishes a run with the compressor off, and that does not protect
    # the compressor from short cycling.
    # Space heating. All empty or None means none is planned, and the model is
    # exactly the domestic-hot-water one it was before - the heat pump serves
    # one demand at a time, so adding the second only ever constrains it.
    #
    # The zone's state now, which the plan starts from (deg C, see
    # physics.zone_state_space): the two rooms and their slabs, and their
    # screeds where the floor has them. Those are not measured, so it is the
    # Kalman filter's estimate (see
    # building.kalman_states). A plan needs them: starting a screed at its
    # room's temperature would claim a cold floor is as ready to heat as a
    # charged one. Empty plans no zone.
    zone_state: tuple[float, ...] = ()
    # The temperature wanted per step in the thermostat's room (deg C, see
    # config.ComfortSchedule): away from it towards discomfort - colder while
    # heating, warmer while cooling - costs weight_comfort_eur_per_k2h.
    zone_target_temperature: tuple[float, ...] = ()
    # The hard edges of the comfort band per step (deg C). The maximum is also
    # how warm buffering heat may make the zone, the minimum how cold
    # buffering cold may - while heating not hard: past it costs comfort (see
    # weight_comfort_eur_per_k2h). Empty bounds nothing.
    zone_minimum_temperature: tuple[float, ...] = ()
    zone_maximum_temperature: tuple[float, ...] = ()
    # Heat entering the zone that no decision can change (W): appliances,
    # lighting and people, and the sun through the glazing. Both warm the room
    # node (see physics.zone_state_space), but they are forecast apart.
    zone_internal_gain_w: tuple[float, ...] = ()
    # The heat landing in the thermostat's room alone, and in the rest alone:
    # its glazing's sun behind lowered shutters, and the occupants' heat beyond
    # the floor-area share
    # (asleep, in the bedrooms - see physics.zone_state_space).
    zone_living_gain_w: tuple[float, ...] = ()
    zone_rest_gain_w: tuple[float, ...] = ()
    # The heat of the occupants awake in the living room, which warms its air
    # first (see physics.zone_state_space).
    zone_living_air_gain_w: tuple[float, ...] = ()
    # The sun through each floor's open glazing, onto its floor and lighter
    # surfaces (see physics.zone_state_space).
    zone_living_sun_w: tuple[float, ...] = ()
    zone_rest_sun_w: tuple[float, ...] = ()
    # The ground's temperature under the house per step (deg C, see
    # physics.ground_temperature_c), where the living room's floor lies on it
    # (BuildingThermalModel.ua_ground_w_per_k).
    zone_ground_c: tuple[float, ...] = ()
    # The envelope's conductance per step (W/K): windows open more on warmer
    # days (see physics.envelope_conductance_w_per_k). Empty is the building
    # model's own, every step.
    zone_envelope_w_per_k: tuple[float, ...] = ()
    # Each floor's open loop area a run goes through per step, the living
    # room's and the rest's, as shares of the zone's floor area (see
    # Room.climate): the floor's heat lands only there, and the circuit
    # passes that share of its conductance. Empty is every loop open; the
    # rest's rooms, where given, decide the rest's share (zone_rest_rooms).
    zone_floor_open: tuple[tuple[float, float], ...] = ()
    # The rest's rooms whose own thermostats open and close their loops in a
    # heating run: per room, its floor area as a share of the zone's, how far
    # it lies below its thermostat's setpoint now (K) and how far it rises per
    # K the rest rises in a run (see BuildingThermalIdentifier.room_run_rise).
    # A room's loops are open in the steps it is still below its setpoint, the
    # rest's drift carrying it along - and, in a plan held to its on/off steps,
    # the rest's rise from that plan's own runs (see
    # MPCOptimizer._add_space_heating). Empty: the rest's share of
    # zone_floor_open.
    zone_rest_rooms: tuple[tuple[float, float, float], ...] = ()
    # The pump's flow (L/min) by open loop area (share of the zone's floor
    # area), ascending, as the runs held them (see
    # BuildingThermalIdentifier.loop_flows; physics.
    # floor_circuit_conductance_w_per_k): fewer loops open, more through
    # each. Interpolated, held beyond the ends. Empty is the flow the floor
    # circuit's runs ran at.
    zone_loop_flows: tuple[tuple[float, float], ...] = ()
    # Whether the controller is steered through its setpoint bias (see
    # domain.ecodan): a run then heats at its least, more - and rising -
    # only into expected solar surplus. Left to itself the heat only falls
    # within a run.
    zone_auto_adaptive: bool = False
    # Whether the heat pump is serving the zone right now, the space-heating
    # counterpart of boiler_on_current.
    space_on_current: bool = False
    # How long that run has served the zone since the compressor started it
    # there (hours): it goes on for the floor's minimum runtime, as one the
    # plan starts does (see MPCOptimizer._zone_held). 0 without one, and for
    # a run the tank handed over, which may run a single step.
    space_elapsed_hours: float = 0.0
    # How long ago hot water handed over the floor run under way (hours), None
    # for any other and once it has defrosted since: its defrost is still to
    # come (see HeatPumpCOPModel.start_defrost_max).
    space_handover_hours: float | None = None
    # Whether the zone is cooled rather than heated: the heat pump serves the
    # floor in the one mode it is set to (see HeatPumpConfig.mode).
    zone_cooling: bool = False
    # While cooling, the coldest the thermal mass may become per step (deg C):
    # the dew point above the floor as forecast (see features.dew_point) plus a
    # margin (see BuildingConfig.dew_point_margin). Empty bounds nothing.
    zone_mass_minimum_c: tuple[float, ...] = ()
    # While cooling, the coldest the supply may be per step (deg C): the dew
    # point where uninsulated pipes carry it (see
    # BuildingConfig.insulated_pipes). Empty leaves the supply to the floor
    # and the compressor.
    zone_supply_minimum_c: tuple[float, ...] = ()
    # The local calendar day each step lies in (any number that differs
    # between days), and whether the tank was heated earlier today: while
    # cooling, a day's cooling comes before its hot water (see
    # MPCOptimizer._add_space_heating), empty ordering nothing; while heating,
    # the days the zone's hand-over to the tank is searched in (see
    # MPCOptimizer._solve_with_zone).
    zone_local_day: tuple[int, ...] = ()
    dhw_earlier_today: bool = False
    # How long the compressor run under way has lasted (hours); 0 without one,
    # also while the booster finishes the tank with the compressor off.
    compressor_elapsed_hours: float = 0.0
    # How long ago the last defrost in the DHW run under way ended (hours), 0
    # while one lasts; None without one. The compressor rises again from it
    # (see MPCOptimizer._tank_setting).
    defrost_ended_hours: float | None = None
    # Whether the zone handed that run over, the compressor running on from
    # the floor into the tank: at speed already, it is on no ramp - as a
    # hand-over the plan makes (see MPCOptimizer._tank_setting).
    compressor_handed_over: bool = False
    # The tank's two sensors just before the DHW run under way began (deg C),
    # None without one: while it heats, the sensors lag the heat already in
    # the tank, and the plan starts from what the run has put in since instead
    # (see MPCOptimizer._initial_temperature).
    run_start_temp_top: float | None = None
    run_start_temp_bottom: float | None = None
    # The tank's surroundings then (deg C), which the cold layer is read
    # against: the sensor in the unit warms ~3 K over a run (21 Oct 2026: 21.0
    # to 24.5 degC). None takes ambient_temperature.
    run_start_ambient_c: float | None = None
    # The heat the DHW run under way has carried to the tank so far, as its
    # calorimetry measures it (J, see BoilerThermalIdentifier.prepare); None
    # without a measurement, and the plan's own ramp and heat input stand in.
    run_heat_j: float | None = None
    # What is left of the running quarter (hours): the plan starts from the
    # state now, so its first step runs from now to that quarter's end and
    # every step after it is a whole quarter again. None is a whole step. A
    # whole first step started at the quarter's beginning counted its elapsed
    # part twice - heat already in the tank now, and a whole quarter more
    # (real data, 30 Sep: a plan made 13 minutes into a quarter put the tank
    # 6 K above what the quarter's end measured, and ended its run 8 minutes
    # early) - and let a run it starts now heat the whole quarter.
    first_step_hours: float | None = None
    # How long ago the last run ended (hours), 0 while heating - no new run
    # starts until MPCConfig.heat_pump_min_off_steps have passed since then.
    idle_elapsed_hours: float = 0.0
    # The previous plan at this plan's steps: whether it heated the tank and
    # served the zone (1/0), the solve's starting point (see
    # MPCOptimizer.solve). Empty starts the solve cold.
    previous_tank_on: tuple[int, ...] = ()
    previous_space_on: tuple[int, ...] = ()
    # How long ago a plan started the tank or the zone without the heat pump
    # having taken it up yet (hours), None for no such start: it counts as
    # made, so putting it off costs another (see MPCOptimizer._build_model).
    tank_given_hours: float | None = None
    space_given_hours: float | None = None
    # The cold mains water a draw lets in (deg C; see
    # physics.mains_water_temperature_c): what taps can cool the tank to at
    # most. None leaves the tap forecast as it is.
    mains_water_temperature: float | None = None
    # The top sensor's highest since the last DHW run ended (deg C): the hot
    # water that run stirred the tank to, before draws or the standing loss
    # took the top below it - read off with the sensors where the front lies
    # (see MPCOptimizer.sensor_temperatures). None without a rest to read it
    # from.
    hot_water_c: float | None = None
    # What a kWh costs from the grid and brings in exported per step (EUR/kWh):
    # a high and low tariff or dynamic prices. Empty uses MPCConfig's flat ones.
    import_price_eur_per_kwh: tuple[float, ...] = ()
    export_price_eur_per_kwh: tuple[float, ...] = ()


@dataclass(frozen=True)
class MPCResult:
    schedule: tuple[int, ...]
    temperatures: tuple[float, ...]
    # The electrical power (W) assumed for each step, averaged over the step
    # (a partly used last step of a run draws only for its part) - from
    # the calibrated COP model where available, otherwise the flat
    # boiler_electrical_power_w fallback (see
    # MPCOptimizer._electrical_power_w) - reported alongside the schedule so
    # StateManager.update_schedule() can log the actual assumed consumption
    # per step, not a single flat number.
    electrical_power_w: tuple[float, ...]
    # Planned heat into the tank per step (W), by either source.
    heat_w: tuple[float, ...]
    objective_value: float
    termination_condition: str
    # Space heating, empty when none was planned: whether the heat pump serves
    # the zone in each step, the heat it delivers there (W), and the zone
    # temperature that results.
    space_schedule: tuple[int, ...] = ()
    space_heat_w: tuple[float, ...] = ()
    zone_temperatures: tuple[float, ...] = ()
    # The slab under the thermostat's room the plan heats (deg C): the thermal
    # mass the floor's heat lands in, as planned rather than left alone.
    zone_mass_temperatures: tuple[float, ...] = ()
    # The pump's flow through the loops a run goes through each step (L/min,
    # see MPCInput.zone_loop_flows), None without those flows.
    zone_floor_flow_lpm: tuple[float | None, ...] = ()
    # The supply each step runs the floor at (deg C), NaN where it does not:
    # the heat pump's own curve while heating, the plan's choice while cooling
    # - the setpoint to give it. Empty without a space-heating model.
    space_supply_c: tuple[float, ...] = ()
    # The least heat each step's run moves (W, see MPCOptimizer.least_heat_w),
    # and a cold floor's excess over it after a start - what the heat pump
    # gives at the bias that asks for its least. Empty without a space-heating
    # model.
    space_least_heat_w: tuple[float, ...] = ()
    # The most heat each step's run can move (W): the compressor's own output
    # at its outdoor temperature (see BoilerThermalModel.heat_at). Empty
    # without a space-heating model.
    space_most_heat_w: tuple[float, ...] = ()
    # The electricity the zone's plan draws per step (W), positive either way:
    # its heat, taken or given, over the COP.
    space_electrical_w: tuple[float, ...] = ()
    # The plan's electricity over the horizon exactly as its objective prices
    # it (kWh): the whole draw, and the part expected from the grid over the
    # solar scenarios. The rest is own sun.
    electricity_kwh: float = 0.0
    grid_kwh: float = 0.0
    # The whole draw per step (kWh), summing to electricity_kwh: a block's
    # share in proportion to the power each of its steps draws.
    electricity_step_kwh: tuple[float, ...] = ()
    # The most the zone ends below its comfort band's minimum where a plan
    # could still change it (K, the zone's slack): more heat than the plan
    # gives would have held it.
    zone_below_band_k: float = 0.0
    # The same of the tank, below its target by more than the band it is given
    # (K, see MPCConfig.tank_target_band_k).
    tank_below_band_k: float = 0.0
