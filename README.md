# Home Optimizer

A Home Assistant addon that learns your home's thermal behavior and uses model
predictive control to schedule your heat pump around solar production and electricity
prices.

> ⚠️ **Work in Progress**
>
> This project is currently under development and should be considered experimental.
> Features, configuration, and API endpoints may change at any time. It is not yet
> recommended for production use.

## Features

- **Smart scheduling** – plans heating, cooling and hot water a day ahead at the
  lowest cost while keeping every room comfortable
- **Solar first** – shifts runs to hours with your own solar power
- **Dynamic prices** – runs when electricity is cheap, with a price forecast beyond
  the published prices
- **COP aware** – heats in the warmest hours at the lowest water temperature,
  where the heat pump is most efficient
- **Knows your house** – learns its thermal mass, sun through the windows and how
  fast it cools, so it stores heat in the floor when it's cheap or sunny
- **Solar power steering** – raises the heat pump's output to use surplus solar
  power instead of exporting it (auto-adaptive bias)
- **Fewer compressor starts** – combines hot water and heating in one run, for a
  longer heat pump life
- **Safe cooling** – keeps the floor above the dew point, so it never condenses
- **Hot water when you need it** – learns when you use hot water and heats the
  tank just in time
- **Self-learning** – learns your house, tank, heat pump and household from
  history and recalibrates every night
- **Cost insight** – today's and tomorrow's cost and energy as sensors in Home
  Assistant
- **Plug and play** – a ready-made blueprint controls the heat pump and
  thermostats, with a dry run to try it first
- **Web dashboard** – charts of the plan against what really happened

## Requirements

Home Optimizer requires the [InfluxDB addon](https://github.com/vistalba/addon-influxdb)
for Home Assistant to store and retrieve historical sensor data used for training and
optimization.

## Home Assistant Setup

Add the following configurations to your Home Assistant `configuration.yaml` to enable
communication and prepare the required forecast sensors.

### 1. REST Command

This command allows Home Assistant to send automations and payloads to the Home
Optimizer API.

```yaml
rest_command:
  home_optimizer_api:
    url: "http://127.0.0.1:8099/api/{{ endpoint }}"
    method: POST
    headers:
      content-type: "application/json"
    payload: "{{ payload }}"
```

### 2. Open-Meteo Forecast (REST Sensor)

This sensor fetches 15-minute interval weather metrics (irradiance, temperature,
humidity
and wind) from the Open-Meteo API.

```yaml
rest:
  - resource: "https://api.open-meteo.com/v1/forecast\
      ?latitude=YOUR_LATITUDE\
      &longitude=YOUR_LONGITUDE\
      &tilt=YOUR_TILT\
      &azimuth=YOUR_AZIMUTH\
      &minutely_15=\
        temperature_2m,\
        relative_humidity_2m,\
        dew_point_2m,\
        global_tilted_irradiance,\
        direct_radiation,\
        diffuse_radiation,\
        wind_speed_10m\
      &forecast_days=2\
      &timezone=UTC"
    scan_interval: 1800
    sensor:
      - name: "Open-Meteo Forecast"
        unique_id: open_meteo_forecast
        value_template: "{{ now() }}"
        device_class: timestamp
        json_attributes_path: "$.minutely_15"
        json_attributes:
          - time
          - temperature_2m
          - relative_humidity_2m
          - dew_point_2m
          - global_tilted_irradiance
          - direct_radiation
          - diffuse_radiation
          - wind_speed_10m
```

### 3. Solcast PV Forecast (Template Sensor)

This sensor aggregates the Solcast today and tomorrow forecasts.

```yaml
template:
  - sensor:
      - name: "Solcast PV Forecast"
        unique_id: solcast_pv_forecast
        device_class: timestamp
        state: "{{ states('sensor.solcast_pv_forecast_api_last_polled') }}"
        attributes:
          time: >
            {% set forecast =
              state_attr('sensor.solcast_pv_forecast_forecast_today', 'detailedForecast')
              + state_attr('sensor.solcast_pv_forecast_forecast_tomorrow', 'detailedForecast')
            %}
            {{ forecast 
              | map(attribute='period_start') 
              | map('as_timestamp') 
              | map('timestamp_custom', '%Y-%m-%dT%H:%M:%S%z')
              | list 
            }}
          pv_estimate: >
            {% set forecast =
              state_attr('sensor.solcast_pv_forecast_forecast_today', 'detailedForecast')
              + state_attr('sensor.solcast_pv_forecast_forecast_tomorrow', 'detailedForecast')
            %}
            {{ forecast 
              | map(attribute='pv_estimate') 
              | map('multiply', 1000.0) 
              | list 
            }}
          pv_estimate10: >
            {% set forecast =
              state_attr('sensor.solcast_pv_forecast_forecast_today', 'detailedForecast')
              + state_attr('sensor.solcast_pv_forecast_forecast_tomorrow', 'detailedForecast')
            %}
            {{ forecast 
              | map(attribute='pv_estimate10') 
              | map('multiply', 1000.0) 
              | list 
            }}
          pv_estimate90: >
            {% set forecast =
              state_attr('sensor.solcast_pv_forecast_forecast_today', 'detailedForecast')
              + state_attr('sensor.solcast_pv_forecast_forecast_tomorrow', 'detailedForecast')
            %}
            {{ forecast
              | map(attribute='pv_estimate90')
              | map('multiply', 1000.0) 
              | list 
            }}
```

### 4. Dynamic Prices (Template Sensor)

With a dynamic contract, this sensor lists the prices published by the
[EPEX Spot](https://github.com/brambo123/ha_epex_spot) integration.

```yaml
template:
  - sensor:
      - name: "Epex Energy Prices"
        unique_id: epex_energy_prices
        state: "{{ states('sensor.epex_spot_data_import_price') }}"
        attributes:
          time: >
            {{ state_attr('sensor.epex_spot_data_import_price', 'data')
              | map(attribute='start_time')
              | map('as_timestamp')
              | map('timestamp_custom', '%Y-%m-%dT%H:%M:%S%z')
              | list
            }}
          import: >
            {{ state_attr('sensor.epex_spot_data_import_price', 'data')
              | map(attribute='price_per_kwh')
              | list
            }}
          export: >
            {{ state_attr('sensor.epex_spot_data_export_price', 'data')
              | map(attribute='price_per_kwh')
              | list
            }}
```

### 5. InfluxDB Integration

Configure the InfluxDB integration in Home Assistant.

See the [InfluxDB documentation](https://www.home-assistant.io/integrations/influxdb/)
for configuration.

```yaml
influxdb:
  host: f6484555-influxdb-vistalba
  port: 8086
  database: home_assistant
  username: YOUR_USERNAME
  password: YOUR_PASSWORD
  include:
    entities:
      - sensor.solcast_pv_forecast
      - sensor.open_meteo_forecast
      - sensor.epex_energy_prices
      - ...
```

## Endpoints

### Config API

The `/api/config` endpoint is called from a Home Assistant automation using a
`rest_command`. It registers the Home Assistant sensor mappings for later use by the
training and optimization endpoints.

Example automation action:

```yaml
actions:
  - action: rest_command.home_optimizer_api
    data:
      endpoint: config
      payload: |
        {{ {
          "solar": "sensor.pv_output",
          "grid": "sensor.p1_meter_power",
          "heat_pump": {
            "auto_adaptive": true,
            "mode": "select.ecodan_heatpump_ca09ec_gekozen_werking_mode",
            "state": "sensor.ecodan_heatpump_ca09ec_status_bedrijf",
            "power": "sensor.warmtepomp_geschat_vermogen",
            "supply_temperature": "sensor.ecodan_heatpump_ca09ec_aanvoer_temp",
            "return_temperature": "sensor.ecodan_heatpump_ca09ec_retour_temp",
            "outdoor_temperature": "sensor.ecodan_heatpump_ca09ec_buiten_temp",
            "flow_setpoint": "sensor.ecodan_heatpump_ca09ec_zone_1_flow_setpoint_waarde",
            "coil_temperature": "sensor.ecodan_heatpump_ca09ec_buitenunit_vloeistofleiding_1",
            "flow": "sensor.ecodan_heatpump_ca09ec_flow_waarde",
            "compressor_frequency": "sensor.ecodan_heatpump_compressor_frequentie",
            "booster": "binary_sensor.ecodan_heatpump_ca09ec_status_booster_heater", 
            "defrost": "binary_sensor.ecodan_heatpump_ca09ec_status_defrost",
            "boiler": {
              "setpoint": "sensor.ecodan_heatpump_ca09ec_sww_setpoint_waarde",
              "top_temperature": "sensor.ecodan_heatpump_ca09ec_sww_2e_temp_sensor",
              "bottom_temperature": "sensor.ecodan_heatpump_ca09ec_sww_huidige_temp",
              "ambient_temperature": "sensor.ecodan_heatpump_ca09ec_zone_1_ruimte_temp",
              "volume": 200,
              "target_temperature": [
                ["18:00", 45.0],
                ["19:00", 10.0]
              ],
              "legionella": {
                "temperature": 60.0,
                "interval": 14
              }
            }
            "states": {
              "off": "Uit", 
              "dhw": "SWW", 
              "heating": "Verwarmen", 
              "cooling": "Koelen"
            },
          },
          "building": {
            "thermostat": {
              "temperature": "sensor.danfoss_15_temperature",
              "setpoint": ["climate.danfoss_icon_woonkamer", "temperature"]
            },
            "target_temperature": {
              "heating": [
                ["17:00", 20.0, 0.5, 0.5],
                ["22:00", 19.0, 0.5, 1.5]
              ],
              "cooling": [
                ["00:00", 24.0, 2.0, 1.0]
              ]
            },
            "comfort_weight": 0.5,
            "rest_temperature": 19.0,
            "rest_idle_temperature": 15.0,
            "rooms": [
              [6.0, "sensor.danfoss_0_temperature", "climate.danfoss_icon_badkamer"],
              [10.0, "sensor.danfoss_1_temperature", "climate.danfoss_icon_slaapkamer_voor"],
              [19.0, "sensor.danfoss_2_temperature", "climate.danfoss_icon_slaapkamer_groot"],
              [7.0, "sensor.danfoss_3_temperature", "climate.danfoss_icon_slaapkamer_achter"],
              [42.0, "sensor.danfoss_15_temperature", "climate.danfoss_icon_woonkamer"]
            ],
            "ceiling_height": 2.6,
            "south_glazing": [
              [6.5, ["cover.woonkamer", "current_position"], 20.0, true, [2.4, 2.4]],
              [0.9, ["cover.slaapkamer_groot_1", "current_position"]],
              [0.9, ["cover.slaapkamer_groot_2", "current_position"]],
              [0.9, ["cover.slaapkamer_achter_3", "current_position"]]
            ],
            "facade_azimuth": 155.0,
            "insulated_pipes": false,
            "dhw_after_cooling": true,
            "dew_point_margin": 1.0,
            "dew_points": [
              "sensor.xiaomi_sensor_1_condensatie_temperatuur", 
              "sensor.xiaomi_sensor_2_condensatie_temperatuur"
            ]
          },
          "prices": {
            "import": {
              "weekdays": [
                ["07:00", 0.213], 
                ["23:00", 0.225]
              ],
              "weekend": 0.225
            },
            "export": {
              "weekdays": [
                ["07:00", 0.077], 
                ["23:00", 0.089]
              ],
              "weekend": 0.089
            }
          },
          "forecast": {
            "solcast": "sensor.solcast_pv_forecast",
            "open_meteo": "sensor.open_meteo_forecast"
          },
          "presence": [
            "device_tracker.iphone_gerjan",
            "device_tracker.phone_partner"
          ]
        } | to_json }}
```

### Calibrate API

The `/api/calibrate` endpoint is called from a Home Assistant automation using a
`rest_command`.

Example automation action:

```yaml
actions:
  - action: rest_command.home_optimizer_api
    data:
      endpoint: calibrate
      payload: |
        {{ {
          "days": 365,
        } | to_json }}
```

### Update API

The `/api/update` endpoint is called from a Home Assistant automation using a
`rest_command`.

Example automation action:

```yaml
actions:
  - action: rest_command.home_optimizer_api
    data:
      endpoint: update
      payload: |
        {{ {} | to_json }}
```

### Optimize API

The `/api/optimize` endpoint is called from a Home Assistant automation using a
`rest_command`.

Example automation action:

```yaml
actions:
  - action: rest_command.home_optimizer_api
    data:
      endpoint: optimize
      payload: |
        {{ {
          "steps": 192
        } | to_json }}
```

## Sensors

Home Optimizer writes the following entities to Home Assistant:

| Entity                                                    | Description                                                                                |
|-----------------------------------------------------------|--------------------------------------------------------------------------------------------|
| `binary_sensor.home_optimizer_dhw_status`                 | `on` while the current quarter hour is planned to heat DHW                                 |
| `sensor.home_optimizer_dhw_start`                         | Start of the next planned DHW run (`unknown` if none)                                      |
| `sensor.home_optimizer_dhw_setpoint`                      | DHW setpoint (°C) for that run (`unknown` if none)                                         |
| `sensor.home_optimizer_dhw_soc`                           | DHW tank state of charge (%)                                                               |
| `binary_sensor.home_optimizer_zone_status`                | `on` while the current quarter hour is planned to heat or cool the zone                    |
| `sensor.home_optimizer_zone_start`                        | Start of the zone run under way or the next one planned (`unknown` if none)                |
| `sensor.home_optimizer_zone_setpoint`                     | Room temperature (°C) that run heats or cools to (`unknown` if none)                       |
| `sensor.home_optimizer_zone_rest_setpoint`                | Other rooms' thermostats' setpoint (°C)                                                    |
| `sensor.home_optimizer_zone_supply`                       | Supply setpoint (°C) while a zone run is under way (`unknown` otherwise)                   |
| `sensor.home_optimizer_zone_bias`                         | Auto-adaptive setpoint bias (°C) for the heat pump, only with `heat_pump.auto_adaptive` on |
| `sensor.home_optimizer_defrosts_{today,tomorrow}`         | Defrosts of the day, a whole count: today measured since midnight plus those the plan expects, tomorrow expected; attributes `measured` and `planned` (the two parts, whole), `frost_hours` (hours the coil is expected to frost), `frost_percentage` (that share of the planned running time) and `defrost_heat_kwh` (heat the defrosts take back) |
| `sensor.home_optimizer_cost_{today,tomorrow}`             | Electricity cost of the day (EUR)                                                          |
| `sensor.home_optimizer_heat_pump_energy_{today,tomorrow}` | Heat pump electricity of the day (kWh)                                                     |
| `sensor.home_optimizer_baseload_energy_{today,tomorrow}`  | Electricity of the rest of the house of the day (kWh)                                      |
| `sensor.home_optimizer_grid_energy_{today,tomorrow}`      | Net grid import of the day (kWh): import minus export, negative when exporting more        |

The day sensors' `today` is measured up to now and planned for the rest of the day,
`tomorrow` is planned.

## Blueprints

The [Home Optimizer MPC](blueprints/home_optimizer.yaml) blueprint acts
on these sensors: it handles the DHW and zone schedule.

1. In Home Assistant go to **Settings → Automations & scenes → Blueprints → Import
   blueprint** and paste
   `https://github.com/gerjanvdbosch/addon-home-optimizer/blob/main/blueprints/home_optimizer_mpc.yaml`.
2. Create an automation from it and select your entities. Adjust the time windows and
   temperatures if needed.

To update, re-import the blueprint from the same page.

## Development

To run Home Optimizer locally:

  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -e ".[dev]"
  ./run.sh
```
