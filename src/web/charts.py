import math
from datetime import datetime, timedelta, timezone
from statistics import mean

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from domain.config import HeatPumpStates
from domain.mpc import MPCConfig
from domain.state import (
    Schedule,
    SeriesPoint,
    State,
)
from domain.time import local_day_start, on_steps, to_local_time

BACKGROUND = "#2b2b2b"


def panel_legend(row: int) -> str:
    """The legend beside the panel's own title, as plotly numbers them."""

    return "legend" if row == 1 else f"legend{row}"


def add_series(
    fig: go.Figure,
    name: str,
    points: list,
    line: dict | None = None,
    legendgroup: str | None = None,
    showlegend: bool = True,
    visible: str | None = None,
    decimal: int | None = 0,
    unit: str | None = "",
    row: int | None = None,
    col: int | None = None,
    connectgaps: bool = True,
    hoverinfo: str | list[str] | None = None,
) -> None:
    if line is None:
        line = dict(width=2)

    fig.add_trace(
        go.Scatter(
            x=[to_local_time(p.time) for p in points],
            y=[p.value for p in points],
            mode="lines",
            name=name,
            line=line,
            legend=panel_legend(row),
            legendgroup=legendgroup,
            showlegend=showlegend,
            visible=visible,
            connectgaps=connectgaps,
            hoverinfo=hoverinfo,
            # Per point: plotly leaves hoverinfo aside where there is a template.
            hovertext=(
                [f"{p.value:.{decimal}f} {unit}" for p in points]
                if isinstance(hoverinfo, list)
                else None
            ),
            hovertemplate=(
                None
                if hoverinfo
                else f"%{{y:.{decimal}f}} {unit}<extra>%{{fullData.name}}</extra>"
            ),
        ),
        row=row,
        col=col,
    )


def broken_between_runs(points: list, step: timedelta) -> list:
    """Points that exist only while something runs, with a gap (NaN) a step
    after each run ends, so a line drawn through them stops there rather than
    bridging the time nothing ran."""

    broken = []

    for previous, point in zip([None, *points], points, strict=False):
        if previous is not None and point.time - previous.time > step:
            broken.append(SeriesPoint(time=previous.time + step, value=float("nan")))
        broken.append(point)

    return broken


def above(points: list[SeriesPoint], level: float) -> list[SeriesPoint]:
    """The stepped line's stretches above a level, to draw over it: a gap (NaN)
    after every point that is not. Those points stay, unseen: pointed at, the
    tooltip otherwise took the nearest one above."""

    stretches = []

    for point in points:
        stretches.append(point)

        if point.value <= level:
            after = point.time + timedelta(seconds=1)
            stretches.append(SeriesPoint(time=after, value=float("nan")))

    return stretches


def on_clock(points: list) -> list:
    """The points whose local clock time runs on from the last one's. Plotly's
    time axis has no time zone: when the clocks go back, an hour's clock times
    come twice, and a line through both ran back over itself. That hour is
    drawn once, as first read."""

    kept = []

    for point in points:
        clock = to_local_time(point.time).replace(tzinfo=None)

        if not kept or clock > kept[-1][0]:
            kept.append((clock, point))

    return [point for _, point in kept]


def handed_over(schedule: Schedule) -> list[SeriesPoint]:
    """The heat pump's planned power, the quarter the tank's block ends in with
    the zone's run planned from the next as it is run: the tank's part, then
    the zone for the rest of the quarter (see Optimization.publish_zone). The
    plan serves one demand per quarter, which left the rest of that quarter
    idle, a dip the heat pump does not make. The tank's part is its heat over
    the quarter before's, which it ran in full; the zone's power is its
    first quarter's. Heating only: cooling stops between the two."""

    power = schedule.heat_pump.power
    heat = {p.time: p.value for p in schedule.heat_pump.heat}
    tank = {p.time: p.value for p in schedule.heat_pump.boiler.on}
    zone = {p.time: p.value for p in schedule.building.on}
    drawn = list(power)

    for i in range(1, len(power) - 1):
        before, now, after = (power[j].time for j in (i - 1, i, i + 1))

        if not (
            tank.get(now)
            and not tank.get(after)
            and zone.get(after)
            and not zone.get(now)
            and heat.get(after, 0.0) > 0.0
        ):
            continue

        share = (
            min(heat.get(now, 0.0) / heat[before], 1.0)
            if tank.get(before) and heat.get(before, 0.0) > 0.0
            else 1.0
        )
        drawn[i] = SeriesPoint(
            time=now, value=power[i].value + (1.0 - share) * power[i + 1].value
        )

    return drawn


def spans(changes: list[SeriesPoint], end: datetime) -> list[tuple]:
    """(start, end, value) of each change's value, held until the next change
    and the last until `end`."""

    ends = [p.time for p in changes[1:]] + [end]

    return [
        (p.time, until, p.value)
        for p, until in zip(changes, ends, strict=False)
        if until > p.time
    ]


def joined(measured: list, planned: list) -> list:
    """One line of both: the measured points, then the planned ones after the
    last of them."""

    if not measured:
        return planned

    return measured + [p for p in planned if p.time > measured[-1].time]


def read_at(points: list[SeriesPoint], updated: datetime) -> list[SeriesPoint]:
    """Each ended quarter's last reading at the quarter's end, when it was
    read. InfluxDB labels the quarter at its start (see
    StateManager._dataset), where a heating tank was drawn a quarter early -
    flat through the running quarter, and then jumping to the plan. The
    running quarter is left to the plan, as in ended(): drawn at the update
    it put a point between the quarters, and the line bent there."""

    quarter = timedelta(hours=MPCConfig().step_hours)

    return [
        SeriesPoint(time=p.time + quarter, value=p.value)
        for p in ended(points, updated)
    ]


def in_quarters(half_hours: list[SeriesPoint]) -> list[SeriesPoint]:
    """Solcast's half hours on the plan's quarters, as the plan takes them."""

    if not half_hours:
        return []

    times = pd.DatetimeIndex([p.time for p in half_hours])
    quarters = on_steps(
        pd.Series([p.value for p in half_hours], index=times),
        timedelta(hours=MPCConfig().step_hours),
    )

    return [SeriesPoint(time=time, value=value) for time, value in quarters.items()]


def ended(points: list[SeriesPoint], updated: datetime) -> list[SeriesPoint]:
    """Only the quarters that had ended at the update. The running quarter's
    mean covers only its first minutes, and a power sensor that has not
    reported yet in it is filled with 0 (see StateManager._dataset): a run
    that had just started was drawn at 0 W for that quarter, in place of the
    plan, which does cover it."""

    quarter = timedelta(hours=MPCConfig().step_hours)

    return [p for p in points if p.time + quarter <= updated]


def dashboard_chart(state: State, states: HeatPumpStates | None = None) -> str:
    # Each panel's height in pixels, and the gap between them, which holds the
    # title and the legend of the one below. The margin holds the first one's.
    panels_px = [160, 120, 120, 120]
    gap_px = 37
    margin = dict(l=50, r=20, t=80, b=50, autoexpand=False)
    plot_px = sum(panels_px) + gap_px * (len(panels_px) - 1)
    fig = make_subplots(
        rows=len(panels_px),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=gap_px / plot_px,
        subplot_titles=[
            f"<b>{title}</b>"
            for title in ("Power (W)", "Price (€/kWh)", "Zone (°C)", "Boiler (°C)")
        ],
        row_heights=panels_px,
    )

    # Exactly today and tomorrow in local time. Points outside are dropped, not
    # just scrolled out of view: plotly's y autorange would otherwise still
    # scale to them (e.g. a baseload prediction running past tomorrow).
    now = datetime.now(timezone.utc)
    window_start = local_day_start(now)
    window_end = local_day_start(now, days=2)

    quarter = timedelta(hours=MPCConfig().step_hours)

    def planned(on: list[SeriesPoint]) -> list[tuple]:
        """The plan's runs from the update on, consecutive quarters as one."""

        changes = [p for i, p in enumerate(on) if i == 0 or p.value != on[i - 1].value]

        return [
            (max(start, state.updated), end)
            for start, end, value in spans(
                changes, on[-1].time + quarter if on else now
            )
            if value and end > state.updated
        ]

    tank_runs = planned(state.schedule.heat_pump.boiler.on)
    zone_runs = planned(state.schedule.building.on)
    # Uncertain, so dashed: the prices from where they are forecast, the rest from
    # the day after the next compressor cycle on (the tank's and the zone's runs in
    # it on end), as every replan moves it.
    cycle_end = None

    for start, end in sorted(tank_runs + zone_runs):
        if cycle_end is None or start <= cycle_end:
            cycle_end = max(end, cycle_end or end)

    day_after = local_day_start(cycle_end, days=1) if cycle_end else window_end
    uncertain = {2: state.prices.forecast_from or window_end}

    def in_window(points: list) -> list:
        return on_clock([p for p in points if window_start <= p.time < window_end])

    def series(name: str, points: list, line: dict, row: int, **kwargs) -> None:
        points = in_window(points)
        # By panel: more than one has a "Temp".
        kwargs = {"legendgroup": f"{name} {row}", **kwargs}
        add_series(fig, name, points, line=line, row=row, **kwargs)
        since = uncertain.get(row, day_after)
        later = [p for p in points if p.time >= since]

        # Dotted already: a wanted temperature, which is certain, or Solcast's.
        if not later or "dash" in line:
            return

        # Gaps in the line rather than a second, dashed one: pointed at near
        # where the two join, each gave its own value.
        add_series(
            fig,
            name,
            later,
            line=line
            | dict(color=BACKGROUND, width=line["width"] + 1, dash="4px,10px"),
            row=row,
            **kwargs | {"showlegend": False, "hoverinfo": "skip"},
        )

    def band(
        lower: list,
        upper: list,
        fillcolor: str,
        legendgroup: str,
        row: int,
        edge_line: dict | None = None,
    ) -> None:
        """The area between two series, toggled with the line it belongs to
        and left out of the hover."""

        for points, fill in ((lower, None), (upper, "tonexty")):
            points = in_window(points)
            fig.add_trace(
                go.Scatter(
                    x=[to_local_time(p.time) for p in points],
                    y=[p.value for p in points],
                    mode="lines",
                    line=edge_line or dict(width=0),
                    fill=fill,
                    fillcolor=fillcolor,
                    showlegend=False,
                    legendgroup=legendgroup,
                    hoverinfo="skip",
                ),
                row=row,
                col=1,
            )

    band(
        in_quarters(state.forecast.solcast.p10),
        in_quarters(state.forecast.solcast.p90),
        fillcolor="rgba(255, 161, 90, 0.08)",
        legendgroup="solar",
        row=1,
    )

    series(
        "Solcast",
        in_quarters(state.forecast.solcast.p50),
        line=dict(
            width=1, color="rgba(255, 161, 90, 0.45)", dash="dot", shape="spline"
        ),
        legendgroup="solar",
        showlegend=False,
        unit="W",
        row=1,
        col=1,
    )

    series(
        "Solar",
        joined(state.measurements.solar, state.predictions.solar),
        line=dict(width=1.5, color="#FFA15A", shape="spline"),
        legendgroup="solar",
        unit="W",
        row=1,
        col=1,
    )

    series(
        "Baseload",
        joined(state.measurements.baseload, state.predictions.baseload),
        unit="W",
        row=1,
        col=1,
        line=dict(width=1, color="rgba(239, 85, 59, 0.5)", shape="spline"),
        legendgroup="baseload",
    )

    series(
        "Heat pump",
        joined(
            ended(state.measurements.heat_pump.power, state.updated),
            handed_over(state.schedule),
        ),
        unit="W",
        row=1,
        col=1,
        line=dict(width=2, color="#AB63FA", shape="hv"),
    )

    # Red where it is dearer than the two days' mean, dotted, to the cent. A fixed
    # tariff never is.
    # Not muted: that reads as a price not known yet.
    drawn = in_window(state.prices.import_)
    varies = len({p.value for p in drawn}) > 1
    average = round(mean(p.value for p in drawn), 2) if varies else math.inf
    # The tooltip reads each quarter off the line in its own colour.
    cheap = ["none" if p.value > average else "text+name" for p in drawn]

    def price(name: str, points: list, color: str, width: float, **kwargs) -> None:
        # Stepped: a price holds over its quarter hour.
        line = dict(width=width, color=color, shape="hv")
        series(name, points, line, row=2, col=1, unit="€/kWh", decimal=3, **kwargs)

    price("Import", drawn, "#00CC96", 1.5, hoverinfo=cheap)

    if varies:
        series(
            "Average",
            [SeriesPoint(time=p.time, value=average) for p in (drawn[0], drawn[-1])],
            line=dict(width=1, color="rgba(255, 255, 255, 0.3)", dash="dot"),
            legendgroup="Import 2",
            showlegend=False,
            hoverinfo="skip",
            row=2,
            col=1,
        )
        dear = above(drawn, average)
        price(
            "Import",
            dear,
            "#EF553B",
            1.5,
            connectgaps=False,
            showlegend=False,
            hoverinfo=["text+name" if p.value > average else "none" for p in dear],
        )

    # After both of Import's lines: the tooltip lists them as drawn.
    price("Export", state.prices.export, "#8C9BAB", 1, visible="legendonly")

    # The comfort band the plan keeps the thermostat's room in, a shade off
    # the background: hard at its edges, the wanted temperature dotted in the
    # room's colour within it.
    # Straight between the quarters, not stepped: a change slopes over the
    # quarter before its time and holds from that time, as set.
    band(
        state.schedule.building.minimum_temperature,
        state.schedule.building.maximum_temperature,
        fillcolor="rgba(255, 255, 255, 0.03)",
        legendgroup="zone",
        row=3,
        edge_line=dict(width=0.5, color="rgba(255, 255, 255, 0.2)"),
    )

    # The slab under the thermostat's room, as the filter infers it. No sensor
    # measures this, so unlike the room it shows something the other lines
    # cannot: it lags the room by hours and swings less, which is the storage
    # an MPC would be charging.
    series(
        "Thermal mass",
        state.predictions.thermal_mass,
        row=3,
        col=1,
        line=dict(width=1, color="#E58606", shape="spline"),
        unit="°C",
        decimal=2,
    )

    series(
        "Target",
        state.schedule.building.target_temperature,
        row=3,
        col=1,
        line=dict(width=1, color="rgba(254, 203, 82, 0.5)", dash="dot"),
        legendgroup="zone",
        unit="°C",
        decimal=1,
    )

    # The thermostat's room, which comfort is set in and the plan is judged
    # on: measured, then where the plan takes it (see zone_observation).
    series(
        "Temp",
        joined(
            state.measurements.building.zone_temperature,
            state.schedule.building.temperatures,
        ),
        row=3,
        col=1,
        line=dict(width=2, color="#FECB52", shape="spline"),
        unit="°C",
        decimal=2,
    )

    # What a cooled floor, and uninsulated pipes, must stay above: measured,
    # then as the plan forecast it.
    series(
        "Dew point",
        joined(state.measurements.building.dew_point, state.predictions.dew_point),
        row=3,
        col=1,
        line=dict(width=1, color="#636EFA", shape="spline"),
        visible="legendonly",
        unit="°C",
        decimal=1,
    )

    # The supply measured while water flowed (heating, the tank, cooling),
    # then the one the plan runs the floor at - while cooling, the setpoint it
    # would give the heat pump - only while a run holds it. A temperature, so
    # a line; straight, as a spline would overshoot a tank run's jump.
    series(
        "Supply",
        broken_between_runs(
            joined(
                state.measurements.heat_pump.supply_temperature,
                state.schedule.building.supply,
            ),
            timedelta(hours=MPCConfig().step_hours),
        ),
        row=3,
        col=1,
        line=dict(width=1, color="#AB63FA", shape="linear"),
        visible="legendonly",
        unit="°C",
        decimal=1,
        connectgaps=False,
    )

    series(
        "Outside",
        state.forecast.open_meteo.temperature,
        row=3,
        col=1,
        line=dict(width=1, color="#8C9BAB"),
        visible="legendonly",
        unit="°C",
        decimal=1,
    )

    # The tank as the optimizer plans from it (see BoilerMeasurement.
    # temperature), then as planned: one "Temp" line. The two
    # sensors are drawn beside it, measured and then as planned: their
    # stratification is what the mixed temperature is read from.
    boiler = state.measurements.heat_pump.boiler
    planned_boiler = state.schedule.heat_pump.boiler

    for name, points, plan in (
        (
            "Bottom",
            boiler.bottom_temperature,
            planned_boiler.bottom_temperatures,
        ),
        ("Top", boiler.top_temperature, planned_boiler.top_temperatures),
    ):
        series(
            name,
            joined(read_at(points, state.updated), plan),
            row=4,
            col=1,
            line=dict(width=1, color="rgba(99, 110, 250, 0.6)"),
            legendgroup="boiler_temperature",
            showlegend=False,
            unit="°C",
            decimal=1,
        )

    series(
        "Target",
        state.schedule.heat_pump.boiler.target_temperature,
        row=4,
        col=1,
        line=dict(width=1, color="rgba(25, 211, 243, 0.5)", shape="hv", dash="dot"),
        unit="°C",
        decimal=1,
    )

    series(
        "Temp",
        joined(
            read_at(boiler.temperature, state.updated),
            state.schedule.heat_pump.boiler.temperatures,
        ),
        row=4,
        col=1,
        line=dict(width=2, color="#19D3F3", shape="spline"),
        legendgroup="boiler_temperature",
        unit="°C",
        decimal=2,
    )

    # What the heat pump serves, behind what it acts on: the tank's runs
    # behind the boiler, the floor's behind the climate. Drawn after the
    # traces, as plotly leaves a shape out of a subplot without any. Measured
    # from its state's changes, to the second, then as planned. Only
    # the configured states (see HeatPumpStates): any other, a legionella run
    # say, is none of these. A defrost on top of the run it interrupts: it
    # takes its heat from that run's water.
    states = states or HeatPumpStates()
    mode = state.measurements.heat_pump.mode
    cooling = bool(mode) and str(mode[-1].value).startswith(states.cooling)
    dhw = ("DHW", "#19D3F3")
    zone = {
        states.heating: ("Heating", "#FECB52"),
        states.cooling: ("Cooling", "#FECB52"),
    }
    shown: set[str] = set()

    def shade(
        runs: list[tuple], name: str, color: str, row: int, opacity: float = 0.06
    ) -> None:
        for start, end in runs:
            start, end = max(start, window_start), min(end, window_end)

            if start >= end:
                continue

            fig.add_vrect(
                x0=to_local_time(start),
                x1=to_local_time(end),
                fillcolor=color,
                opacity=opacity,
                line_width=0,
                layer="below",
                name=name,
                legend=panel_legend(row),
                legendgroup=name,
                showlegend=name not in shown,
                row=row,
                col=1,
            )
            shown.add(name)

    measured_states = spans(state.measurements.heat_pump.state_changes, state.updated)

    rows = {states.dhw: 4, states.heating: 3, states.cooling: 3}

    for value, (name, color) in {states.dhw: dhw, **zone}.items():
        shade(
            [(start, end) for start, end, v in measured_states if v == value],
            name,
            color,
            row=rows[value],
        )

    shade(tank_runs, *dhw, row=4)
    shade(zone_runs, *zone[states.cooling if cooling else states.heating], row=3)

    for start, end, on in spans(state.measurements.heat_pump.defrost, state.updated):
        serving = [v for s, e, v in measured_states if s <= start < e]

        # Both panels where the state does not say which run it was in.
        for row in [rows[serving[0]]] if serving and serving[0] in rows else [3, 4]:
            if on:
                shade([(start, end)], "Defrost", "#FFFFFF", row=row, opacity=0.25)

    fig.update_layout(
        # From the top left corner in pixels, not a share of the width: on a
        # phone 1% put it against the edge.
        title=dict(
            text="Dashboard",
            x=0.0,
            xanchor="left",
            y=1.0,
            yanchor="top",
            pad=dict(l=14, t=14),
            font=dict(
                size=22,
                color="#eeeeee",
            ),
        ),
        template="plotly_dark",
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        margin=margin,
        height=margin["t"] + plot_px + margin["b"],
        font=dict(
            color="#cccccc",
        ),
        xaxis=dict(
            showgrid=True,
            gridcolor="rgba(255,255,255,0.08)",
            zeroline=False,
            tickfont=dict(size=12),
        ),
        xaxis2=dict(
            showgrid=True,
            gridcolor="rgba(255,255,255,0.08)",
            zeroline=False,
            tickfont=dict(size=12),
        ),
        xaxis3=dict(
            showgrid=True,
            gridcolor="rgba(255,255,255,0.08)",
            zeroline=False,
            tickfont=dict(size=12),
        ),
        xaxis4=dict(
            showgrid=True,
            gridcolor="rgba(255,255,255,0.08)",
            zeroline=False,
            tickfont=dict(size=12),
        ),
        hovermode="x unified",
    )

    fig.update_yaxes(
        gridcolor="rgba(255,255,255,0.08)", zeroline=False, automargin=False
    )

    # On the line above each panel: its title at the left, in line with the
    # dashboard's, its legend at the right.
    fig.update_annotations(
        x=0,
        xanchor="left",
        # Less the pixel plotly sets its text in by.
        xshift=14 - 1 - margin["l"],
        borderpad=0,
        yshift=7,
        font=dict(size=14),
    )
    fig.update_layout(
        {
            panel_legend(row): dict(
                orientation="h",
                # Not past 1: there plotly leaves it half the width, and it wraps.
                x=1,
                xanchor="right",
                y=fig.get_subplot(row, 1).yaxis.domain[1],
                yanchor="bottom",
                font=dict(size=12),
                itemwidth=30,
                bgcolor="rgba(0,0,0,0)",
            )
            for row in range(1, len(panels_px) + 1)
        }
    )

    # Points mark the start of their step, so tomorrow's last one is at 23:45:
    # ending the axis there makes it equal to the data's own extent, so plotly's
    # double-click autosize lands on exactly the same view.
    fig.update_xaxes(
        range=[window_start, window_end - timedelta(hours=MPCConfig().step_hours)],
        # Without the year: on a phone it ran the first date into the chart's edge.
        tickformat="%H:%M\n%b %-d",
        # The tooltip's own title: a line with its own hoverinfo gives it no time.
        unifiedhovertitle=dict(text="%{x|%b %-d, %Y, %H:%M}"),
    )

    fig.add_vline(
        x=to_local_time(datetime.now(timezone.utc)).timestamp() * 1000,
        line_width=1,
        line_color="#ffffff",
        layer="above",
    )

    return fig.to_html(
        full_html=False,
        # The page loads it, before static/dashboard.js.
        include_plotlyjs=False,
    )
