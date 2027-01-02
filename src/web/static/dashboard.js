// On a narrow screen a panel's legend does not fit beside its title: there it goes
// under it, as many rows as it takes. The same width as in style.css.
const NARROW = window.matchMedia("(max-width: 950px)");
// Too narrow for two days at once: one, and slide to the rest.
const PHONE = window.matchMedia("(max-width: 600px)");
const HOUR = 3600e3;

// A double tap shows this part of the time first shown, the next one all of it again.
const CLOSER = 1 / 4;
// Two taps are one double tap within this time and distance: ms, pixels.
const DOUBLE_TAP = {within: 300, near: 30};

// In pixels: each panel's height, its title above its legend, and the strip between a
// panel and the next one's title, which holds the panel's times.
const PANELS = [150, 110, 130, 130];
const TITLE = 18;
const GAP = 32;
// The chart's own title, and the time axis' labels below.
const MARGIN = {l: 36, r: 8, t: 48, b: 64, autoexpand: false};
// Titles and legends start here, left of the panels: more fits on a row.
const LEFT = 8;
// Plotly's own, before a legend's first line and a title's text.
const LEGEND_INDENT = 5;
const TITLE_INDENT = 1;

// Plotly's times have no time zone: kept as UTC both ways.
const ms = (time) => (typeof time === "number" ? time : Date.parse(time.slice(0, 19) + "Z"));
const time = (ms) => new Date(ms).toISOString().slice(0, 19);

// Plotly numbers its axes and legends from the second on.
const suffix = (i) => (i ? i + 1 : "");

function narrowLayout(layout) {
    PANELS.forEach((_, i) => {
        Object.assign(layout.annotations[i], {
            font: {size: 13}, xshift: LEFT - TITLE_INDENT - MARGIN.l,
        });
        Object.assign(layout["yaxis" + suffix(i)], {tickfont: {size: 11}, fixedrange: true});
        // The panels do not fit a screen together: each its own times, the last the days too.
        Object.assign(layout["xaxis" + suffix(i)], {showticklabels: true, tickfont: {size: 11}});
        if (i < PANELS.length - 1) layout["xaxis" + suffix(i)].tickformat = "%H:%M";
        Object.assign(layout["legend" + suffix(i)], {
            xref: "container", xanchor: "left", font: {size: 11}, tracegroupgap: 0,
        });
    });

    Object.assign(layout, {margin: MARGIN, dragmode: false});
    layout.title.pad = {l: LEFT, t: 14};
}

// The panels under each other, each with its title and its legend above it.
function stack(chart, layout, legends) {
    const rooms = legends.map((legend, i) => TITLE + legend + (i ? GAP : 0));
    const plot = [...PANELS, ...rooms].reduce((a, b) => a + b);
    let top = plot;

    PANELS.forEach((height, i) => {
        top -= rooms[i];
        layout["yaxis" + suffix(i)].domain = [(top - height) / plot, top / plot];
        Object.assign(layout["legend" + suffix(i)], {
            x: (LEFT - LEGEND_INDENT) / chart.clientWidth, y: top / plot,
        });
        Object.assign(layout.annotations[i], {y: top / plot, yshift: legends[i]});
        top -= height;
    });

    layout.height = plot + MARGIN.t + MARGIN.b;
    // Plotly wraps the chart in a box of the full layout's height.
    chart.style.height = chart.parentElement.style.height = layout.height + "px";
}

// How many rows a legend takes depends on the width: as drawn.
function restack(chart) {
    const legends = PANELS.map((_, i) =>
        chart.querySelector(".legend" + suffix(i))?.getBoundingClientRect().height ?? 0);
    stack(chart, chart.layout, legends);
    return Plotly.react(chart, chart.data, chart.layout);
}

const show = (from, to) => Object.fromEntries(
    PANELS.map((_, i) => [`xaxis${suffix(i)}.range`, [time(from), time(to)]]));

// One finger or the mouse slides the time, two fingers or a double tap zoom it, within the
// days drawn; a single tap reads it. Plotly knows no pinch on these panels, and its own
// drag keeps the page from scrolling under it.
function slideAndPinch(chart, first, last) {
    const axis = chart._fullLayout.xaxis;
    const [shownFrom, shownTo] = chart.layout.xaxis.range.map(ms);
    let grip = null, slid = false, tapped = {at: 0, middle: 0};

    const held = (event) => event.targetTouches ?? [event];
    const fingers = (event) => {
        const at = [...held(event)].map((touch) => touch.clientX);
        const low = Math.min(...at), high = Math.max(...at);
        return {middle: (low + high) / 2 - chart.getBoundingClientRect().left - axis._offset, apart: high - low};
    };
    // The time `anchor` at `middle` pixels, `width` around it.
    const look = (anchor, middle, width) => {
        const start = anchor - width * middle / axis._length;
        const kept = Math.min(Math.max(start, first), last - width);
        Plotly.relayout(chart, show(kept, kept + width));
    };
    // Plotly shows its tooltip again after every relayout, unless it has left the panel.
    const hideTooltip = () => {
        chart._fullLayout._hoversubplot = null;
        Plotly.Fx.unhover(chart);
    };
    // A phone sends a mouse click after a tap, which plotly takes for a second one: taps
    // are counted here.
    const doubled = (event) => {
        if (event.type === "mousedown") return event.detail === 2;
        if (event.type !== "touchstart" || held(event).length > 1) return false;

        const last = tapped;
        tapped = {at: event.timeStamp, middle: fingers(event).middle};
        return tapped.at - last.at < DOUBLE_TAP.within
            && Math.abs(tapped.middle - last.middle) < DOUBLE_TAP.near;
    };
    const hold = (event) => {
        const on = held(event).length && event.target.closest(".nsewdrag");
        // Two fingers zoom the time, not the page with it.
        if (on && held(event).length > 1) event.preventDefault();
        if (event.type.endsWith("start") || event.type === "mousedown") slid = false;

        if (on && doubled(event)) {
            event.preventDefault();
            tapped.at = 0;
            slid = true;
            hideTooltip();
            const {middle} = fingers(event);
            const [from, to] = chart.layout.xaxis.range.map(ms);
            const all = shownTo - shownFrom;
            look(from + (to - from) * middle / axis._length, middle, to - from < all ? all : all * CLOSER);
        }

        grip = on ? {...fingers(event), range: chart.layout.xaxis.range.map(ms)} : null;
    };

    const move = (event) => {
        if (!grip) return;

        if (held(event).length > 1) event.preventDefault();

        const {middle, apart} = fingers(event);
        const [from, to] = grip.range;
        const zoom = grip.apart ? grip.apart / Math.max(apart, 1) : 1;
        const width = Math.min(Math.max((to - from) * zoom, 3 * HOUR), last - first);
        // The time taken hold of stays under the fingers.
        const anchor = from + (to - from) * grip.middle / axis._length;
        slid = true;
        hideTooltip();
        look(anchor, middle, width);
    };
    // After plotly's own, which shows the tooltip where the finger left.
    const release = () => { if (slid) hideTooltip(); };

    for (const change of ["mousedown", "touchstart", "touchend", "touchcancel"]) {
        chart.addEventListener(change, hold, {passive: false});
    }

    chart.addEventListener("touchmove", move, {passive: false});
    // Plotly lays a cover over the page while the mouse is down.
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", () => { grip = null; release(); });
    window.addEventListener("touchend", release);
}

// Before plotly first draws the chart: laid out again after, it jumped.
if (NARROW.matches) {
    const draw = Plotly.newPlot;

    Plotly.newPlot = (id, data, layout) => {
        const chart = document.getElementById(id);
        const [first, last] = layout.xaxis.range.map(ms);
        narrowLayout(layout);

        if (PHONE.matches) {
            // A day, from a little before now: a clock time, as the chart's are.
            const now = Date.now() - new Date().getTimezoneOffset() * 60e3;
            const from = Math.max(first, now - 3 * HOUR);
            const range = [time(from), time(Math.min(from + 24 * HOUR, last))];
            PANELS.forEach((_, i) => { layout["xaxis" + suffix(i)].range = range; });
        }

        stack(chart, layout, PANELS.map(() => 0));
        const drawn = draw(chart, data, layout, {displayModeBar: false, doubleClick: false});
        restack(chart);
        window.addEventListener("resize", () => Plotly.Plots.resize(chart).then(restack));
        slideAndPinch(chart, first, last);
        return drawn;
    };
}

// Turned on its side, or the window made wider: the layout for that width.
for (const width of [NARROW, PHONE]) width.addEventListener("change", () => location.reload());
