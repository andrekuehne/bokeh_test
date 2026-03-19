import numpy as np
from time import perf_counter
from bokeh.application import Application
from bokeh.application.handlers.function import FunctionHandler
from bokeh.io import curdoc
from bokeh.layouts import column, gridplot
from bokeh.models import Button, ColumnDataSource, Div, HoverTool, LinearColorMapper
from bokeh.palettes import Viridis256
from bokeh.plotting import figure
from bokeh.server.server import Server


def build_document(doc) -> None:
    width_px = 1001
    height_px = 181
    x = np.linspace(-np.pi, np.pi, width_px, dtype=np.float32)
    y = np.linspace(-np.pi, np.pi, height_px, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    rng = np.random.default_rng()

    def normalize(values: np.ndarray) -> np.ndarray:
        vmin = float(values.min())
        vmax = float(values.max())
        if vmax - vmin < 1e-6:
            return np.zeros_like(values, dtype=np.float32)
        return ((values - vmin) / (vmax - vmin)).astype(np.float32)

    def generate_surface(surface_kind: int) -> np.ndarray:
        phase_x = rng.uniform(0, 2 * np.pi)
        phase_y = rng.uniform(0, 2 * np.pi)
        freq_x = rng.uniform(0.5, 2.0)
        freq_y = rng.uniform(0.5, 2.0)

        if surface_kind == 0:
            values = np.sin(freq_x * xx + phase_x) * np.cos(freq_y * yy + phase_y)
        elif surface_kind == 1:
            cx = rng.uniform(-1.5, 1.5)
            cy = rng.uniform(-1.0, 1.0)
            sigma_x = rng.uniform(0.6, 1.4)
            sigma_y = rng.uniform(0.6, 1.4)
            gaussian = np.exp(-(((xx - cx) / sigma_x) ** 2 + ((yy - cy) / sigma_y) ** 2))
            wave = 0.35 * np.sin(2.2 * xx + phase_x)
            values = gaussian + wave
        elif surface_kind == 2:
            radius = np.sqrt((xx + rng.uniform(-0.8, 0.8)) ** 2 + (yy + rng.uniform(-0.6, 0.6)) ** 2)
            values = np.cos(3.5 * radius + phase_x) * np.exp(-0.25 * radius)
        elif surface_kind == 3:
            values = np.sin(freq_x * xx) + np.sin(freq_y * yy + phase_y)
        elif surface_kind == 4:
            values = np.tanh(0.9 * xx + 0.4 * np.sin(yy + phase_y)) + 0.5 * np.cos(yy * freq_y + phase_x)
        elif surface_kind == 5:
            tilt = 0.25 * xx - 0.2 * yy
            ridge = np.exp(-0.4 * (yy - np.sin(1.3 * xx + phase_x)) ** 2)
            values = tilt + ridge
        elif surface_kind == 6:
            x0 = rng.uniform(-1.2, 1.2)
            y0 = rng.uniform(-0.9, 0.9)
            saddle = (xx - x0) ** 2 - (yy - y0) ** 2
            values = np.sin(0.7 * saddle + phase_x)
        else:
            envelope = np.exp(-0.15 * (xx**2 + yy**2))
            checker = np.cos(freq_x * xx + phase_x) * np.cos(freq_y * yy + phase_y)
            values = envelope * checker

        values += 0.03 * rng.standard_normal(size=values.shape)
        return normalize(values)

    color_mapper = LinearColorMapper(palette=Viridis256, low=0, high=1)

    sources: list[ColumnDataSource] = []
    plots = []
    for i in range(8):
        source = ColumnDataSource(
            data=dict(
                image=[generate_surface(i)],
                x=[0],
                y=[0],
                dw=[width_px],
                dh=[height_px],
            )
        )
        sources.append(source)

        plot = figure(
            width=560,
            height=260,
            title=f"Smooth Surface {i + 1}",
            tools="pan,wheel_zoom,reset,save",
            x_range=(0, width_px),
            y_range=(0, height_px),
            match_aspect=True,
        )

        renderer = plot.image(
            source=source,
            image="image",
            x="x",
            y="y",
            dw="dw",
            dh="dh",
            color_mapper=color_mapper,
        )

        hover = HoverTool(
            renderers=[renderer],
            tooltips=[("x", "$x{0}"), ("y", "$y{0}"), ("value", "@image")],
        )
        plot.add_tools(hover)
        plots.append(plot)

    button = Button(label="Regenerate all surfaces", button_type="primary")
    timing_div = Div(text="Timing: click the button to measure update costs.")

    def replace_images() -> None:
        callback_start = perf_counter()
        compute_times_ms: list[float] = []
        replace_times_ms: list[float] = []

        for i, source in enumerate(sources):
            compute_start = perf_counter()
            image = generate_surface(i)
            compute_times_ms.append((perf_counter() - compute_start) * 1000.0)

            replace_start = perf_counter()
            source.data = {
                "image": [image],
                "x": [0],
                "y": [0],
                "dw": [width_px],
                "dh": [height_px],
            }
            replace_times_ms.append((perf_counter() - replace_start) * 1000.0)

        total_ms = (perf_counter() - callback_start) * 1000.0
        compute_total_ms = float(sum(compute_times_ms))
        replace_total_ms = float(sum(replace_times_ms))

        timing_div.text = (
            f"Timing (ms) — total callback: {total_ms:.2f}, "
            f"compute total: {compute_total_ms:.2f} (avg {np.mean(compute_times_ms):.2f}/image), "
            f"replace/dispatch total: {replace_total_ms:.2f} (avg {np.mean(replace_times_ms):.2f}/image), "
            f"other overhead: {max(total_ms - compute_total_ms - replace_total_ms, 0.0):.2f}"
        )

    button.on_click(replace_images)
    grid = gridplot([plots[i : i + 2] for i in range(0, 8, 2)])
    doc.add_root(column(button, timing_div, grid))
    doc.title = "Bokeh Performance Test"


def build_app() -> None:
    app = Application(FunctionHandler(build_document))
    server = Server({"/": app}, port=5006)
    server.start()
    server.io_loop.add_callback(server.show, "/")
    server.io_loop.start()


if __name__ == "__main__":
    build_app()
else:
    build_document(curdoc())
