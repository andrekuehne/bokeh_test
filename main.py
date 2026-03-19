import numpy as np
from time import perf_counter
from contourpy import contour_generator
from bokeh.application import Application
from bokeh.application.handlers.function import FunctionHandler
from bokeh.io import curdoc
from bokeh.layouts import column, gridplot
from bokeh.models import (
    BoxZoomTool,
    Button,
    ColumnDataSource,
    CustomJSHover,
    Div,
    HoverTool,
    LabelSet,
    LinearColorMapper,
    PanTool,
    ResetTool,
    SaveTool,
    Slider,
    WheelZoomTool,
)
from bokeh.palettes import Viridis256
from bokeh.plotting import figure
from bokeh.server.server import Server


def build_document(doc) -> None:
    width_px = 1001
    height_px = 91
    contour_stride = 2
    x = np.linspace(-np.pi, np.pi, width_px, dtype=np.float32)
    y = np.linspace(-np.pi, np.pi, height_px, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    rng = np.random.default_rng()
    contour_levels = np.linspace(0.15, 0.85, 6, dtype=np.float32)
    x_coords = np.arange(width_px, dtype=np.float32)
    y_coords = np.arange(height_px, dtype=np.float32)
    contour_x_coords = x_coords[::contour_stride]
    contour_y_coords = y_coords[::contour_stride]

    def normalize(values: np.ndarray) -> tuple[np.ndarray, float, float]:
        vmin = float(values.min())
        vmax = float(values.max())
        if vmax - vmin < 1e-6:
            return np.zeros_like(values, dtype=np.float32), vmin, vmax
        return ((values - vmin) / (vmax - vmin)).astype(np.float32), vmin, vmax

    def generate_surface(surface_kind: int) -> np.ndarray:
        phase_x = rng.uniform(0, 2 * np.pi)
        phase_y = rng.uniform(0, 2 * np.pi)
        freq_x = rng.uniform(0.5, 2.0)
        freq_y = rng.uniform(0.5, 2.0)
        smooth_modulation = (
            0.06 * np.sin(rng.uniform(0.25, 0.7) * xx + rng.uniform(0, 2 * np.pi))
            + 0.05 * np.cos(rng.uniform(0.25, 0.8) * yy + rng.uniform(0, 2 * np.pi))
            + 0.04
            * np.sin(rng.uniform(0.2, 0.6) * xx + rng.uniform(0, 2 * np.pi))
            * np.cos(rng.uniform(0.2, 0.6) * yy + rng.uniform(0, 2 * np.pi))
        )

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

        values += smooth_modulation
        return normalize(values)

    def decimate_line(line: np.ndarray, vertex_stride: int) -> np.ndarray:
        if vertex_stride <= 1 or line.shape[0] <= 2:
            return line

        decimated = line[::vertex_stride]
        if decimated.shape[0] == 0:
            return line
        if not np.array_equal(decimated[-1], line[-1]):
            decimated = np.vstack((decimated, line[-1]))
        if decimated.shape[0] < 2:
            return line[[0, -1]]
        return decimated

    def build_contours_and_labels(image: np.ndarray, vertex_stride: int) -> tuple[dict[str, list], dict[str, list]]:
        contour_image = image[::contour_stride, ::contour_stride]
        generator = contour_generator(x=contour_x_coords, y=contour_y_coords, z=contour_image)

        contour_xs: list[list[float]] = []
        contour_ys: list[list[float]] = []
        label_x: list[float] = []
        label_y: list[float] = []
        label_text: list[str] = []

        for level in contour_levels:
            lines = generator.lines(float(level))
            if not lines:
                continue

            longest = max(lines, key=lambda line: line.shape[0])
            if longest.shape[0] > 0:
                mid = longest[longest.shape[0] // 2]
                label_x.append(float(mid[0]))
                label_y.append(float(mid[1]))
                label_text.append(f"{float(level):.2f}")

            for line in lines:
                if line.shape[0] < 2:
                    continue
                decimated = decimate_line(line, vertex_stride)
                contour_xs.append(decimated[:, 0].astype(float).tolist())
                contour_ys.append(decimated[:, 1].astype(float).tolist())

        return (
            {"xs": contour_xs, "ys": contour_ys},
            {"x": label_x, "y": label_y, "text": label_text},
        )

    color_mapper = LinearColorMapper(palette=Viridis256, low=0, high=255)

    sources: list[ColumnDataSource] = []
    contour_sources: list[ColumnDataSource] = []
    contour_label_sources: list[ColumnDataSource] = []
    plots = []
    contour_decimation_slider = Slider(
        title="Contour Decimation Stride",
        start=1,
        end=12,
        value=1,
        step=1,
        width=320,
    )
    for i in range(8):
        image, vmin, vmax = generate_surface(i)
        contour_data, label_data = build_contours_and_labels(image, contour_decimation_slider.value)

        box_zoom = BoxZoomTool(dimensions="both")
        wheel_zoom = WheelZoomTool()
        pan_tool = PanTool()
        reset_tool = ResetTool()
        save_tool = SaveTool()

        source = ColumnDataSource(
            data=dict(
                image=[(image * 255).astype(np.uint8)],
                x=[0],
                y=[0],
                dw=[width_px],
                dh=[height_px],
                vmin=[vmin],
                vmax=[vmax],
            )
        )
        contour_source = ColumnDataSource(data=contour_data)
        contour_label_source = ColumnDataSource(data=label_data)

        sources.append(source)
        contour_sources.append(contour_source)
        contour_label_sources.append(contour_label_source)

        plot = figure(
            width=560,
            height=260,
            title=f"Smooth Surface {i + 1}",
            tools=[box_zoom, pan_tool, wheel_zoom, reset_tool, save_tool],
            x_range=(0, width_px),
            y_range=(0, height_px),
            match_aspect=True,
            output_backend="webgl",
            lod_threshold=250,
        )
        plot.toolbar.active_drag = box_zoom
        plot.toolbar.active_scroll = wheel_zoom

        renderer = plot.image(
            source=source,
            image="image",
            x="x",
            y="y",
            dw="dw",
            dh="dh",
            color_mapper=color_mapper,
        )

        value_hover = CustomJSHover(
            args=dict(source=source),
            code="""
                const vmin = source.data['vmin'][0];
                const vmax = source.data['vmax'][0];
                const scaled = vmin + (value / 255.0) * (vmax - vmin);
                return scaled.toFixed(4);
            """,
        )
        hover = HoverTool(
            renderers=[renderer],
            tooltips=[("x", "$x{0}"), ("y", "$y{0}"), ("value", "@image{custom}")],
            formatters={"@image": value_hover},
            visible=True,
        )
        plot.add_tools(hover)

        plot.multi_line(
            xs="xs",
            ys="ys",
            source=contour_source,
            line_color="white",
            line_width=1.2,
            line_alpha=0.9,
        )
        contour_labels = LabelSet(
            x="x",
            y="y",
            text="text",
            source=contour_label_source,
            text_color="white",
            text_font_size="8pt",
            text_font_style="bold",
            text_align="center",
            text_baseline="middle",
            background_fill_color="black",
            background_fill_alpha=0.28,
            border_line_color=None,
        )
        plot.add_layout(contour_labels)
        plots.append(plot)

    button = Button(label="Regenerate all surfaces", button_type="primary")
    timing_div = Div(text="Timing: click the button to measure update costs.")

    def refresh_contours_from_current_images(vertex_stride: int) -> float:
        contour_refresh_start = perf_counter()
        for i, source in enumerate(sources):
            image = source.data["image"][0].astype(np.float32) / 255.0
            contour_data, label_data = build_contours_and_labels(image, vertex_stride)
            contour_sources[i].data = contour_data
            contour_label_sources[i].data = label_data
        return (perf_counter() - contour_refresh_start) * 1000.0

    def update_contour_decimation(attr: str, old: int, new: int) -> None:
        doc.hold("combine")
        refresh_ms = refresh_contours_from_current_images(new)
        timing_div.text = (
            f"Contour refresh (ms) — decimation stride: {new}, "
            f"refresh total: {refresh_ms:.2f}"
        )
        doc.unhold()

    def replace_images() -> None:
        callback_start = perf_counter()
        image_times_ms: list[float] = []
        contour_times_ms: list[float] = []
        dispatch_times_ms: list[float] = []

        doc.hold("combine")
        for i, source in enumerate(sources):
            image_start = perf_counter()
            image, vmin, vmax = generate_surface(i)
            image_times_ms.append((perf_counter() - image_start) * 1000.0)

            contour_start = perf_counter()
            contour_data, label_data = build_contours_and_labels(image, contour_decimation_slider.value)
            contour_times_ms.append((perf_counter() - contour_start) * 1000.0)

            dispatch_start = perf_counter()
            source.data = {
                "image": [(image * 255).astype(np.uint8)],
                "x": [0],
                "y": [0],
                "dw": [width_px],
                "dh": [height_px],
                "vmin": [vmin],
                "vmax": [vmax],
            }
            contour_sources[i].data = contour_data
            contour_label_sources[i].data = label_data
            dispatch_times_ms.append((perf_counter() - dispatch_start) * 1000.0)

        total_ms = (perf_counter() - callback_start) * 1000.0
        image_total_ms = float(sum(image_times_ms))
        contour_total_ms = float(sum(contour_times_ms))
        dispatch_total_ms = float(sum(dispatch_times_ms))

        timing_div.text = (
            f"Timing (ms) — total callback: {total_ms:.2f}, "
            f"image total: {image_total_ms:.2f} (avg {np.mean(image_times_ms):.2f}/image), "
            f"contours total: {contour_total_ms:.2f} (avg {np.mean(contour_times_ms):.2f}/image), "
            f"dispatch total: {dispatch_total_ms:.2f} (avg {np.mean(dispatch_times_ms):.2f}/image), "
            f"other overhead: {max(total_ms - image_total_ms - contour_total_ms - dispatch_total_ms, 0.0):.2f}"
        )
        doc.unhold()

    button.on_click(replace_images)
    contour_decimation_slider.on_change("value", update_contour_decimation)
    grid = gridplot([plots[i : i + 2] for i in range(0, 8, 2)])
    doc.add_root(column(button, contour_decimation_slider, timing_div, grid))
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
