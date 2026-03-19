import numpy as np
from bokeh.application import Application
from bokeh.application.handlers.function import FunctionHandler
from bokeh.io import curdoc
from bokeh.layouts import column
from bokeh.models import Button, ColumnDataSource, HoverTool, LinearColorMapper
from bokeh.palettes import Viridis256
from bokeh.plotting import figure
from bokeh.server.server import Server


def build_document(doc) -> None:
    size = 1024
    image = np.random.random((size, size)).astype(np.float32)

    source = ColumnDataSource(data=dict(image=[image], x=[0], y=[0], dw=[size], dh=[size]))
    color_mapper = LinearColorMapper(palette=Viridis256, low=0, high=1)

    plot = figure(
        width=1024,
        height=1024,
        title="Bokeh image update performance test",
        tools="pan,wheel_zoom,reset,save",
        x_range=(0, size),
        y_range=(0, size),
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

    button = Button(label="Replace with random data", button_type="primary")

    def replace_image() -> None:
        source.data = {
            **source.data,
            "image": [np.random.random((size, size)).astype(np.float32)],
        }

    button.on_click(replace_image)
    doc.add_root(column(button, plot))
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
