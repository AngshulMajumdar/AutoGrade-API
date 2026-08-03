"""
Combined entrypoint: Gradio interface mounted on the FastAPI service.

Serving both from one ASGI application means a single deployment exposes the
browser interface at `/` and the machine endpoints under the same origin, with
no CORS configuration and no second process.

    Service only (no Gradio dependency required):
        uvicorn autograde.api:app

    Interface and service together:
        uvicorn main:app --host 0.0.0.0 --port 7860
"""

import gradio as gr

from autograde.api import app as api_app
from autograde.ui import build_ui

app = api_app
gr.mount_gradio_app(app, build_ui(), path="/")
