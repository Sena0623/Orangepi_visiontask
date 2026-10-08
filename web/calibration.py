"""Standalone calibration HTTP routes; no camera initialization here."""
from flask import Flask, jsonify, render_template, Response

from .responses import jpeg_response, mjpeg_stream, MJPEG_TYPE


def create_app(stream):
    app = Flask(__name__)

    @app.route("/")
    def index():
        return render_template("calibration.html")

    @app.route("/status")
    def status():
        return jsonify(stream.get_metrics())

    @app.route("/snapshot")
    def snapshot():
        return jpeg_response(stream.get_jpeg())

    @app.route("/video_feed")
    def video_feed():
        return Response(mjpeg_stream(stream.get_jpeg, 0.03), mimetype=MJPEG_TYPE)

    return app
