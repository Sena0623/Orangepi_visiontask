"""Dataset-capture HTTP routes; storage/camera state stays in capture.py."""
from flask import Flask, Response, jsonify, render_template, request, send_file

from .responses import video_response


def create_app(service):
    # The existing capture module supplies functions; no duplicate service state.
    app = Flask(__name__)

    @app.route("/")
    def index():
        return render_template("capture.html")

    @app.route("/state")
    def state():
        return jsonify(service.get_state())

    @app.route("/preview_feed")
    def preview_feed():
        return video_response(service.get_preview, service.CFG["preview_fps"])

    @app.route("/snapshot")
    def snapshot():
        data, mime, status = service.snapshot_data()
        if status != 200:
            return data, status
        return Response(data, status=status, mimetype=mime)

    @app.route("/capture", methods=["POST"])
    def capture():
        return jsonify(service.do_capture("manual"))

    @app.route("/burst", methods=["POST"])
    def burst():
        return jsonify(service.update_burst(request.get_json(silent=True) or {}))

    @app.route("/session", methods=["POST"])
    def session():
        result, error = service.new_session((request.get_json(silent=True) or {}).get("name"))
        if result is None:
            return jsonify(ok=False, error=error), 409
        return jsonify(ok=True, session=result.name, dir=result.dir, count=result.count)

    @app.route("/download")
    def download():
        result, status = service.download_session(request.args.get("session"))
        if status != 200:
            return result, status
        return send_file(result["path"], as_attachment=True,
                         download_name=result["name"], mimetype="application/zip")

    return app
