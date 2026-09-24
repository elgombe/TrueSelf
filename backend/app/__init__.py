from flask import Flask
from flask_cors import CORS

from .config import Config
from .models import add_missing_columns, db


def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)

    for sub in ("uploads", "heatmaps"):
        (app.config["STORAGE_DIR"] / sub).mkdir(parents=True, exist_ok=True)

    CORS(app, origins=app.config["CORS_ORIGINS"])
    db.init_app(app)

    from .routes import api

    app.register_blueprint(api, url_prefix="/api")

    with app.app_context():
        db.create_all()
        add_missing_columns()

    return app
