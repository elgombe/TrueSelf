import os
import secrets
from pathlib import Path

import click
from flask import Flask
from flask_cors import CORS

from .config import Config
from .models import Officer, add_missing_columns, db


def _secret_key(app):
    """TRUESELF_SECRET_KEY in production; otherwise a random key kept in
    backend/instance/ (git-ignored) so dev sessions survive restarts."""
    if os.environ.get("TRUESELF_SECRET_KEY"):
        return os.environ["TRUESELF_SECRET_KEY"]
    path = Path(app.instance_path) / "secret_key"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_hex(32))
    return path.read_text().strip()


def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)
    app.config["SECRET_KEY"] = app.config["SECRET_KEY"] or _secret_key(app)

    for sub in ("uploads", "heatmaps"):
        (app.config["STORAGE_DIR"] / sub).mkdir(parents=True, exist_ok=True)

    CORS(app, origins=app.config["CORS_ORIGINS"], supports_credentials=True)
    db.init_app(app)

    from .auth import auth
    from .routes import api

    app.register_blueprint(api, url_prefix="/api")
    app.register_blueprint(auth, url_prefix="/api/auth")

    with app.app_context():
        db.create_all()
        add_missing_columns()

    @app.cli.command("create-officer")
    @click.option("--email", prompt=True)
    @click.option("--name", prompt="Full name")
    @click.password_option(prompt="Password (12+ characters)")
    def create_officer(email, name, password):
        """Create a compliance-officer account for the dashboard."""
        email = email.strip().lower()
        if len(password) < 12:
            raise click.ClickException("Use a password of at least 12 characters.")
        if Officer.query.filter_by(email=email).first():
            raise click.ClickException(f"An officer with email {email} already exists.")
        officer = Officer(email=email, name=name.strip())
        officer.set_password(password)
        db.session.add(officer)
        db.session.commit()
        click.echo(f"Created officer {officer.name} <{officer.email}>.")

    @app.cli.command("deactivate-officer")
    @click.argument("email")
    def deactivate_officer(email):
        """Revoke an officer's access (their past reviews keep their name)."""
        officer = Officer.query.filter_by(email=email.strip().lower()).first()
        if officer is None:
            raise click.ClickException(f"No officer with email {email}.")
        officer.active = False
        db.session.commit()
        click.echo(f"Deactivated {officer.email}; active sessions end on their next request.")

    return app
