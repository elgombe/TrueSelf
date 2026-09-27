"""Compliance-officer sign-in for the dashboard (session cookie).

The customer flow (/api/verify, /api/liveness/challenge) stays public; every
dashboard endpoint, including the stored face images, needs a signed-in
officer. Officers are created from the command line only:

    flask --app run create-officer
"""

import time
from datetime import datetime, timezone
from functools import wraps

from flask import Blueprint, abort, g, jsonify, request, session
from werkzeug.security import generate_password_hash

from .models import Officer, db

auth = Blueprint("auth", __name__)

MAX_FAILURES = 5
LOCKOUT_SECONDS = 300
_failures = {}  # email -> [count, locked_until]; per process, which suits a single-server deployment
# Compared against when the email is unknown, so response time does not reveal which accounts exist.
_DUMMY_HASH = generate_password_hash("not-a-real-password")


def current_officer():
    oid = session.get("officer_id")
    if not oid:
        return None
    officer = db.session.get(Officer, oid)
    return officer if officer and officer.active else None


def login_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        officer = current_officer()
        if officer is None:
            session.clear()
            abort(401, description="Please sign in.")
        g.officer = officer
        return view(*args, **kwargs)

    return wrapper


@auth.errorhandler(400)
@auth.errorhandler(401)
@auth.errorhandler(429)
def _json_error(err):
    return jsonify(error=err.description), err.code


@auth.post("/login")
def login():
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""
    if not email or not password:
        abort(400, description="Enter your email and password.")

    count, locked_until = _failures.get(email, [0, 0.0])
    if locked_until > time.time():
        abort(429, description="Too many failed attempts. Try again in a few minutes.")

    officer = Officer.query.filter_by(email=email).first()
    if officer is None:
        from werkzeug.security import check_password_hash

        check_password_hash(_DUMMY_HASH, password)
        ok = False
    else:
        ok = officer.active and officer.check_password(password)

    if not ok:
        count += 1
        _failures[email] = [count, time.time() + LOCKOUT_SECONDS if count >= MAX_FAILURES else 0.0]
        abort(401, description="Incorrect email or password.")

    _failures.pop(email, None)
    session.clear()  # new session on sign-in
    session["officer_id"] = officer.id
    session.permanent = True
    officer.last_login_at = datetime.now(timezone.utc)
    db.session.commit()
    return jsonify(officer.to_dict())


@auth.post("/logout")
def logout():
    session.clear()
    return jsonify(ok=True)


@auth.get("/me")
@login_required
def me():
    return jsonify(g.officer.to_dict())
