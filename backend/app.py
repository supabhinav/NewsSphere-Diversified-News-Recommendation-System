from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    session
)

import os
import secrets
from datetime import timedelta

from . import display
from .database import (
    get_trending_news,
    get_recommended_news,
    authenticate_user,
    register_user,
    get_news_by_id,
    track_news_click
)


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

TEMPLATE_DIR = os.path.join(
    BASE_DIR,
    "frontend",
    "templates"
)

STATIC_DIR = os.path.join(
    BASE_DIR,
    "frontend",
    "static"
)


# ============================================================
# FLASK APP
# ============================================================

app = Flask(
    __name__,
    template_folder=TEMPLATE_DIR,
    static_folder=STATIC_DIR,
    static_url_path="/static"
)


# ============================================================
# CONFIGURATION
# ============================================================

SECRET_KEY_PATH = os.path.join(BASE_DIR, "data", ".secret_key")


def load_secret_key():
    """
    Use SECRET_KEY if it is set. Otherwise create a random key once and
    keep it in a file that Git ignores, so logins survive a restart.
    """

    if os.environ.get("SECRET_KEY"):
        return os.environ["SECRET_KEY"]

    try:
        with open(SECRET_KEY_PATH, "r", encoding="utf-8") as f:
            key = f.read().strip()

        if key:
            return key
    except FileNotFoundError:
        pass

    key = secrets.token_hex(32)

    try:
        with open(SECRET_KEY_PATH, "w", encoding="utf-8") as f:
            f.write(key)
    except OSError as e:
        print(f"Could not save the secret key, logins end on restart: {e}")

    return key


app.secret_key = load_secret_key()
display.register(app)

app.permanent_session_lifetime = timedelta(
    minutes=30
)


# ============================================================
# HOME
# ============================================================

@app.route("/")
def home():

    if "user_id" not in session:
        return redirect(url_for("login"))

    user_id = str(session["user_id"])

    try:
        trending_news = get_trending_news()
    except Exception as e:
        print(f"Error loading trending news: {e}")
        trending_news = []

    try:
        recommended_news = get_recommended_news(user_id)
    except Exception as e:
        print(f"Error loading recommendations: {e}")
        recommended_news = []

    return render_template(
        "index.html",
        news=trending_news,
        recommendations=recommended_news
    )


# ============================================================
# LOGIN
# ============================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    # Already logged in
    if request.method == "GET" and "user_id" in session:
        return redirect(url_for("home"))

    # Login form submitted
    if request.method == "POST":

        username = request.form.get(
            "username",
            ""
        ).strip()

        password = request.form.get(
            "password",
            ""
        )

        # Validate input
        if not username or not password:

            flash(
                "Please enter username and password."
            )

            return redirect(url_for("login"))

        # Authenticate
        try:

            user = authenticate_user(
                username,
                password
            )

        except Exception as e:

            print(f"Login error: {e}")
            user = None

        # Successful login
        if user:

            if isinstance(user, dict):

                user_id = (
                    user.get("user_id")
                    or user.get("User_ID")
                    or user.get("id")
                    or user.get("username")
                    or user.get("Username")
                    or username
                )

                session["username"] = (
                    user.get("username")
                    or user.get("Username")
                    or username
                )

            else:

                user_id = str(user)
                session["username"] = username

            session.permanent = True
            session["user_id"] = str(user_id)

            print(
                f"User logged in: {session['user_id']}"
            )

            return redirect(url_for("home"))

        # Failed login
        flash(
            "Invalid username or password."
        )

        return redirect(url_for("login"))

    return render_template("login.html")


# ============================================================
# SIGN UP
# ============================================================

@app.route("/signup", methods=["GET", "POST"])
def signup():

    if request.method == "POST":

        username = request.form.get(
            "username",
            ""
        ).strip()

        password = request.form.get(
            "password",
            ""
        )

        confirm_password = request.form.get(
            "confirm_password",
            ""
        )

        # Validate
        if not username or not password:

            flash(
                "Username and password are required."
            )

            return redirect(url_for("signup"))

        # Confirm password
        if password != confirm_password:

            flash(
                "Passwords do not match."
            )

            return redirect(url_for("signup"))

        # Register
        try:

            result = register_user(
                username,
                password
            )

            if result:

                flash(
                    "Account created successfully. "
                    "Please log in."
                )

                return redirect(url_for("login"))

            flash(
                "That username is not available."
            )

        except Exception as e:

            print(f"Signup error: {e}")

            flash(
                "Unable to create account."
            )

        return redirect(url_for("signup"))

    return render_template("signup.html")


# ============================================================
# LOGOUT
# ============================================================

@app.route("/logout")
def logout():

    username = session.get(
        "username",
        session.get("user_id", "Unknown")
    )

    session.clear()

    print(
        f"User logged out: {username}"
    )

    return redirect(url_for("login"))


# ============================================================
# RECOMMENDATIONS
# ============================================================

@app.route("/recommendations")
def recommendations():

    if "user_id" not in session:
        return redirect(url_for("login"))

    user_id = str(session["user_id"])

    try:

        recommended_news = get_recommended_news(
            user_id
        )

    except Exception as e:

        print(
            f"Recommendation error: {e}"
        )

        recommended_news = []

    return render_template(
        "index.html",
        news=None,
        recommendations=recommended_news
    )


# ============================================================
# NEWS DETAIL
# ============================================================

@app.route("/news/<news_id>")
def news_detail(news_id):

    if "user_id" not in session:
        return redirect(url_for("login"))

    try:

        article = get_news_by_id(
            news_id
        )

    except Exception as e:

        print(
            f"Error loading article: {e}"
        )

        article = None

    if article is None:
        return render_template(
            "404.html"
        ), 404

    try:

        track_news_click(
            session["user_id"],
            news_id
        )

    except Exception as e:

        print(
            f"Error tracking news click: {e}"
        )

    return render_template(
        "news_detail.html",
        article=article
    )


# ============================================================
# 404
# ============================================================

@app.errorhandler(404)
def page_not_found(error):

    return render_template(
        "404.html"
    ), 404


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )