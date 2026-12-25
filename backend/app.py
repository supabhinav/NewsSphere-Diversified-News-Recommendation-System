"""
The NewsSphere website.

Run locally with `python app.py`; in production with gunicorn
(see deploy/Dockerfile).
"""

import hmac
import json
import logging
import os
import re
import secrets
import threading
import time
import uuid
from datetime import timedelta
from functools import wraps

from flask import (
    Flask,
    Response,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)

from . import (
    assistant,
    database,
    display,
    insights,
    language,
    live_news,
    metrics,
    multilingual,
    neural,
    news_search,
    security,
    storage,
    stories,
    user_store,
)
from .database import (
    TOPICS,
    authenticate_user,
    get_news_by_id,
    get_recommended_news,
    get_trending_news,
    historical_data,
    record_impressions,
    register_user,
    track_news_click,
)


REQUEST_ID = re.compile(r"[A-Za-z0-9-]{8,64}")
SLOW_REQUEST_SECONDS = 1.0

# API keys for the news assistant, when running locally.
assistant.load_local_env()

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("newssphere")


# ============================================================
# PATHS AND APP
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "frontend", "templates"),
    static_folder=os.path.join(BASE_DIR, "frontend", "static"),
    static_url_path="/static",
)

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
        os.makedirs(os.path.dirname(SECRET_KEY_PATH), exist_ok=True)
        with open(SECRET_KEY_PATH, "w", encoding="utf-8") as f:
            f.write(key)
    except OSError as e:
        logger.warning("Could not save the secret key, logins end on restart: %s", e)

    return key


app.secret_key = load_secret_key()
app.permanent_session_lifetime = timedelta(days=7)
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")
# The largest request: a profile photo (user_store.PHOTO_MAX_BYTES) and
# the form around it.
app.config["MAX_CONTENT_LENGTH"] = user_store.PHOTO_MAX_BYTES + 256 * 1024

# Behind a proxy (Hugging Face, a load balancer) every request comes from
# the proxy's address; the reader's address is in X-Forwarded-For. Trust
# that header only from as many proxies as are configured, so readers
# cannot set their own address to get around the login limit.
TRUSTED_PROXIES = int(os.environ.get("TRUSTED_PROXIES", "1" if os.environ.get("SPACE_ID") else "0"))

if TRUSTED_PROXIES:
    from werkzeug.middleware.proxy_fix import ProxyFix

    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=TRUSTED_PROXIES, x_proto=TRUSTED_PROXIES)

if os.environ.get("SPACE_ID"):
    # On Hugging Face the site is shown inside a page of huggingface.co,
    # where the browser only sends the login cookie if it allows this.
    app.config.update(SESSION_COOKIE_SAMESITE="None", SESSION_COOKIE_SECURE=True)

if os.environ.get("NEWSSPHERE_WARM_UP"):
    # Load the data and the model before the first visitor needs them.
    threading.Thread(
        target=lambda: (historical_data(), neural.recommender(),
                        database.warm_up(live_news.load())),
        daemon=True
    ).start()

display.register(app)
app.jinja_env.globals["csrf_token"] = security.csrf_token
app.jinja_env.globals["TOPICS"] = list(TOPICS)

logins = security.LoginLimiter()
# Accounts made from one address in an hour, counted on success. Load
# tests, which sign up many readers from one machine, raise it.
signups = security.LoginLimiter(
    attempts=int(os.environ.get("SIGNUPS_PER_HOUR", "5")), window=3600
)
timings = insights.Timings()
request_metrics = metrics.Metrics()


# ============================================================
# EVERY REQUEST
# ============================================================

@app.before_request
def before_request():
    g.started = time.perf_counter()
    # A request id links the log lines of one request, and is returned to
    # the browser so a reported problem can be found in the logs.
    incoming = request.headers.get("X-Request-ID", "")
    g.request_id = incoming if REQUEST_ID.fullmatch(incoming) else uuid.uuid4().hex[:16]
    security.check_csrf()


@app.after_request
def after_request(response):
    if request.endpoint and request.endpoint != "static" and "started" in g:
        seconds = time.perf_counter() - g.started
        timings.add(request.endpoint, seconds)
        request_metrics.observe(
            request.endpoint, request.method, response.status_code, seconds
        )

        if seconds > SLOW_REQUEST_SECONDS:
            logger.warning(
                "Slow request %s %s: %.0f ms (request %s)",
                request.method, request.path, 1000 * seconds, g.get("request_id"),
            )

    if "request_id" in g:
        response.headers["X-Request-ID"] = g.request_id

    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "same-origin")

    return response


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped


def recommendations_for(user_id):
    """
    Recommendations, recorded as shown. An error is logged, not shown.
    """

    try:
        articles = get_recommended_news(user_id)
    except Exception:
        logger.exception("Recommendations failed for %s", user_id)
        return []

    try:
        record_impressions(user_id, articles)
    except Exception:
        logger.exception("Could not record impressions")

    return articles


# ============================================================
# PAGES
# ============================================================

@app.route("/")
@login_required
def home():
    try:
        trending_news = get_trending_news(
            languages=database.reader_languages(session["user_id"]),
            opened=[
                news_id for news_id, _, _
                in user_store.get_clicks(session["user_id"])
            ],
        )
    except Exception:
        logger.exception("Trending news failed")
        trending_news = []

    return render_template(
        "index.html",
        news=trending_news,
        recommendations=recommendations_for(session["user_id"]),
    )


@app.route("/recommendations")
@login_required
def recommendations():
    return render_template(
        "index.html",
        news=None,
        recommendations=recommendations_for(session["user_id"]),
    )


@app.route("/news/<news_id>")
@login_required
def news_detail(news_id):
    try:
        article = get_news_by_id(news_id)
    except Exception:
        logger.exception("Could not load article %s", news_id)
        article = None

    if article is None:
        return render_template("404.html"), 404

    try:
        track_news_click(session["user_id"], news_id)
    except Exception:
        logger.exception("Could not record a click")

    story = None

    try:
        story = database.current_stories().of_article.get(news_id)
    except Exception:
        logger.exception("Could not find the story of %s", news_id)

    return render_template("news_detail.html", article=article, story=story)


# ============================================================
# STORIES, TRENDS AND THE DIGEST
# ============================================================

def story_or_404(story_id):
    story = database.current_stories().find(story_id)

    if story is not None and story.id != story_id and request.method == "GET":
        # An old link: show the story under its current address.
        return None, redirect(url_for(request.endpoint, story_id=story.id))

    if story is None:
        return None, (render_template(
            "error.html",
            title="Story not found",
            message="This story is no longer in the news. Stories are kept for a week.",
        ), 404)

    return story, None


@app.route("/stories")
@login_required
def stories_page():
    category = request.args.get("category") or None
    grouped = database.current_stories()
    languages = database.reader_languages(session["user_id"])
    shown = [
        story for story in grouped.multi_source()
        if (category is None or story.category == category)
        and story.language in languages
    ][:30]

    return render_template(
        "stories.html",
        stories=shown,
        categories=sorted({story.category for story in grouped.multi_source()}),
        category=category,
        followed=database.followed(session["user_id"], grouped),
        total=len(grouped.all),
        articles=sum(story.size for story in grouped.all),
    )


@app.route("/stories/<story_id>")
@login_required
def story_page(story_id):
    story, error = story_or_404(story_id)

    if error:
        return error

    following = database.is_followed(session["user_id"], story)

    if following:
        database.mark_seen(session["user_id"], story)

    return render_template(
        "story.html",
        story=story,
        coverage=stories.compare_coverage(story),
        timeline=stories.timeline(story),
        following=following,
    )


@app.route("/stories/<story_id>/follow", methods=["POST"])
@login_required
def follow_story(story_id):
    story, error = story_or_404(story_id)

    if error:
        return error

    if request.form.get("action") == "unfollow":
        database.unfollow(session["user_id"], story)
        flash("You no longer follow this story.")
    else:
        database.follow(session["user_id"], story)
        flash("Following. New reports will show in your digest.")

    return redirect(url_for("story_page", story_id=story.id))


@app.route("/trends")
@login_required
def trends():
    grouped = database.current_stories()
    days, topics = stories.topic_trends(grouped.all)
    peak = max([max(t["counts"]) for t in topics.values()] or [1]) or 1

    return render_template("trends.html", days=days, topics=topics, peak=peak)


@app.route("/search")
@login_required
def search():
    query = request.args.get("q", "").strip()[:200]
    results = []

    if query:
        grouped = database.current_stories()
        results = news_search.index_for(grouped).search(query, limit=20)

    return render_template("search.html", query=query, results=results)


# ============================================================
# NEWS ASSISTANT
# ============================================================

def start_of_day():
    return time.time() - time.time() % 86400


def questions_left(user_id):
    since = start_of_day()
    return max(0, min(
        assistant.QUESTIONS_PER_USER_PER_DAY
        - user_store.questions_since(since, user_id),
        assistant.QUESTIONS_PER_DAY - user_store.questions_since(since),
    ))


def stored_turns(user_id):
    """
    The conversation, with each answer's JSON read back.
    """

    turns = []

    for row in user_store.conversation(user_id):
        answer = json.loads(row["answer"]) if row["answer"] else None
        turns.append({**row, "answer": answer})

    return turns


@app.context_processor
def data_saver():
    """
    Phones with data saver on send "Save-Data: on": no photos then, the
    topic drawings only.
    """

    return {"save_data": request.headers.get("Save-Data", "").lower() == "on"}


@app.context_processor
def reader_avatar():
    """
    The photo shown in the header: its version for the address (so a new
    photo is not hidden by the cache), or None for the initial instead.
    Also the email, shown only to its owner in the account panel.
    """

    if not session.get("user_id"):
        return {}

    try:
        version = user_store.photo_version(session["user_id"])
    except Exception:
        logger.exception("Could not read the reader's photo")
        version = None

    try:
        email = user_store.get_email(session["user_id"])
    except Exception:
        logger.exception("Could not read the reader's email")
        email = ""

    return {
        "photo_version": None if version is None else int(version),
        "reader_email": email or "",
    }


@app.template_filter("answer_html")
def answer_html(answer, turn):
    """
    An answer as safe HTML: text escaped, **bold** and "* " list lines
    shown properly, citations as numbered links to the sources.
    """

    from markupsafe import Markup, escape

    parts = []

    for segment in answer["segments"]:
        parts.append(str(escape(segment["text"])))
        parts.extend(f"\x00{number}\x00" for number in segment["sources"])

    html = "".join(parts)
    html = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html)
    html = re.sub(r"(?m)^[ \t]*[*-][ \t]+", "\u2022 ", html)

    def cite(match):
        number = int(match.group(1))
        title = escape(answer["sources"][number - 1]["title"])
        return (f'<a class="cite" href="#source-{turn}-{number}" '
                f'title="{title}">{number}</a>')

    return Markup(re.sub("\x00(\\d+)\x00", cite, html))


@app.route("/assistant", methods=["GET", "POST"])
@login_required
def assistant_page():
    user_id = session["user_id"]

    if request.method == "POST":
        question = request.form.get("question", "").strip()

        if not question:
            return redirect(url_for("assistant_page"))

        question = question[:assistant.MAX_QUESTION_CHARS]

        if not assistant.configured():
            flash("The assistant is not set up on this site.")
        elif questions_left(user_id) <= 0:
            flash("You have used today's questions. The assistant is free, "
                  "so each reader has a daily limit; it resets at midnight UTC.")
        else:
            ask_and_store(user_id, question)

        return redirect(url_for("assistant_page") + "#latest")

    return render_template(
        "assistant.html",
        turns=stored_turns(user_id),
        ready=assistant.configured(),
        provider=assistant.provider(),
        left=questions_left(user_id),
        limit=assistant.QUESTIONS_PER_USER_PER_DAY,
    )


def ask_and_store(user_id, question):
    history = [
        {"question": turn["question"], "answer": answer_text(turn["answer"])}
        for turn in stored_turns(user_id) if turn["answer"]
    ]
    grouped = database.current_stories()
    found = [
        story for story, _ in
        news_search.index_for(grouped).search(question, limit=assistant.SOURCES)
    ]

    try:
        result = assistant.ask(question, found, history)
    except assistant.AssistantError as e:
        user_store.log_question(user_id, question, error=str(e))
        return
    except Exception:
        logger.exception("Assistant failed")
        user_store.log_question(
            user_id, question, error="Something went wrong. Please try again."
        )
        return

    answer = {
        "segments": result["segments"],
        "sources": [
            {"id": story.id, "title": story.title,
             "publishers": story.publishers[:4], "reports": story.size}
            for story in result["sources"]
        ],
    }
    user_store.log_question(
        user_id, question, answer=json.dumps(answer), model=result["model"],
        input_tokens=result["input_tokens"], output_tokens=result["output_tokens"],
    )


def answer_text(answer):
    return "".join(segment["text"] for segment in answer["segments"]) if answer else ""


@app.route("/assistant/clear", methods=["POST"])
@login_required
def clear_assistant():
    user_store.clear_conversation(session["user_id"])
    return redirect(url_for("assistant_page"))


@app.route("/digest")
@login_required
def digest():
    try:
        content = database.daily_digest(session["user_id"])
    except Exception:
        logger.exception("Digest failed for %s", session["user_id"])
        content = {"top": [], "followed": [], "big": []}

    return render_template("digest.html", digest=content)


@app.route("/topics", methods=["GET", "POST"])  # The old address.
@app.route("/profile", methods=["GET", "POST"])
@login_required
def topics():
    if request.method == "POST":
        user_store.set_topics(session["user_id"], chosen_topics())
        user_store.set_languages(
            session["user_id"],
            language.clean_choice(request.form.getlist("languages")),
        )
        user_store.set_about(session["user_id"], request.form.get("about", ""))

        problems = []

        try:
            user_store.set_email(session["user_id"], request.form.get("email", ""))
        except ValueError as error:
            problems.append(str(error))

        upload = request.files.get("photo")

        try:
            if request.form.get("remove_photo"):
                user_store.set_photo(session["user_id"], None)
            elif upload and upload.filename:
                user_store.set_photo(session["user_id"], upload.read())
        except user_store.PhotoError as error:
            problems.append(str(error))

        if problems:
            for problem in problems:
                flash(problem)
            flash("The rest of your profile is saved.")
            return redirect(url_for("topics"))

        flash("Your profile is saved.")
        return redirect(url_for("recommendations"))

    return render_template(
        "topics.html",
        about=user_store.get_about(session["user_id"]),
        about_max=user_store.ABOUT_MAX_LENGTH,
        email=user_store.get_email(session["user_id"]),
        email_max=user_store.EMAIL_MAX_LENGTH,
        photo_max_bytes=user_store.PHOTO_MAX_BYTES,
        chosen=set(user_store.get_topics(session["user_id"])),
        languages=language.LANGUAGES,
        chosen_languages=database.reader_languages(session["user_id"]),
        multilingual=multilingual.available(),
        password_min=user_store.PASSWORD_MIN_LENGTH,
    )


@app.route("/profile/password", methods=["POST"])
@login_required
def change_password():
    """
    A new password, given the current one. Wrong guesses count towards the
    same limit as logins, so this cannot be used to guess a password.
    """

    user = session["user_id"]
    current = request.form.get("current_password", "")
    new = request.form.get("new_password", "")
    keys = ("user:" + user.lower(), "address:" + (request.remote_addr or ""))
    back = redirect(url_for("topics") + "#password")

    if logins.blocked(*keys):
        flash("Too many wrong passwords. Please wait a few minutes.")
        return back
    if len(new) < user_store.PASSWORD_MIN_LENGTH:
        flash(f"The new password needs at least {user_store.PASSWORD_MIN_LENGTH} characters.")
        return back
    if new != request.form.get("confirm_password", ""):
        flash("The new passwords do not match.")
        return back
    if new == current:
        flash("The new password is the same as the current one.")
        return back

    try:
        changed = user_store.change_password(user, current, new)
    except Exception:
        logger.exception("Could not change the password")
        flash("Unable to change the password. Please try again.")
        return back

    if not changed:
        logins.failed(*keys)
        flash("The current password is not right.")
        return back

    logins.succeeded(*keys)
    logger.info("Password changed: %s", user)
    flash("Your password has been changed.")
    return back


@app.route("/profile/photo")
@login_required
def profile_photo():
    """
    The reader's own photo; other readers' photos are never served.
    """

    photo = user_store.get_photo(session["user_id"])

    if photo is None:
        return "", 404

    response = Response(photo[0], mimetype="image/jpeg")
    response.headers["Cache-Control"] = "private, max-age=86400"
    response.headers["X-Content-Type-Options"] = "nosniff"

    return response


@app.route("/profile/photo", methods=["POST"])
@login_required
def save_profile_photo():
    """
    Saves (or with remove=1, removes) the photo as soon as it is chosen
    on the profile page. Answers JSON: {"url": address or None} or
    {"error": message}.
    """

    try:
        if request.form.get("remove"):
            user_store.set_photo(session["user_id"], None)
        else:
            upload = request.files.get("photo")
            user_store.set_photo(
                session["user_id"], upload.read() if upload else b""
            )
    except user_store.PhotoError as error:
        return jsonify(error=str(error)), 400

    version = user_store.photo_version(session["user_id"])
    logger.info("Profile photo %s", "saved" if version else "removed")

    return jsonify(
        url=None if version is None
        else url_for("profile_photo", v=int(version))
    )


@app.route("/insights")
def insights_page():
    return render_template(
        "insights.html",
        offline=insights.offline_results(),
        online=insights.online_results(),
        timings=timings.summary(),
        health=health_status(),
    )


@app.route("/insights/diversity.png")
def diversity_chart():
    return send_from_directory(insights.RESULTS_DIR, "diversity.png")


# ============================================================
# ACCOUNTS
# ============================================================

def chosen_topics():
    return [topic for topic in request.form.getlist("topics") if topic in TOPICS]


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        if "user_id" in session:
            return redirect(url_for("home"))
        return render_template("login.html")

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    keys = ("user:" + username.lower(), "address:" + (request.remote_addr or ""))

    if not username or not password:
        flash("Please enter username and password.")
        return redirect(url_for("login"))

    if logins.blocked(*keys):
        request_metrics.count("login_refused")
        logger.warning("Too many failed logins for %s", username)
        flash("Too many failed attempts. Please wait a few minutes.")
        return redirect(url_for("login"))

    try:
        user = authenticate_user(username, password)
    except Exception:
        logger.exception("Login failed with an error")
        user = None

    if not user:
        request_metrics.count("login_failed")
        logins.failed(*keys)
        flash("Invalid username or password.")
        return redirect(url_for("login"))

    logins.succeeded(*keys)
    session.clear()
    session.permanent = True
    session["user_id"] = session["username"] = str(user)
    logger.info("User logged in: %s", user)

    return redirect(url_for("home"))


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "GET":
        return render_template(
            "signup.html", about_max=user_store.ABOUT_MAX_LENGTH
        )

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")

    address = "address:" + (request.remote_addr or "")

    if not username or not password:
        flash("Username and password are required.")
    elif signups.blocked(address):
        request_metrics.count("signup_refused")
        flash("Too many accounts created from here. Please try again later.")
    elif password != request.form.get("confirm_password", ""):
        flash("Passwords do not match.")
    else:
        try:
            if register_user(username, password):
                signups.failed(address)  # Counts accounts made, not failures.
                request_metrics.count("signup")
                user_store.set_topics(username, chosen_topics())
                user_store.set_about(username, request.form.get("about", ""))
                flash("Account created successfully. Please log in.")
                return redirect(url_for("login"))

            flash("That username is not available.")
        except Exception:
            logger.exception("Signup failed")
            flash("Unable to create account.")

    return redirect(url_for("signup"))


@app.route("/logout", methods=["POST"])
def logout():
    logger.info("User logged out: %s", session.get("user_id", "unknown"))
    session.clear()
    return redirect(url_for("login"))


# ============================================================
# HEALTH
# ============================================================

def health_status():
    """
    Whether the data and model are loaded. Does not load them.
    """

    data_loaded = database._load_historical_data.cache_info().currsize > 0
    model = None

    if neural._load.cache_info().currsize > 0:
        recommender = neural.recommender()
        model = "hybrid" if recommender is None else recommender.name

    return {
        "status": "ok",
        "data_loaded": data_loaded,
        "model": model or "not loaded yet",
        "live_articles": len(live_news.load().rows),
        "database": storage.describe(),
        "uptime_seconds": round(time.time() - timings.started),
    }


IMAGES = os.path.join(BASE_DIR, "frontend", "static", "images")


@app.route("/favicon.ico")
def favicon():
    """Some browsers and search engines ask here, whatever the page says."""

    return send_from_directory(IMAGES, "favicon.ico", max_age=7 * 86400,
                               mimetype="image/vnd.microsoft.icon")


@app.route("/manifest.webmanifest")
def web_manifest():
    """Name and icon for "Add to Home screen" on phones."""

    manifest = {
        "name": "NewsSphere",
        "short_name": "NewsSphere",
        "description": "Personalized news, broader perspectives.",
        "start_url": url_for("home"),
        "display": "standalone",
        "background_color": "#ffffff",
        "theme_color": "#0b5f6b",
        "icons": [
            {"src": url_for("static", filename="images/icon-192.png"),
             "sizes": "192x192", "type": "image/png"},
            {"src": url_for("static", filename="images/icon-512.png"),
             "sizes": "512x512", "type": "image/png"},
            {"src": url_for("static", filename="images/icon.svg"),
             "sizes": "any", "type": "image/svg+xml"},
        ],
    }
    response = jsonify(manifest)
    response.mimetype = "application/manifest+json"
    response.headers["Cache-Control"] = "public, max-age=86400"
    return response


@app.route("/healthz")
def healthz():
    return jsonify(health_status())


@app.route("/metrics")
def metrics_page():
    """
    Prometheus metrics. No reader data, only counts and times. Set
    METRICS_TOKEN to require "Authorization: Bearer <token>".
    """

    token = os.environ.get("METRICS_TOKEN")

    if token and not hmac.compare_digest(
        request.headers.get("Authorization", ""), "Bearer " + token
    ):
        return Response("Unauthorized\n", status=401, mimetype="text/plain")

    live = live_news.load()
    status = health_status()
    body = request_metrics.render({
        "live_articles": ("Live articles loaded.", len(live.rows)),
        "uptime_seconds": ("Seconds since start.", status["uptime_seconds"]),
        "model_loaded": ("1 when the recommender model is loaded.",
                         int(status["model"] != "not loaded yet")),
        "live_news_age_seconds": ("Seconds since the live news was saved.",
                                  round(live_news.age_seconds())),
    })

    return Response(body, mimetype="text/plain; version=0.0.4")


# ============================================================
# ERRORS
# ============================================================

@app.errorhandler(404)
def page_not_found(error):
    return render_template("404.html"), 404


@app.errorhandler(413)
def too_large(error):
    return render_template(
        "error.html", message="That upload is too large (the limit is 5 MB)."
    ), 413


@app.errorhandler(400)
def bad_request(error):
    return render_template("error.html", message=error.description), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
