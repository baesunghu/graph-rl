"""Settings for the local, read-only proof dashboard. No database, no auth: it only reads files."""
import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BASE_DIR.parent                      # graph-rl/
GAMES_DIR = REPO_DIR / "games"
RESULTS_DIR = GAMES_DIR / "results"

SECRET_KEY = os.environ.get("PROOFDASH_SECRET", secrets.token_urlsafe(48))   # nothing is signed with it
# Off by default: with a public tunnel, debug pages would expose paths and settings.
DEBUG = os.environ.get("PROOFDASH_DEBUG", "0") == "1"
ALLOWED_HOSTS = ["localhost", "127.0.0.1", "[::1]", ".trycloudflare.com"] + \
    [h for h in os.environ.get("PROOFDASH_HOSTS", "").split(",") if h]
# If set, every request needs ?token=<value> once (then a cookie) - for sharing through a tunnel.
ACCESS_TOKEN = os.environ.get("PROOFDASH_TOKEN", "")

INSTALLED_APPS = ["django.contrib.staticfiles", "proofs"]
MIDDLEWARE = ["django.middleware.common.CommonMiddleware", "proofs.middleware.TokenGate"]
ROOT_URLCONF = "proofdash.urls"
TEMPLATES = [{
    "BACKEND": "django.template.backends.django.DjangoTemplates",
    "DIRS": [],
    "APP_DIRS": True,
    "OPTIONS": {"context_processors": []},
}]
WSGI_APPLICATION = "proofdash.wsgi.application"
DATABASES = {}
LANGUAGE_CODE = "ko-kr"
TIME_ZONE = "Asia/Seoul"
USE_I18N = False
USE_TZ = False
STATIC_URL = "static/"
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
