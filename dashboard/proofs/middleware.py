"""Optional access token for a dashboard shared through a tunnel (settings.ACCESS_TOKEN)."""
import hmac

from django.conf import settings
from django.http import HttpResponseForbidden, HttpResponseRedirect

COOKIE = "pd_token"


class TokenGate:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        token = settings.ACCESS_TOKEN
        if not token:
            return self.get_response(request)
        given = request.GET.get("token")
        if given is not None and hmac.compare_digest(given, token):
            resp = HttpResponseRedirect(request.path)          # drop the token from the address bar
            resp.set_cookie(COOKIE, token, httponly=True, samesite="Lax", secure=request.is_secure(), max_age=30 * 86400)
            return resp
        if hmac.compare_digest(request.COOKIES.get(COOKIE, ""), token):
            return self.get_response(request)
        return HttpResponseForbidden("access token required")
