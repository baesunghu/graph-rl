from django.http import JsonResponse
from django.shortcuts import render

from . import data


def index(request):
    resp = render(request, "proofs/index.html")
    resp["Cache-Control"] = "no-store"   # always the current page after an update
    return resp


def api_overview(request):
    resp = JsonResponse(data.overview())
    resp["Cache-Control"] = "no-store"
    return resp
