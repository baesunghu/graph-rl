from django.urls import path

from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("api/overview", views.api_overview, name="api_overview"),
]
