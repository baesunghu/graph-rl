#!/usr/bin/env python
"""Proof dashboard (Django). Run: python dashboard/manage.py runserver 8765 --noreload"""
import os
import sys


def main():
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "proofdash.settings")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from django.core.management import execute_from_command_line
    execute_from_command_line(sys.argv)


if __name__ == "__main__":
    main()
