"""Repository root and environment variables.

Values in .env override variables already set in the shell, so an outdated API key in the
environment is never used."""
import os

from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT, ".env"), override=True)
