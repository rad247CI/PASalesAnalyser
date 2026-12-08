"""Prospect phone numbers are kept only as a keyed hash.

The same number always gives the same hash, so calls from one number can still be linked, but
the number cannot be read back. A plain hash would not do: every Australian phone number can be
tried in minutes. The key (PHONE_HASH_KEY, or the app's secret key if that is not set) lives in
the environment, never in the database, so a copy of the database alone does not reveal numbers.
Changing the key changes every new hash, so set it once and keep it.
"""
import hashlib
import hmac
import os
import re


def _key():
    key = (os.environ.get("PHONE_HASH_KEY") or os.environ.get("FLASK_SECRET_KEY")
           or os.environ.get("SESSION_SECRET") or "")
    return key.encode("utf-8") or None


def normalise(phone):
    """Digits only, with +61 written as a leading 0, so the same number always matches."""
    digits = re.sub(r"\D", "", str(phone or ""))
    if digits.startswith("61") and len(digits) == 11:
        digits = "0" + digits[2:]
    return digits or None


def hash_phone(phone):
    """64-character keyed hash of the number, or None when there is no number or no key."""
    digits, key = normalise(phone), _key()
    if not digits or not key:
        return None
    return hmac.new(key, digits.encode("utf-8"), hashlib.sha256).hexdigest()
