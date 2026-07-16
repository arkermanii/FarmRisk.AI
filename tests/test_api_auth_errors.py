"""
Offline unit tests for the framework-free API building blocks: API-key
resolution/validation and the canonical error envelope. These run without
FastAPI installed (the pure logic lives in src/api/auth.py and src/api/errors.py).
"""

from __future__ import annotations

import pytest

from src.api.auth import load_api_keys, is_authorized, INSECURE_DEV_KEY
from src.api.errors import error_envelope, status_to_code, ERROR_STATUS, new_request_id


# --------------------------------------------------------------------------- #
# API-key resolution & validation
# --------------------------------------------------------------------------- #

def test_load_keys_from_env_list():
    keys = load_api_keys({"FARMRISK_API_KEYS": "abc, def ,ghi"})
    assert keys == ["abc", "def", "ghi"]


def test_load_keys_insecure_dev():
    keys = load_api_keys({"FARMRISK_ALLOW_INSECURE": "1"})
    assert keys == [INSECURE_DEV_KEY]


def test_load_keys_fails_closed_when_unset():
    assert load_api_keys({}) == []


def test_is_authorized_paths():
    keys = ["k1", "k2"]
    assert is_authorized("k2", keys) is True
    assert is_authorized("nope", keys) is False
    assert is_authorized(None, keys) is False
    assert is_authorized("k1", []) is False       # fail closed with no keys


# --------------------------------------------------------------------------- #
# Error envelope
# --------------------------------------------------------------------------- #

def test_error_envelope_shape_and_status():
    env = error_envelope("bad_request", "boom", request_id="rid-1")
    assert env["error"]["code"] == "bad_request"
    assert env["error"]["status"] == 400
    assert env["error"]["request_id"] == "rid-1"
    assert env["error"]["message"] == "boom"


def test_error_envelope_explicit_status_and_extra():
    env = error_envelope("unprocessable_entity", "bad", status=422,
                         extra={"details": [{"loc": "x"}]})
    assert env["error"]["status"] == 422
    assert env["error"]["details"] == [{"loc": "x"}]


def test_status_to_code_roundtrip():
    for code, st in ERROR_STATUS.items():
        assert status_to_code(st) == code


def test_new_request_id_unique():
    assert new_request_id() != new_request_id()
