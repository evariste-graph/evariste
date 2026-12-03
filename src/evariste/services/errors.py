"""Errors a use case raises when it refuses a request.

Services stay transport-agnostic: they raise these, and the gateway maps
``status_code`` to the HTTP answer (:func:`evariste.api.errors.install_error_handlers`).
"""

from __future__ import annotations


class ServiceError(Exception):
    status_code = 400

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class Forbidden(ServiceError):
    status_code = 403


class NotFound(ServiceError):
    status_code = 404


class Conflict(ServiceError):
    status_code = 409


class PaymentRequired(ServiceError):
    status_code = 402


class TooLarge(ServiceError):
    status_code = 413


class UnsupportedMedia(ServiceError):
    status_code = 415


class Unavailable(ServiceError):
    status_code = 503
