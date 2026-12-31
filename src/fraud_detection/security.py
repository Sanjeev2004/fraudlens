"""Single-process authentication for the ephemeral payment sandbox."""

import hashlib
import secrets
import time
from collections import deque
from threading import Lock
from typing import Annotated
from uuid import uuid4

import jwt
import pyotp
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import Depends, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field


class Code(BaseModel):
    code: str = Field(pattern=r"^[0-9]{6}$")


class Verify(Code):
    challenge: str = Field(max_length=64)


class Pin(BaseModel):
    pin: str = Field(pattern=r"^[0-9]{6}$")


class Register(Pin):
    username: str = Field(pattern=r"^C[0-9]{1,16}$")
    password: str = Field(min_length=12, max_length=256)


CUSTOMERS = ("C1", "C2")
ROLES = ("admin", "analyst", "auditor", *CUSTOMERS)
BEARER = HTTPBearer(auto_error=False)
TTL = 900


class Login(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


def install(app, passwords, dsn=None):
    if not set(ROLES[:3]) <= passwords.keys() <= set(ROLES) or not all(passwords.values()):
        raise ValueError("Invalid lab credentials")
    hasher = PasswordHasher()
    hashes = {u: hasher.hash(p) for u, p in passwords.items()}
    key = secrets.token_bytes(32)
    sessions = {}
    challenges = {}
    pins = {}
    failures = {}
    alerts = {}
    first_browser = {}
    enrollments = {}
    authenticators = {}
    last_step = {}

    def browser(request, user):
        fields = [
            user,
            request.headers.get("user-agent", ""),
            request.headers.get("accept-language", ""),
        ]
        return hashlib.blake2s("\0".join(fields).encode(), key=key).digest()

    limits = {}
    lock = Lock()
    audit = deque(maxlen=2000)

    def limit(identity, count):
        with lock:
            now = time.monotonic()
            window = limits.setdefault(identity, deque())
            while window and window[0] <= now - 60:
                window.popleft()
            if len(window) >= count:
                raise HTTPException(
                    429,
                    "Rate limit exceeded",
                    headers={"Retry-After": str(int(window[0] + 60 - now) + 1)},
                )
            window.append(now)

    @app.middleware("http")
    async def log(request: Request, call_next):
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["Cache-Control"] = "no-store"
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Referrer-Policy"] = "no-referrer"
            response.headers["X-Frame-Options"] = "DENY"
            return response
        finally:
            route = request.scope.get("route")
            if route and (request.method != "GET" or status >= 400 or route.path == "/auth/audit"):
                with lock:
                    audit.append(
                        {
                            "time": int(time.time()),
                            "user": getattr(request.state, "user", "anonymous"),
                            "route": route.path,
                            "method": request.method,
                            "status": status,
                            "payment": str(request.path_params.get("payment_id", "")),
                        }
                    )

    def suspicious(user):
        with lock:
            now = int(time.time())
            recent = [t for t in failures.get(user, []) if now - t < 300]
            failures[user] = [*recent[-2:], now]
            if len(recent) >= 2:
                alerts[user] = now
                audit.append(
                    {
                        "time": now,
                        "user": user,
                        "route": "/auth/login",
                        "method": "ALERT",
                        "status": 401,
                        "payment": "",
                    }
                )

    if dsn:

        @app.post("/auth/register", status_code=201)
        def register(body: Register, request: Request):
            import psycopg

            from fraud_detection.ledger import account

            limit(("register", request.client.host if request.client else "local"), 5)
            password_hash, pin_hash = hasher.hash(body.password), hasher.hash(body.pin)
            try:
                with psycopg.connect(dsn) as db:
                    aid = account(db, body.username)
                    db.execute("INSERT INTO ledger.customers(account_id) VALUES (%s)", (aid,))
            except psycopg.errors.UniqueViolation:
                raise HTTPException(409, "Account already exists") from None
            with lock:
                hashes[body.username] = password_hash
                pins[body.username] = pin_hash
            return {"kyc": "PENDING"}

    @app.post("/auth/login")
    def login(body: Login, request: Request):
        limit(("login", request.client.host if request.client else "local"), 8)
        try:
            valid = hasher.verify(hashes.get(body.username, hashes["admin"]), body.password)
        except VerifyMismatchError:
            valid = False
        if not valid or body.username not in hashes:
            if body.username in hashes:
                suspicious(body.username)
            raise HTTPException(401, "Invalid credentials")
        if body.username.startswith("C"):
            challenge = secrets.token_urlsafe(24)
            code = f"{secrets.randbelow(1000000):06d}"
            with lock:
                for sid in list(challenges):
                    if challenges[sid][2] <= time.monotonic():
                        del challenges[sid]
                if body.username in authenticators:
                    code = None
                challenges[challenge] = [body.username, code, time.monotonic() + 120, 3]
            return {"challenge": challenge, "demo_code": code}
        return issue(body.username, request)

    @app.post("/auth/verify")
    def verify(body: Verify, request: Request):
        with lock:
            record = challenges.pop(body.challenge, None)
            if not record or record[2] <= time.monotonic():
                raise HTTPException(403, "Expired challenge. Sign in again")
            user = record[0]
            step = int(time.time()) // 30
            if user in authenticators:
                valid = (
                    record[1] is None
                    and step > last_step[user]
                    and secrets.compare_digest(
                        pyotp.TOTP(authenticators[user]).generate_otp(step), body.code
                    )
                )
                if valid:
                    last_step[user] = step
            else:
                valid = secrets.compare_digest(record[1], body.code)
            if not valid and record[3] > 1:
                record[3] -= 1
                challenges[body.challenge] = record
        if not valid:
            suspicious(record[0])
            raise HTTPException(403, "Invalid code")
        return issue(record[0], request, record[1] is not None)

    def issue(user, request, demo=False):
        now = int(time.time())
        request.state.user = user
        claims = {
            "sub": user,
            "iat": now,
            "exp": now + TTL,
            "jti": str(uuid4()),
            "iss": "fraudlens",
            "aud": "wallet",
        }
        with lock:
            if demo and user in authenticators:
                raise HTTPException(403, "Authenticator required")
            first_browser.setdefault(user, browser(request, user))
            for sid in [s for s, (_, expiry) in sessions.items() if expiry <= now]:
                del sessions[sid]
            sessions[claims["jti"]] = (user, claims["exp"])
        return {
            "access_token": jwt.encode(claims, key, algorithm="HS256"),
            "role": user,
            "token_type": "bearer",
            "expires_in": TTL,
        }

    def auth(
        request: Request,
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(BEARER)],
    ):
        try:
            claims = jwt.decode(
                credentials.credentials if credentials else "",
                key,
                algorithms=["HS256"],
                issuer="fraudlens",
                audience="wallet",
                options={"require": ["sub", "exp", "iat", "jti"]},
            )
        except jwt.InvalidTokenError:
            raise HTTPException(
                401, "Sign in required", headers={"WWW-Authenticate": "Bearer"}
            ) from None
        user = claims["sub"]
        with lock:
            if user not in hashes or claims["jti"] not in sessions:
                raise HTTPException(401, "Inactive session")
            request.state.browser_changed = first_browser[user] != browser(request, user)
            request.state.recent_failures = alerts.get(user, 0) > time.time() - 300
        request.state.user = user
        route = request.scope["route"].path
        if route in (
            "/auth/logout",
            "/auth/sessions",
            "/auth/revoke-others",
            "/auth/pin",
            "/auth/totp/start",
            "/auth/totp/confirm",
        ):
            return claims
        limit(("session", user), 120)
        if user.startswith("C"):
            if request.path_params.get("ref") != user or (request.method, route) not in {
                ("GET", "/customers/{ref}/statement"),
                ("GET", "/customers/{ref}/loans"),
                ("POST", "/customers/{ref}/loans"),
                ("POST", "/customers/{ref}/loans/{loan_id}/repay"),
                ("POST", "/customers/{ref}/movements"),
                ("POST", "/customers/{ref}/upi"),
                ("PUT", "/customers/{ref}/beneficiaries/{other}"),
                ("DELETE", "/customers/{ref}/beneficiaries/{other}"),
            }:
                raise HTTPException(403, "Access limited to your own account")
            return claims
        if user != "admin" and not (
            request.method == "GET"
            and (route != "/auth/audit" or user == "auditor")
            or user == "analyst"
            and route
            in (
                "/analyst/reviews/{payment_id}",
                "/aml/{case_id}/review",
                "/analyst/notes/{payment_id}",
                "/analyst/models",
            )
            and request.method == "POST"
        ):
            raise HTTPException(403, "Insufficient permissions")
        return claims

    @app.get("/auth/sessions")
    def session_info(request: Request, claims: Annotated[dict, Depends(auth)]):
        user = claims["sub"]
        with lock:
            return {
                "active": sum(
                    owner == user and exp > time.time() for owner, exp in sessions.values()
                ),
                "pin_set": user in pins,
                "totp": user in authenticators,
                "last_alert": alerts.get(user),
                "browser_changed": request.state.browser_changed,
                "expires": claims["exp"],
            }

    @app.post("/auth/revoke-others")
    def revoke(claims: Annotated[dict, Depends(auth)]):
        with lock:
            for sid, (owner, _) in list(sessions.items()):
                if owner == claims["sub"] and sid != claims["jti"]:
                    del sessions[sid]
        return Response(status_code=204)

    @app.post("/auth/pin")
    def enroll(body: Pin, claims: Annotated[dict, Depends(auth)]):
        user = claims["sub"]
        if not user.startswith("C"):
            raise HTTPException(403, "Customer required")
        limit(("enroll", user), 5)
        encoded = hasher.hash(body.pin)
        with lock:
            if user in pins:
                raise HTTPException(409, "PIN already set")
            pins[user] = encoded
        return Response(status_code=204)

    def check_pin(user, pin):
        limit(("pin", user), 8)
        try:
            if pin and user in pins and hasher.verify(pins[user], pin):
                return
        except VerifyMismatchError:
            pass
        suspicious(user)
        raise HTTPException(403, "Transaction PIN required or incorrect")

    app.state.check_pin = check_pin

    @app.post("/auth/totp/start")
    def setup(body: Pin, claims: Annotated[dict, Depends(auth)]):
        user = claims["sub"]
        check_pin(user, body.pin)
        secret = pyotp.random_base32()
        with lock:
            if user in authenticators or claims["jti"] not in sessions:
                raise HTTPException(409, "Already enrolled or signed out")
            enrollments[user] = (claims["jti"], secret, time.monotonic() + 180)
        return {"secret": secret}

    @app.post("/auth/totp/confirm")
    def confirm(body: Code, claims: Annotated[dict, Depends(auth)]):
        user = claims["sub"]
        limit(("confirm", user), 5)
        with lock:
            sid, secret, deadline = enrollments.get(user, (None, None, 0))
            step = int(time.time()) // 30
            if (
                sid != claims["jti"]
                or sid not in sessions
                or deadline <= time.monotonic()
                or not secrets.compare_digest(pyotp.TOTP(secret).generate_otp(step), body.code)
            ):
                raise HTTPException(403, "Invalid or expired enrollment")
            authenticators[user] = secret
            last_step[user] = step
            del enrollments[user]
            for other, (owner, _) in list(sessions.items()):
                if owner == user and other != sid:
                    del sessions[other]
            for key_id, item in list(challenges.items()):
                if item[0] == user:
                    del challenges[key_id]
        return Response(status_code=204)

    @app.post("/auth/logout")
    def logout(claims: Annotated[dict, Depends(auth)]):
        with lock:
            sessions.pop(claims["jti"], None)
        return Response(status_code=204)

    @app.get("/auth/audit", dependencies=[Depends(auth)])
    def events():
        with lock:
            return list(reversed(audit))

    return auth
