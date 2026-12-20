import asyncio
import time
from contextlib import asynccontextmanager

import httpx

from voice_agent.api import create_app
from voice_agent.control import Sessions

CALL = {"borrower_id": "LF001"}


@asynccontextmanager
async def authenticated(app, settings):
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://localhost:8000",
        headers={"origin": settings.public_origin},
    )
    result = await client.post("/voice/access", json={"code": settings.demo_access_code})
    assert result.status_code == 200
    assert "HttpOnly" in result.headers["set-cookie"]
    assert "SameSite=strict" in result.headers["set-cookie"]
    try:
        yield client
    finally:
        await client.aclose()


async def test_auth_origin_ownership_and_capacity(settings):
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://localhost:8000"
        ) as anonymous:
            assert (await anonymous.post("/voice/sessions", json=CALL)).status_code == 403
            assert (
                await anonymous.post(
                    "/voice/sessions", json=CALL, headers={"origin": settings.public_origin}
                )
            ).status_code == 401
        async with (
            authenticated(app, settings) as client,
            authenticated(app, settings) as other,
        ):
            responses = await asyncio.gather(
                client.post("/voice/sessions", json=CALL), other.post("/voice/sessions", json=CALL)
            )
            assert sorted(r.status_code for r in responses) == [201, 409]
            index = next(i for i, r in enumerate(responses) if r.status_code == 201)
            creator, stranger = (client, other) if index == 0 else (other, client)
            sid = responses[index].json()["id"]
            assert (await stranger.delete(f"/voice/sessions/{sid}")).status_code == 404
            assert (await stranger.get(f"/voice/sessions/{sid}/events")).status_code == 404
            beat = await creator.post(f"/voice/sessions/{sid}/heartbeat")
            assert abs(beat.json()["server_time"] - time.time()) < 5
            assert (
                await creator.post(f"/voice/sessions/{sid}/turn", json={"text": "Namaste"})
            ).status_code == 200
            await app.state.sessions.current.engine.task
            events = (await creator.get(f"/voice/sessions/{sid}/events")).json()
            assert any(e["type"] == "transcript" for e in events)
            assert (await creator.delete(f"/voice/sessions/{sid}")).status_code == 204
            assert app.state.sessions.current is None
            assert (await stranger.post("/voice/sessions", json=CALL)).status_code == 201


async def test_reservation_expires_at_30_seconds_and_liveness_at_15(settings):
    now = [100.0]
    sessions = Sessions(settings, clock=lambda: now[0])
    r = await sessions.reserve("owner", "LF001")
    now[0] = 129.9
    assert not sessions.expired(r)
    now[0] = 130
    assert sessions.expired(r)
    r.joined = True
    r.seen = 130
    now[0] = 144.9
    assert not sessions.expired(r)
    now[0] = 145
    assert sessions.expired(r)


async def test_health_distinguishes_missing_and_fake(settings):
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            assert (await client.get("/health")).json()["status"] == "ready"
            settings.demo_access_code = "short"
            result = (await client.get("/health")).json()
            assert result["status"] == "missing_configuration"
            assert "internal_secret" not in str(result)


async def test_worker_callbacks_require_secret_and_existing_session(settings):
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        async with authenticated(app, settings) as client:
            assert (await client.post("/internal/worker", json={"ready": True})).status_code == 403
            headers = {"Authorization": "Bearer " + settings.internal_secret}
            assert (
                await client.post("/internal/worker", json={"ready": True}, headers=headers)
            ).status_code == 200
            assert app.state.worker["seen"] <= time.monotonic()
            assert (
                await client.post("/internal/sessions/nope", json={"joined": True}, headers=headers)
            ).status_code == 404


async def test_access_rate_limit(settings):
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={"origin": settings.public_origin},
        ) as client:
            visitor = {"cf-connecting-ip": "203.0.113.7"}
            for _ in range(10):
                assert (
                    await client.post("/voice/access", json={"code": "wrong"}, headers=visitor)
                ).status_code == 401
            assert (
                await client.post("/voice/access", json={"code": "wrong"}, headers=visitor)
            ).status_code == 429
            # Another client (here, the operator on loopback) is not locked out.
            assert (
                await client.post("/voice/access", json={"code": settings.demo_access_code})
            ).status_code == 200


async def test_internal_routes_are_not_served_through_the_tunnel(settings):
    app = create_app(settings)
    headers = {"authorization": "Bearer " + settings.internal_secret}
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            tunneled = {**headers, "cf-connecting-ip": "203.0.113.7"}
            assert (
                await client.post("/internal/worker", json={"ready": True}, headers=tunneled)
            ).status_code == 404
            assert (
                await client.post("/internal/worker", json={"ready": True}, headers=headers)
            ).status_code == 200


async def test_cloud_cleanup_failure_keeps_capacity_reserved(settings):
    class BrokenRooms:
        async def delete(self, reservation):
            raise RuntimeError("cloud_unavailable")

        async def close(self):
            pass

    app = create_app(settings, rooms=BrokenRooms())
    async with app.router.lifespan_context(app):
        async with authenticated(app, settings) as client:
            sid = (await client.post("/voice/sessions", json=CALL)).json()["id"]
            assert (await client.delete(f"/voice/sessions/{sid}")).status_code == 503
            assert (await client.post("/voice/sessions", json=CALL)).status_code == 409
            assert app.state.sessions.current.ending


async def test_live_health_accepts_reference_qwen_lora_model_name(settings):
    from voice_agent.health import dependencies

    settings.voice_mode = "live"
    settings.qwen_model = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit"
    settings.llm_model = "hosted-model"
    settings.gemma_health_url = "http://gemma/health"
    settings.qwen_health_url = "http://qwen/health"
    settings.llm_health_url = "http://llm/models"
    bodies = {
        "gemma": {"status": "healthy"},
        "qwen": {"ok": True, "loaded_models": [settings.qwen_model + "+lora:org/hindi-lora"]},
        "llm": {"data": [{"id": "hosted-model"}]},
    }
    transport = httpx.MockTransport(lambda r: httpx.Response(200, json=bodies[r.url.host]))
    async with httpx.AsyncClient(transport=transport) as client:
        assert await dependencies(settings, client) == {
            "gemma": "ready",
            "qwen": "ready",
            "llm": "ready",
        }
        bodies["qwen"]["loaded_models"] = []
        assert (await dependencies(settings, client))["qwen"] == "model_not_loaded"


async def test_open_access_without_code_still_identifies_session_owner(settings):
    settings.demo_access_code = ""
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        health = (
            await httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://localhost:8000"
            ).get("/health")
        ).json()
        assert health["status"] == "ready" and health["access"] == "open"
        async with authenticated(app, settings) as client, authenticated(app, settings) as other:
            sid = (await client.post("/voice/sessions", json=CALL)).json()["id"]
            assert (await other.post("/voice/sessions", json=CALL)).status_code == 409
            assert (await other.delete(f"/voice/sessions/{sid}")).status_code == 404
            assert (await client.delete(f"/voice/sessions/{sid}")).status_code == 204


async def test_configured_code_rejects_empty_code(settings):
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://localhost:8000",
            headers={"origin": settings.public_origin},
        ) as client:
            assert (await client.get("/health")).json()["access"] == "code"
            assert (await client.post("/voice/access", json={"code": ""})).status_code == 401


async def test_a_call_needs_a_known_borrower_and_the_list_needs_access(settings):
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://localhost:8000"
        ) as anonymous:
            assert (await anonymous.get("/borrowers")).status_code == 401
        async with authenticated(app, settings) as client:
            assert len((await client.get("/borrowers")).json()) == 10
            unknown = await client.post("/voice/sessions", json={"borrower_id": "LF999"})
            assert unknown.status_code == 404
            assert app.state.sessions.current is None
            assert (await client.post("/voice/sessions", json=CALL)).status_code == 201
            assert app.state.sessions.current.borrower_id == "LF001"


async def test_an_outcome_is_shown_only_to_the_person_who_made_the_call(settings):
    record = {
        "borrower_id": "LF001",
        "verified": True,
        "outcome": "already_paid",
        "promise_to_pay_date": None,
        "payment_link_sent": False,
        "escalate_to_human": False,
        "notes": "Paid yesterday.",
    }
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        async with authenticated(app, settings) as client, authenticated(app, settings) as other:
            sid = (await client.post("/voice/sessions", json=CALL)).json()["id"]
            assert (await client.get(f"/voice/outcomes/{sid}")).json() is None
            assert (await client.post(f"/internal/outcomes/{sid}", json=record)).status_code == 403
            headers = {"Authorization": "Bearer " + settings.internal_secret}
            reported = await client.post(f"/internal/outcomes/{sid}", json=record, headers=headers)
            assert reported.status_code == 200
            assert (await client.get(f"/voice/outcomes/{sid}")).json() == record
            assert (await other.get(f"/voice/outcomes/{sid}")).status_code == 404
