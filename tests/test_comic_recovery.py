"""4K durable comic recovery uses one private GET and never a paid POST."""

from io import BytesIO
from types import SimpleNamespace
from typing import Any
import asyncio
import importlib
import json
from threading import Event as ThreadEvent

import aiohttp
from PIL import Image
import pytest

from test_workspace import _PACKAGE, make_plugin as make_plugin


JOB_ID = "0d701537928d3d66a510056be508277f"
REQUEST_ID = f"comic-4k-{JOB_ID}"
MODEL = "gpt-image-2.6-sunburst"
OTHER_MODEL = "gpt-image-2-other"


def comic_image(image_format: str = "PNG", size: tuple[int, int] = (2160, 3840)) -> bytes:
    output = BytesIO()
    Image.new("RGB", size, "#c8788c").save(output, image_format)
    return output.getvalue()


async def configure_comic(
    plugin: Any,
    *,
    models: tuple[str, ...] = (MODEL,),
    base_url: str = "http://127.0.0.1:8791/v1",
    compatibility_mode: str = "auto",
) -> str:
    """Build the same named-instance route used by the production plugin."""
    await plugin.on_load()
    record = (await plugin.workspace_bootstrap())["providers"][0]
    payload = {key: record[key] for key in ("id", "kind", "name", "config")}
    payload["name"] = "Comic4K"
    payload["config"]["api_key"] = "fixture-comic-key"
    payload["config"]["base_url"] = base_url
    payload["config"]["models"] = list(models)
    payload["config"]["default_openai_compatibility_mode"] = compatibility_mode
    await plugin.workspace_provider_save(json.dumps(payload), plugin._platform_store.revision)
    qualified_model = f"{payload['name']}/{MODEL}"
    current = importlib.import_module(
        f"{_PACKAGE}.src.maimai_drawpic.infrastructure.storage.platforms"
    ).common_config(plugin.config.model_dump(mode="json"))
    current.pop("plugin", None)
    current["general"]["default_model"] = qualified_model
    await plugin.workspace_settings_save(json.dumps(current), plugin._platform_store.revision)
    return qualified_model


def create_unconfirmed(plugin: Any, qualified_model: str, code: str = "UPSTREAM_UNCONFIRMED"):
    record = plugin._task_store.create_task(
        session_key="",
        stream_id="",
        task_type="draw",
        prompt="",
        model=qualified_model,
        provider="openai",
        message="admitted",
        submission={
            "request_id": REQUEST_ID,
            "signature": "saved",
            "origin": "plugin",
            "prompt": "comic prompt",
        },
    )
    plugin._task_store.update_task(
        record.task_id,
        status="failed",
        message="unconfirmed",
        error={"code": code, "message": "unconfirmed", "retry_query": False, "retry_submit": False},
    )
    return record.task_id


def install_get(
    plugin: Any,
    monkeypatch: Any,
    qualified_model: str,
    responses: list[Any],
    calls: list[str],
    release: asyncio.Event | None = None,
) -> None:
    service = plugin._require_draw_service()

    async def get(self, job_id: str):
        calls.append(job_id)
        if release is not None:
            await release.wait()
        response = responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response

    async def paid_post(*args: Any, **kwargs: Any):
        raise AssertionError("recovery must never submit a paid request")

    platform = service.router.require_platform_for_model(qualified_model, "")[0]
    assert type(platform).__name__ == "InstanceImageProvider"
    assert type(platform.provider).__name__ == "RoutedOpenAIImage"
    assert platform.provider.upstream_model == MODEL
    monkeypatch.setattr(type(platform.provider.provider), "fetch_comic", get)
    monkeypatch.setattr(service, "_execute_request_plan", paid_post)
    monkeypatch.setattr(service.stream_service, "send_generated_images_with_fallback", paid_post)


async def wait_recovery(plugin: Any, task_id: str) -> None:
    while True:
        recovery = plugin._require_draw_service()._comic_recoveries.get(task_id)
        if recovery is None:
            return
        await recovery
        await asyncio.sleep(0)


async def settle(plugin: Any, task_id: str) -> dict[str, Any]:
    await wait_recovery(plugin, task_id)
    return await plugin.drawpic_task(task_id)


@pytest.mark.parametrize("image_format", ["PNG", "JPEG"])
def test_completed_recovery_reviews_persists_and_preserves_handoff_flag(
    make_plugin, monkeypatch, image_format
):
    async def run():
        plugin = make_plugin()
        qualified_model = await configure_comic(plugin)
        calls: list[str] = []
        try:
            task_id = create_unconfirmed(plugin, qualified_model)
            install_get(plugin, monkeypatch, qualified_model, [(200, comic_image(image_format))], calls)
            first = await plugin.drawpic_task(task_id)
            assert first["status"] == "running" and first["error"] is None and first["comic_transfer"] is True
            completed = await settle(plugin, task_id)
            assert completed["status"] == "completed" and completed["error"] is None
            assert completed["model"] == qualified_model
            assert completed["comic_transfer"] is True and completed["results_readable"] is True
            assert completed["delivery"] == {"requested": False, "status": "not_requested", "sent_count": 0}
            assert completed["images"][0]["width"] == 2160 and completed["images"][0]["height"] == 3840
            assert calls == [JOB_ID]
        finally:
            await plugin.on_unload()

    asyncio.run(run())


def test_pending_recovery_is_detached_coalesced_and_never_posts(make_plugin, monkeypatch):
    async def run():
        plugin = make_plugin()
        qualified_model = await configure_comic(plugin)
        calls: list[str] = []
        try:
            task_id = create_unconfirmed(plugin, qualified_model)
            release = asyncio.Event()
            install_get(
                plugin, monkeypatch, qualified_model, [(202, b""), (202, b"")], calls, release
            )
            first, second = await asyncio.gather(plugin.drawpic_task(task_id), plugin.drawpic_task(task_id))
            assert first["status"] == "running" and first["error"] is None and first["comic_transfer"] is True
            assert second["status"] == "running" and second["error"] is None and second["comic_transfer"] is True
            assert calls == [JOB_ID]
            release.set()
            await wait_recovery(plugin, task_id)
            pending = plugin._task_store.get_task(task_id)
            assert pending.status == "failed"
            assert pending.error["code"] == "UPSTREAM_UNCONFIRMED"
            cooling = await plugin.drawpic_task(task_id)
            assert cooling["status"] == "running" and cooling["error"] is None
            assert cooling["comic_transfer"] is True and calls == [JOB_ID]
            plugin._require_draw_service().clear_comic_cooldown(task_id)
            retried = await plugin.drawpic_task(task_id)
            assert retried["status"] == "running" and retried["error"] is None
            assert retried["comic_transfer"] is True
            await wait_recovery(plugin, task_id)
            assert calls == [JOB_ID, JOB_ID]
        finally:
            await plugin.on_unload()

    asyncio.run(run())


@pytest.mark.parametrize("response", [404, 409, 503, TimeoutError(), aiohttp.ClientConnectionError()])
def test_transient_gateway_results_stay_recoverable(make_plugin, monkeypatch, response):
    async def run():
        plugin = make_plugin()
        qualified_model = await configure_comic(plugin)
        calls: list[str] = []
        try:
            task_id = create_unconfirmed(plugin, qualified_model, "RESTART_UNCONFIRMED")
            expected = response if isinstance(response, BaseException) else (response, b"")
            install_get(plugin, monkeypatch, qualified_model, [expected], calls)
            await plugin.drawpic_task(task_id)
            await wait_recovery(plugin, task_id)
            pending = plugin._task_store.get_task(task_id)
            assert pending.status == "failed"
            assert pending.error["code"] == "RESTART_UNCONFIRMED"
            assert calls == [JOB_ID]
        finally:
            await plugin.on_unload()

    asyncio.run(run())


@pytest.mark.parametrize(
    "failure_stage",
    ["audit", "result-save", "result-save-partial", "terminal-persist"],
)
def test_recovery_stage_failure_keeps_unconfirmed_and_can_retry(
    make_plugin, monkeypatch, failure_stage
):
    async def run():
        plugin = make_plugin()
        qualified_model = await configure_comic(plugin)
        calls: list[str] = []
        service = plugin._require_draw_service()
        try:
            task_id = create_unconfirmed(plugin, qualified_model)
            image = comic_image()
            install_get(plugin, monkeypatch, qualified_model, [(200, image), (200, image)], calls)
            original_review = service.filter_reviewed_images
            original_save = service.result_store.save
            original_persist = service.persist_terminal
            failed_once = False

            async def review(*args, **kwargs):
                nonlocal failed_once
                if failure_stage == "audit" and not failed_once:
                    failed_once = True
                    raise TimeoutError("audit timeout")
                return await original_review(*args, **kwargs)

            def save(*args, **kwargs):
                nonlocal failed_once
                if failure_stage.startswith("result-save") and not failed_once:
                    failed_once = True
                    if failure_stage == "result-save-partial":
                        service.result_store._directory(args[0]).mkdir(parents=True)
                    raise OSError("result storage unavailable")
                return original_save(*args, **kwargs)

            async def persist_terminal(*args, **kwargs):
                nonlocal failed_once
                if failure_stage == "terminal-persist" and kwargs.get("status") == "completed" and not failed_once:
                    failed_once = True
                    raise TimeoutError("terminal persist timeout")
                return await original_persist(*args, **kwargs)

            monkeypatch.setattr(service, "filter_reviewed_images", review)
            monkeypatch.setattr(service.result_store, "save", save)
            monkeypatch.setattr(service, "persist_terminal", persist_terminal)

            first = await plugin.drawpic_task(task_id)
            assert first["status"] == "running"
            await wait_recovery(plugin, task_id)
            durable = plugin._task_store.get_task(task_id)
            assert durable.status == "failed"
            assert durable.error["code"] == "UPSTREAM_UNCONFIRMED"
            assert durable.generated_count == 1

            retried = await plugin.drawpic_task(task_id)
            assert retried["status"] == "running" and retried["error"] is None
            completed = await settle(plugin, task_id)
            assert completed["status"] == "completed" and completed["error"] is None
            assert completed["results_readable"] is True
            assert completed["delivery"] == {
                "requested": False,
                "status": "not_requested",
                "sent_count": 0,
            }
            assert calls == [JOB_ID, JOB_ID]
        finally:
            await plugin.on_unload()

    asyncio.run(run())


def test_cancelled_result_save_waits_and_next_query_recovers_without_duplicate_save(
    make_plugin, monkeypatch
):
    async def run():
        plugin = make_plugin()
        qualified_model = await configure_comic(plugin)
        calls: list[str] = []
        service = plugin._require_draw_service()
        save_entered, save_release = ThreadEvent(), ThreadEvent()
        saves = 0
        try:
            task_id = create_unconfirmed(plugin, qualified_model)
            image = comic_image()
            install_get(plugin, monkeypatch, qualified_model, [(200, image), (200, image)], calls)
            original_save = service.result_store.save

            def save(*args, **kwargs):
                nonlocal saves
                saves += 1
                if saves == 1:
                    save_entered.set()
                    assert save_release.wait(5)
                return original_save(*args, **kwargs)

            monkeypatch.setattr(service.result_store, "save", save)
            first = await plugin.drawpic_task(task_id)
            assert first["status"] == "running"
            assert await asyncio.to_thread(save_entered.wait, 1)
            durable = plugin._task_store.get_task(task_id)
            assert durable.status == "failed"
            assert durable.error["code"] == "UPSTREAM_UNCONFIRMED"
            assert durable.generated_count == 1

            recovery = service._comic_recoveries[task_id]
            recovery.cancel()
            await asyncio.sleep(0)
            assert not recovery.done()
            save_release.set()
            await asyncio.gather(recovery, return_exceptions=True)
            assert plugin._task_store.get_task(task_id).status == "failed"
            assert plugin._task_store.get_task(task_id).error["code"] == "UPSTREAM_UNCONFIRMED"

            retried = await plugin.drawpic_task(task_id)
            assert retried["status"] == "running" and retried["error"] is None
            completed = await settle(plugin, task_id)
            assert completed["status"] == "completed" and completed["error"] is None
            assert saves == 1
            assert calls == [JOB_ID, JOB_ID]
        finally:
            save_release.set()
            await plugin.on_unload()

    asyncio.run(run())


def test_410_is_the_only_gateway_terminal_failure(make_plugin, monkeypatch):
    async def run():
        plugin = make_plugin()
        qualified_model = await configure_comic(plugin)
        calls: list[str] = []
        try:
            task_id = create_unconfirmed(plugin, qualified_model, "RESTART_UNCONFIRMED")
            install_get(plugin, monkeypatch, qualified_model, [(410, b"")], calls)
            await plugin.drawpic_task(task_id)
            failed = await settle(plugin, task_id)
            assert failed["status"] == "failed"
            assert failed["error"]["code"] == "RESULT_UNAVAILABLE"
            assert not failed["error"]["retry_query"] and not failed["error"]["retry_submit"]
            assert failed["comic_transfer"] is True and calls == [JOB_ID]
        finally:
            await plugin.on_unload()

    asyncio.run(run())


@pytest.mark.parametrize(
    "case, image_format, size",
    [
        ("wrong-size", "PNG", (2160, 3841)),
        ("wrong-format", "WEBP", (2160, 3840)),
    ],
)
def test_invalid_comic_image_becomes_terminal_without_retry(make_plugin, monkeypatch, case, image_format, size):
    async def run():
        plugin = make_plugin()
        qualified_model = await configure_comic(plugin)
        calls: list[str] = []
        try:
            task_id = create_unconfirmed(plugin, qualified_model)
            install_get(plugin, monkeypatch, qualified_model, [(200, comic_image(image_format, size))], calls)
            await plugin.drawpic_task(task_id)
            failed = await settle(plugin, task_id)
            assert failed["status"] == "failed"
            assert failed["message"] == "漫画原图校验失败，未重新提交"
            assert failed["error"]["code"] == "RESULT_UNAVAILABLE"
            assert not failed["error"]["retry_query"] and not failed["error"]["retry_submit"]
            assert calls == [JOB_ID]
        finally:
            await plugin.on_unload()

    asyncio.run(run())


def test_non_comic_or_streamed_task_is_not_recovered(make_plugin):
    async def run():
        plugin = make_plugin()
        qualified_model = await configure_comic(plugin)
        try:
            ordinary = plugin._task_store.create_task(
                session_key="",
                stream_id="",
                task_type="draw",
                prompt="",
                model=qualified_model,
                provider="openai",
                message="admitted",
                submission={"request_id": "ordinary-request-01", "signature": "saved", "origin": "plugin"},
            )
            streamed = plugin._task_store.create_task(
                session_key="session",
                stream_id="stream",
                task_type="draw",
                prompt="",
                model=qualified_model,
                provider="openai",
                message="admitted",
                submission={"request_id": REQUEST_ID, "signature": "saved", "origin": "plugin"},
            )
            assert (await plugin.drawpic_task(ordinary.task_id))["comic_transfer"] is False
            assert (await plugin.drawpic_task(streamed.task_id))["comic_transfer"] is False
            assert not plugin._require_draw_service().background_tasks
        finally:
            await plugin.on_unload()

    asyncio.run(run())


def test_comic_transfer_flag_matches_short_alias_from_pending_through_completed(make_plugin):
    async def run():
        plugin = make_plugin()
        await configure_comic(plugin)
        try:
            record = plugin._task_store.create_task(
                session_key="",
                stream_id="",
                task_type="draw",
                prompt="",
                model=MODEL,
                provider="openai",
                message="admitted",
                submission={"request_id": REQUEST_ID, "signature": "saved", "origin": "plugin"},
            )
            pending = await plugin.drawpic_task(record.task_id)
            plugin._task_store.update_task(record.task_id, status="running", message="running")
            running = await plugin.drawpic_task(record.task_id)
            plugin._task_store.update_task(record.task_id, status="completed", message="completed")
            completed = await plugin.drawpic_task(record.task_id)
            assert pending["status"] == "pending" and pending["comic_transfer"] is True
            assert running["status"] == "running" and running["comic_transfer"] is True
            assert completed["status"] == "completed" and completed["comic_transfer"] is True
            assert not plugin._require_draw_service().background_tasks
        finally:
            await plugin.on_unload()

    asyncio.run(run())


@pytest.mark.parametrize(
    "case",
    ["other-model", "not-loopback", "chat-completions", "non-openai-provider"],
)
def test_comic_transfer_requires_confirmed_route(make_plugin, case):
    async def run():
        plugin = make_plugin()
        await configure_comic(
            plugin,
            models=(MODEL, OTHER_MODEL),
            base_url="https://example.invalid/v1" if case == "not-loopback" else "http://127.0.0.1:8791/v1",
            compatibility_mode="chat_completions" if case == "chat-completions" else "auto",
        )
        try:
            model = f"Comic4K/{OTHER_MODEL}" if case == "other-model" else f"Comic4K/{MODEL}"
            record = plugin._task_store.create_task(
                session_key="",
                stream_id="",
                task_type="draw",
                prompt="",
                model=model,
                provider="google" if case == "non-openai-provider" else "openai",
                message="admitted",
                submission={"request_id": REQUEST_ID, "signature": "saved", "origin": "plugin"},
            )
            result = await plugin.drawpic_task(record.task_id)
            assert result["comic_transfer"] is False
            assert not plugin._require_draw_service().background_tasks
        finally:
            await plugin.on_unload()

    asyncio.run(run())


def test_provider_fetch_enforces_global_image_limit():
    provider_module = __import__(
        f"{_PACKAGE}.src.maimai_drawpic.infrastructure.providers.openai",
        fromlist=["OpenaiImage"],
    )
    images = __import__(
        f"{_PACKAGE}.src.maimai_drawpic.infrastructure.media.images",
        fromlist=["MAX_IMAGE_BYTES"],
    )
    provider = provider_module.OpenaiImage("fixture-key", "http://localhost:8791/v1")
    assert images.MAX_IMAGE_BYTES == 25 * 1024 * 1024
    assert provider._comic_gateway_enabled()
    assert asyncio.run(provider.fetch_comic("not-a-job")) == (404, b"")


@pytest.mark.parametrize(
    "model, base_url, mode, expected_header",
    [
        (MODEL, "http://127.0.0.1:8791/v1", "images_api", True),
        (MODEL, "http://127.0.0.1:8791/v1", "auto", True),
        (OTHER_MODEL, "http://127.0.0.1:8791/v1", "images_api", False),
        (MODEL, "https://example.invalid/v1", "images_api", False),
        (MODEL, "http://127.0.0.1:8791/v1", "chat_completions", False),
    ],
)
def test_text_to_image_comic_header_only_for_eligible_images_api(
    monkeypatch, model, base_url, mode, expected_header
):
    provider_module = importlib.import_module(
        f"{_PACKAGE}.src.maimai_drawpic.infrastructure.providers.openai"
    )
    provider = provider_module.OpenaiImage("fixture-key", base_url, compatibility_mode=mode)
    calls: list[tuple[str, bool]] = []
    image = comic_image("PNG", (8, 8))

    async def metadata():
        provider._model_endpoint_types = {}

    async def post(url, payload):
        del payload
        calls.append((url, "X-MaiBot-Comic-Job" in provider._build_headers(True)))
        if url.endswith("/chat/completions"):
            return {"fixture": "chat"}
        return {"data": [{"b64_json": __import__("base64").b64encode(image).decode()}]}

    async def extract_chat(response):
        del response
        return [image]

    monkeypatch.setattr(provider, "_load_model_endpoint_types", metadata)
    monkeypatch.setattr(provider, "_post_json", post)
    monkeypatch.setattr(provider, "_extract_chat_completion_images", extract_chat)

    async def run():
        with provider_module.comic_job_scope(
            SimpleNamespace(stream_id="", submission={"origin": "plugin", "request_id": REQUEST_ID})
        ):
            assert await provider.generate_images("comic", model) == [image]

    asyncio.run(run())
    assert len(calls) == 1
    assert calls[0][1] is expected_header
    assert calls[0][0].endswith(
        "/chat/completions" if mode == "chat_completions" else "/images/generations"
    )


@pytest.mark.parametrize(("model", "expected_header"), [(MODEL, True), (OTHER_MODEL, False)])
def test_edit_comic_header_only_for_eligible_images_api(monkeypatch, model, expected_header):
    provider_module = importlib.import_module(
        f"{_PACKAGE}.src.maimai_drawpic.infrastructure.providers.openai"
    )
    provider = provider_module.OpenaiImage(
        "fixture-key", "http://127.0.0.1:8791/v1", compatibility_mode="auto"
    )
    calls: list[bool] = []
    image = comic_image("PNG", (8, 8))

    async def metadata():
        provider._model_endpoint_types = {}

    async def post_form(url, form):
        del url, form
        calls.append("X-MaiBot-Comic-Job" in provider._build_headers())
        return {"data": [{"b64_json": __import__("base64").b64encode(image).decode()}]}

    monkeypatch.setattr(provider, "_load_model_endpoint_types", metadata)
    monkeypatch.setattr(provider, "_post_form", post_form)

    async def run():
        with provider_module.comic_job_scope(
            SimpleNamespace(stream_id="", submission={"origin": "plugin", "request_id": REQUEST_ID})
        ):
            assert await provider.edit_images("comic", model, [image]) == [image]

    asyncio.run(run())
    assert calls == [expected_header]


class _ComicResponse:
    def __init__(self, status: int) -> None:
        self.status = status
        self.headers = {"x-request-id": "fixture-request"}
        self.charset = "utf-8"
        self.content = SimpleNamespace(iter_chunked=self._iter_chunked)

    async def _iter_chunked(self, size: int):
        del size
        yield b'{"error":{"code":"fixture","message":"fixture"}}'


@pytest.mark.parametrize("status", [202, 409, 500, 503])
def test_comic_submission_unknown_responses_cannot_resubmit(status):
    provider_module = importlib.import_module(
        f"{_PACKAGE}.src.maimai_drawpic.infrastructure.providers.openai"
    )
    errors = importlib.import_module(f"{_PACKAGE}.src.maimai_drawpic.domain.errors")
    provider = provider_module.OpenaiImage("fixture-key", "http://127.0.0.1:8791/v1")

    async def run():
        with provider_module.comic_job_scope(
            SimpleNamespace(
                stream_id="",
                submission={"origin": "plugin", "request_id": REQUEST_ID},
            )
        ):
            with provider._comic_submission_scope(MODEL):
                with pytest.raises(errors.ProviderOutcomeUnknown) as captured:
                    await provider._http_error(
                        _ComicResponse(status), "http://127.0.0.1:8791/v1/images/generations", 0.1
                    )
        assert not captured.value.retryable and not captured.value.allow_fallback

    asyncio.run(run())


@pytest.mark.parametrize("status", [400, 401, 404, 410, 422])
def test_comic_submission_rejections_cannot_retry_or_fallback(status):
    provider_module = importlib.import_module(
        f"{_PACKAGE}.src.maimai_drawpic.infrastructure.providers.openai"
    )
    provider = provider_module.OpenaiImage("fixture-key", "http://localhost:8791/v1")

    async def run():
        with provider_module.comic_job_scope(
            SimpleNamespace(
                stream_id="",
                submission={"origin": "plugin", "request_id": REQUEST_ID},
            )
        ):
            with provider._comic_submission_scope(MODEL):
                failure = await provider._http_error(
                    _ComicResponse(status), "http://localhost:8791/v1/images/generations", 0.1
                )
        assert failure.status == status
        assert not failure.retryable and not failure.allow_fallback
        assert not failure.outcome_unknown and not failure.can_retry_endpoint

    asyncio.run(run())


@pytest.mark.parametrize("status", [400, 401, 404, 410, 422])
def test_non_comic_http_error_keeps_original_4xx_behavior(status):
    provider_module = importlib.import_module(
        f"{_PACKAGE}.src.maimai_drawpic.infrastructure.providers.openai"
    )
    provider = provider_module.OpenaiImage("fixture-key", "http://localhost:8791/v1")

    async def run():
        with provider_module.comic_job_scope(
            SimpleNamespace(
                stream_id="",
                submission={"origin": "plugin", "request_id": REQUEST_ID},
            )
        ):
            with provider._comic_submission_scope(OTHER_MODEL):
                failure = await provider._http_error(
                    _ComicResponse(status), "http://localhost:8791/v1/images/generations", 0.1
                )
        assert failure.status == status
        assert failure.allow_fallback and not failure.retryable
        assert not failure.outcome_unknown

    asyncio.run(run())
