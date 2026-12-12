"""Recover a durable 4K comic with one private GET and no paid submission."""

from typing import Any
import asyncio
from io import BytesIO
from time import monotonic

import aiohttp
from PIL import Image

from ...domain.task_errors import TaskRequestError, task_error
from ...infrastructure.media.images import (
    MAX_IMAGE_BYTES,
    detect_image_dimensions,
    detect_mime_type,
    validate_image_bytes,
)
from ...infrastructure.providers.openai import COMIC_MODEL, OpenaiImage
from ..routing.instances import InstanceImageProvider
from ..routing.types import RoutedOpenAIImage
from .admission import update_task_owned, wait_for_admission


COMIC_WIDTH = 2160
COMIC_HEIGHT = 3840
COMIC_PENDING_STATUS = 202
COMIC_TERMINAL_STATUS = 410
COMIC_TERMINAL_MESSAGE = "原任务已失败，未重新提交"
COMIC_INVALID_MESSAGE = "漫画原图校验失败，未重新提交"
COMIC_COOLDOWN_SECONDS = 3


def comic_job_id(record: Any) -> str:
    """Return the private gateway job only for an owned plugin comic task."""
    if record is None or record.stream_id:
        return ""
    submission = record.submission or {}
    request_id = submission.get("request_id") or ""
    if submission.get("origin") != "plugin" or not request_id.startswith("comic-4k-"):
        return ""
    job_id = request_id.removeprefix("comic-4k-")
    return job_id if len(job_id) == 32 and all(character in "0123456789abcdef" for character in job_id) else ""


def is_recoverable_comic(record: Any) -> bool:
    error = record.error or {}
    return bool(comic_job_id(record)) and record.status == "failed" and error.get("code") in {
        "UPSTREAM_UNCONFIRMED",
        "RESTART_UNCONFIRMED",
    }


class ComicRecoveryMixin:
    """Own one detached GET per local comic task and settle its real outcome."""

    def start_comic_recovery(self, task_id: str) -> bool:
        if (
            self._admission_closed
            or task_id in self._comic_recoveries
            or monotonic() < self._comic_cooldowns.get(task_id, 0.0)
        ):
            return False
        recovery = asyncio.create_task(self._recover_comic(task_id), name=f"maimai-drawpic-comic:{task_id}")
        self._comic_recoveries[task_id] = recovery
        self.background_tasks.add(recovery)

        def finished(done: asyncio.Task[Any]) -> None:
            self.background_tasks.discard(done)
            self._comic_recoveries.pop(task_id, None)

        recovery.add_done_callback(finished)
        return True

    def owns_comic_recovery(self, task_id: str) -> bool:
        return task_id in self._comic_recoveries or monotonic() < self._comic_cooldowns.get(task_id, 0.0)

    def clear_comic_cooldown(self, task_id: str) -> None:
        self._comic_cooldowns.pop(task_id, None)

    @staticmethod
    def _unwrap_comic_provider(platform: Any) -> tuple[OpenaiImage, str]:
        if isinstance(platform, InstanceImageProvider):
            platform = platform.provider
        if isinstance(platform, RoutedOpenAIImage):
            return platform.provider, platform.upstream_model
        if isinstance(platform, OpenaiImage):
            return platform, ""
        raise ValueError("漫画恢复只能使用 OpenAI 兼容平台")

    def _comic_provider(self, model: str) -> OpenaiImage:
        try:
            normalized_model = self.router.resolve_model_name(model, allow_unknown_model=False)
            compatibility_mode = self.router.resolve_openai_compatibility_mode("", normalized_model)
            route = self.router.resolve_openai_model_route(normalized_model)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError("漫画恢复只能使用本机 4K 漫画模型") from exc
        if (
            route is None
            or route.upstream_model != COMIC_MODEL
            or compatibility_mode not in {"auto", "images_api"}
        ):
            raise ValueError("漫画恢复只能使用本机 4K 漫画模型")
        platform, provider_name = self.router.require_platform_for_model(normalized_model, compatibility_mode)
        provider, upstream_model = self._unwrap_comic_provider(platform)
        if (
            provider_name != "openai"
            or upstream_model != COMIC_MODEL
            or provider.compatibility_mode not in {"auto", "images_api"}
        ):
            raise ValueError("漫画恢复只能使用本机 4K 漫画模型")
        if not provider._comic_gateway_enabled():
            raise ValueError("漫画恢复只能使用本机 4K 漫画模型")
        return provider

    def is_comic_task_route(self, record: Any) -> bool:
        if record is None or record.provider != "openai":
            return False
        try:
            self._comic_provider(record.model)
        except (OSError, RuntimeError, ValueError):
            return False
        return True

    async def _recover_comic(self, task_id: str) -> None:
        record = self.task_store.get_task(task_id)
        job_id = comic_job_id(record)
        if not job_id or not is_recoverable_comic(record) or not self.is_comic_task_route(record):
            return
        try:
            provider = self._comic_provider(record.model)
            status, image_bytes = await provider.fetch_comic(job_id)
            if status == COMIC_PENDING_STATUS:
                # Keep the durable unconfirmed record, but expose a short
                # detached-running window so callers do not treat it as final.
                self._comic_cooldowns[task_id] = monotonic() + COMIC_COOLDOWN_SECONDS
                return
            if status not in {200, COMIC_TERMINAL_STATUS}:
                # Startup races and transient gateway failures stay recoverable.
                return
            if status != 200:
                message = COMIC_TERMINAL_MESSAGE
                await self.persist_terminal(
                    task_id,
                    status="failed",
                    message=message,
                    error=task_error("RESULT_UNAVAILABLE", message),
                )
                return
            await asyncio.to_thread(self._validate_comic_image, image_bytes)
            prompt = record.submission.get("prompt") or ""
            current = self.task_store.get_task(task_id)
            if current is None or current.status != "failed" or current.error != record.error:
                return
            await update_task_owned(
                self.task_store,
                task_id,
                status="failed",
                message="原图已取回，正在审核结果",
                generated_count=1,
            )
            result_count = len(await asyncio.to_thread(self.result_store.images, task_id))
            if not result_count:
                reviewed_images, rejected_reasons = await self.filter_reviewed_images(
                    prompt, [image_bytes], task_id=task_id
                )
                if not reviewed_images:
                    message = "；".join(rejected_reasons) if rejected_reasons else "审核未通过"
                    await self.persist_terminal(
                        task_id,
                        status="rejected",
                        message=message,
                        error=task_error("MODERATION_REJECTED", message),
                    )
                    return
                save_task = asyncio.create_task(
                    asyncio.to_thread(
                        self.result_store.save,
                        task_id,
                        reviewed_images,
                        recover_partial=True,
                    )
                )
                try:
                    result_count = await asyncio.shield(save_task)
                except asyncio.CancelledError:
                    try:
                        await wait_for_admission(save_task)
                    except Exception:
                        pass
                    raise
            await self.persist_terminal(
                task_id,
                status="completed",
                message=f"图片已生成，数量={result_count}",
                result_count=result_count,
                error=None,
            )
        except asyncio.CancelledError:
            raise
        except (TimeoutError, aiohttp.ClientError):
            # A private GET is safe to repeat. Preserve the uncertain record so
            # a later public query can own another attempt.
            self.ctx.logger.warning("漫画原任务查询暂不可用，保留恢复状态: task_id=%s", task_id)
            return
        except (ValueError, TaskRequestError):
            message = COMIC_INVALID_MESSAGE
            await self.persist_terminal(
                task_id,
                status="failed",
                message=message,
                error=task_error("RESULT_UNAVAILABLE", message),
            )
        except Exception as exc:
            # Never persist or log provider exception text: it may contain
            # credentials, signed URLs, or response fragments.
            self.ctx.logger.error("漫画原任务恢复失败: task_id=%s error_type=%s", task_id, type(exc).__name__)

    @staticmethod
    def _validate_comic_image(image_bytes: bytes) -> None:
        if len(image_bytes) > MAX_IMAGE_BYTES:
            raise ValueError(f"图片大小超过限制：{MAX_IMAGE_BYTES} 字节")
        validate_image_bytes(image_bytes)
        if detect_mime_type(image_bytes) not in {"image/png", "image/jpeg"}:
            raise ValueError("漫画原图只接受 PNG 或 JPEG")
        if detect_image_dimensions(image_bytes) != (COMIC_WIDTH, COMIC_HEIGHT):
            raise ValueError(f"漫画原图必须是 {COMIC_WIDTH}x{COMIC_HEIGHT}")
        with Image.open(BytesIO(image_bytes)) as image:
            image.load()
