"""Runtime configuration, all of it read from environment variables.

Every application setting maps to an ``AIAGENTS_*`` variable so the CLI and
the HTTP API share one source of truth. Model credentials are deliberately
not settings of their own: anything named ``ANTHROPIC_*`` or ``CLAUDE_CODE_*``
is forwarded verbatim to the Claude Code CLI subprocess.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar, get_args

T = TypeVar("T")

from claude_agent_sdk import PermissionMode
from dotenv import load_dotenv

DEFAULT_ENV_FILE = ".env"
# Langfuse SDK default is 5 s for both API calls and span export, which drops
# spans on a cross-border connection; anything the user set still wins.
DEFAULT_LANGFUSE_TIMEOUT = "30"
CLI_ENV_PREFIXES = ("ANTHROPIC_", "CLAUDE_CODE_")
CLI_ENV_EXTRA = ("API_TIMEOUT_MS",)
# Runtime context from a parent Claude Code session; the CLI must set its own.
CLI_ENV_DENY = ("CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_SESSION_ID")
CREDENTIAL_KEYS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN")
PERMISSION_MODES: tuple[str, ...] = get_args(PermissionMode)
PROFILES = ("coding", "readonly")


class ConfigError(ValueError):
    """A setting has a value that cannot be corrected with a default."""


@dataclass(frozen=True)
class Settings:
    model: str | None
    permission_mode: PermissionMode
    profile: str
    workspace_root: Path
    cwd: Path
    max_turns: int
    max_budget_usd: float
    max_concurrency: int
    stream: bool
    system_prompt_append: str | None
    trusted_tools: frozenset[str]
    langfuse_base_url: str
    langfuse_verify: bool
    cli_env: dict[str, str] = field(repr=False)
    api_key: str | None = field(default=None, repr=False)
    langfuse_public_key: str | None = field(default=None, repr=False)
    langfuse_secret_key: str | None = field(default=None, repr=False)

    @property
    def provider(self) -> str:
        """``custom`` when a non-Anthropic endpoint is configured."""
        return "custom" if "ANTHROPIC_BASE_URL" in self.cli_env else "anthropic"

    @property
    def base_url(self) -> str | None:
        return self.cli_env.get("ANTHROPIC_BASE_URL")

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    def credential_problems(self) -> list[str]:
        """Human-readable reasons the agent cannot reach a model; empty when fine."""
        env = self.cli_env
        if self.provider == "custom":
            if env.get("ANTHROPIC_AUTH_TOKEN") or env.get("ANTHROPIC_API_KEY"):
                return []
            return ["自定义端点模式需要 ANTHROPIC_AUTH_TOKEN（或 ANTHROPIC_API_KEY）"]
        if env.get("ANTHROPIC_API_KEY") or env.get("CLAUDE_CODE_OAUTH_TOKEN"):
            return []
        return ["缺少 ANTHROPIC_API_KEY"]

    def resolve_workspace(self, path: str | None = None) -> Path:
        """Turn a caller-supplied directory into a real path inside the workspace root."""
        if not path:
            return self.cwd
        root = self.workspace_root
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = root / candidate
        candidate = candidate.resolve()
        if not candidate.is_relative_to(root):
            raise ConfigError(f"目录不在工作区 {root} 内: {path}")
        return candidate


def forward_cli_env(env: Mapping[str, str]) -> dict[str, str]:
    """Pick the variables the CLI subprocess needs to reach its model.

    With a custom endpoint the CLI must send ``ANTHROPIC_AUTH_TOKEN``, so a
    stray ``ANTHROPIC_API_KEY`` is dropped rather than forwarded alongside it.
    """
    forwarded = {
        key: value
        for key, value in env.items()
        if value
        and (key.startswith(CLI_ENV_PREFIXES) or key in CLI_ENV_EXTRA)
        and key not in CLI_ENV_DENY
    }
    if "ANTHROPIC_BASE_URL" in forwarded and "ANTHROPIC_AUTH_TOKEN" in forwarded:
        forwarded.pop("ANTHROPIC_API_KEY", None)
    return forwarded


def load_env_file(path: str | Path | None = None) -> Path | None:
    """Load ``.env`` into the process environment, never overriding what is already set.

    Also applies process-wide defaults the Langfuse SDK reads straight from the
    environment, since it is configured before any settings object exists.
    """
    os.environ.setdefault("LANGFUSE_TIMEOUT", DEFAULT_LANGFUSE_TIMEOUT)
    path = Path(path or os.environ.get("AIAGENTS_ENV_FILE") or DEFAULT_ENV_FILE)
    if not path.is_file():
        return None
    load_dotenv(path, override=False)
    return path


def load_settings(
    env: Mapping[str, str] | None = None, *, cwd: Path | None = None
) -> Settings:
    """Build settings from ``env`` (defaults to the live environment)."""
    env = os.environ if env is None else env
    here = Path(cwd or os.getcwd()).resolve()

    workspace_root = _directory(env, "AIAGENTS_WORKSPACE_ROOT", here, here)
    workdir = _directory(env, "AIAGENTS_CWD", workspace_root, here)
    if not workdir.is_relative_to(workspace_root):
        raise ConfigError("AIAGENTS_CWD 必须位于 AIAGENTS_WORKSPACE_ROOT 之内")

    profile = (env.get("AIAGENTS_PROFILE") or "coding").strip().lower()
    if profile not in PROFILES:
        raise ConfigError(f"AIAGENTS_PROFILE 只能是 {' / '.join(PROFILES)}，实际为 {profile!r}")

    mode = (env.get("AIAGENTS_PERMISSION_MODE") or "default").strip()
    if mode not in PERMISSION_MODES:
        raise ConfigError(
            f"AIAGENTS_PERMISSION_MODE 只能是 {' / '.join(PERMISSION_MODES)}，实际为 {mode!r}"
        )

    prompt_append = None
    if raw := env.get("AIAGENTS_SYSTEM_PROMPT_FILE"):
        prompt_file = Path(raw).expanduser()
        if not prompt_file.is_absolute():
            prompt_file = here / prompt_file
        try:
            prompt_append = prompt_file.read_text(encoding="utf-8").strip() or None
        except OSError as exc:
            raise ConfigError(f"无法读取系统提示词文件 {prompt_file}: {exc}") from exc

    return Settings(
        model=(env.get("AIAGENTS_MODEL") or "").strip() or None,
        permission_mode=mode,  # type: ignore[arg-type]
        profile=profile,
        workspace_root=workspace_root,
        cwd=workdir,
        max_turns=_positive(env, "AIAGENTS_MAX_TURNS", 30, int),
        max_budget_usd=_positive(env, "AIAGENTS_MAX_BUDGET_USD", 5.0, float),
        max_concurrency=_positive(env, "AIAGENTS_MAX_CONCURRENCY", 4, int),
        stream=_bool(env, "AIAGENTS_STREAM", True),
        system_prompt_append=prompt_append,
        trusted_tools=frozenset(
            name.strip() for name in (env.get("AIAGENTS_TRUSTED_TOOLS") or "").split(",") if name.strip()
        ),
        langfuse_base_url=(env.get("LANGFUSE_BASE_URL") or "").strip() or "https://cloud.langfuse.com",
        langfuse_verify=_bool(env, "AIAGENTS_LANGFUSE_VERIFY", True),
        cli_env=forward_cli_env(env),
        api_key=(env.get("AIAGENTS_API_KEY") or "").strip() or None,
        langfuse_public_key=(env.get("LANGFUSE_PUBLIC_KEY") or "").strip() or None,
        langfuse_secret_key=(env.get("LANGFUSE_SECRET_KEY") or "").strip() or None,
    )


def _directory(env: Mapping[str, str], key: str, default: Path, base: Path) -> Path:
    raw = (env.get(key) or "").strip()
    if not raw:
        return default
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = base / path
    path = path.resolve()
    if not path.is_dir():
        raise ConfigError(f"{key} 指向的目录不存在: {path}")
    return path


def _bool(env: Mapping[str, str], key: str, default: bool) -> bool:
    raw = (env.get(key) or "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"{key} 需要布尔值，实际为 {raw!r}")


def _positive(
    env: Mapping[str, str], key: str, default: T, cast: Callable[[str], T]
) -> T:
    raw = (env.get(key) or "").strip()
    if not raw:
        return default
    try:
        value = cast(raw)
    except ValueError as exc:
        raise ConfigError(f"{key} 需要数字，实际为 {raw!r}") from exc
    if value <= 0:
        raise ConfigError(f"{key} 必须大于 0，实际为 {value}")
    return value
