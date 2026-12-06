import os
from dataclasses import replace
from pathlib import Path
from unittest import mock

import pytest

from aiagents.config import ConfigError, forward_cli_env, load_env_file, load_settings


def make_env(tmp_path: Path, **extra: str) -> dict[str, str]:
    root = tmp_path / "root"
    root.mkdir(exist_ok=True)
    return {"AIAGENTS_WORKSPACE_ROOT": str(root), **extra}


def test_forwards_only_cli_variables(tmp_path):
    env = make_env(
        tmp_path,
        ANTHROPIC_API_KEY="sk-ant",
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
        API_TIMEOUT_MS="3000000",
        OPENAI_API_KEY="sk-other",
        ANTHROPIC_EMPTY="",
    )
    settings = load_settings(env)
    assert settings.cli_env == {
        "ANTHROPIC_API_KEY": "sk-ant",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "API_TIMEOUT_MS": "3000000",
    }


def test_custom_endpoint_prefers_the_auth_token():
    forwarded = forward_cli_env(
        {
            "ANTHROPIC_BASE_URL": "http://gateway",
            "ANTHROPIC_AUTH_TOKEN": "tok",
            "ANTHROPIC_API_KEY": "sk-ant",
        }
    )
    assert forwarded == {"ANTHROPIC_BASE_URL": "http://gateway", "ANTHROPIC_AUTH_TOKEN": "tok"}


def test_official_endpoint_keeps_the_api_key():
    assert forward_cli_env({"ANTHROPIC_API_KEY": "sk-ant"}) == {"ANTHROPIC_API_KEY": "sk-ant"}


def test_parent_runtime_context_is_not_forwarded():
    forwarded = forward_cli_env(
        {
            "CLAUDE_CODE_SESSION_ID": "parent-session",
            "CLAUDE_CODE_ENTRYPOINT": "cli",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        }
    )
    assert forwarded == {"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}


def test_provider_follows_the_base_url(tmp_path):
    official = load_settings(make_env(tmp_path, ANTHROPIC_API_KEY="sk-ant"))
    custom = load_settings(
        make_env(
            tmp_path,
            ANTHROPIC_BASE_URL="https://example.invalid/api/anthropic",
            ANTHROPIC_AUTH_TOKEN="tok",
        )
    )
    assert official.provider == "anthropic" and official.base_url is None
    assert custom.provider == "custom"
    assert custom.base_url == "https://example.invalid/api/anthropic"


def test_credential_problems(tmp_path):
    assert load_settings(make_env(tmp_path)).credential_problems() == ["缺少 ANTHROPIC_API_KEY"]
    assert load_settings(make_env(tmp_path, ANTHROPIC_API_KEY="sk-ant")).credential_problems() == []

    custom = make_env(tmp_path, ANTHROPIC_BASE_URL="https://example.invalid")
    assert load_settings(custom).credential_problems() == [
        "自定义端点模式需要 ANTHROPIC_AUTH_TOKEN（或 ANTHROPIC_API_KEY）"
    ]
    assert load_settings(custom | {"ANTHROPIC_AUTH_TOKEN": "tok"}).credential_problems() == []


@pytest.mark.parametrize(
    "key,value",
    [
        ("AIAGENTS_PERMISSION_MODE", "yolo"),
        ("AIAGENTS_PROFILE", "wild"),
        ("AIAGENTS_MAX_TURNS", "0"),
        ("AIAGENTS_MAX_BUDGET_USD", "abc"),
        ("AIAGENTS_STREAM", "maybe"),
        ("AIAGENTS_WORKSPACE_ROOT", "/definitely/not/here"),
    ],
)
def test_invalid_values_are_rejected(tmp_path, key, value):
    with pytest.raises(ConfigError):
        load_settings(make_env(tmp_path, **{key: value}))


def test_cwd_must_live_inside_the_workspace(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(ConfigError):
        load_settings(make_env(tmp_path, AIAGENTS_CWD=str(outside)))


def test_resolve_workspace(tmp_path):
    settings = load_settings(make_env(tmp_path))
    sub = tmp_path / "root" / "sub"
    sub.mkdir()
    assert settings.resolve_workspace(None) == settings.cwd
    assert settings.resolve_workspace("sub") == sub.resolve()
    assert settings.resolve_workspace(str(sub)) == sub.resolve()
    with pytest.raises(ConfigError):
        settings.resolve_workspace("../outside")


def test_system_prompt_file_is_appended(tmp_path):
    (tmp_path / "AGENTS.md").write_text("  回答用中文  \n", encoding="utf-8")
    settings = load_settings(
        make_env(tmp_path, AIAGENTS_SYSTEM_PROMPT_FILE="AGENTS.md"), cwd=tmp_path
    )
    assert settings.system_prompt_append == "回答用中文"


def test_missing_system_prompt_file_is_rejected(tmp_path):
    with pytest.raises(ConfigError):
        load_settings(make_env(tmp_path, AIAGENTS_SYSTEM_PROMPT_FILE="nope.md"), cwd=tmp_path)


def test_secrets_stay_out_of_repr(tmp_path):
    settings = load_settings(
        make_env(
            tmp_path,
            ANTHROPIC_API_KEY="sk-ant-secret",
            LANGFUSE_PUBLIC_KEY="pk-lf-1",
            LANGFUSE_SECRET_KEY="sk-lf-secret",
            AIAGENTS_API_KEY="api-secret",
        )
    )
    for secret in ("sk-ant-secret", "sk-lf-secret", "api-secret"):
        assert secret not in repr(settings)
    assert settings.langfuse_enabled


def test_defaults(tmp_path):
    settings = load_settings(make_env(tmp_path))
    assert settings.permission_mode == "default"
    assert settings.profile == "coding"
    assert (settings.max_turns, settings.max_budget_usd, settings.max_concurrency) == (30, 5.0, 4)
    assert settings.stream is True and settings.langfuse_verify is True
    assert replace(settings).cli_env == settings.cli_env


def test_load_env_file_never_overrides_and_sets_the_export_timeout(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("AIAGENTS_MODEL=opus\nAIAGENTS_PROFILE=readonly\n", encoding="utf-8")

    with mock.patch.dict(os.environ, {"AIAGENTS_PROFILE": "coding"}, clear=False):
        os.environ.pop("LANGFUSE_TIMEOUT", None)

        assert load_env_file(env_file) == env_file
        assert os.environ["AIAGENTS_MODEL"] == "opus"  # loaded from the file
        assert os.environ["AIAGENTS_PROFILE"] == "coding"  # already set, kept
        assert os.environ["LANGFUSE_TIMEOUT"] == "30"  # defaulted for cross-border use

        os.environ["LANGFUSE_TIMEOUT"] = "60"
        assert load_env_file(tmp_path / "missing.env") is None
        assert os.environ["LANGFUSE_TIMEOUT"] == "60"  # an explicit value wins
