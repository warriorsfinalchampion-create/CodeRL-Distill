"""分层配置加载、环境变量插值、深度合并与 CLI 覆写工具。"""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def get_project_root() -> Path:
    """返回仓库根目录路径。"""
    return Path(__file__).resolve().parents[2]


def expand_env_vars(value: Any) -> Any:
    """递归展开配置中的 ${VAR:-default} 环境变量占位符。"""
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default_val = match.group(2) if match.group(2) is not None else ""
            env_val = os.environ.get(var_name)
            return env_val if env_val not in (None, "") else default_val

        return _ENV_PATTERN.sub(_replace, value)
    if isinstance(value, list):
        return [expand_env_vars(item) for item in value]
    if isinstance(value, dict):
        return {k: expand_env_vars(v) for k, v in value.items()}
    return value


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """深度合并两个字典，override 中的标量/列表覆盖 base。"""
    result = copy.deepcopy(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = deep_merge(result[key], val)
        else:
            result[key] = copy.deepcopy(val)
    return result


def load_yaml(path: str | Path) -> dict[str, Any]:
    """读取单个 YAML 文件为空字典或映射字典。"""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {file_path}")
    with file_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"配置文件顶层必须为字典: {file_path}")
    return data


def apply_dot_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """解析并应用点分路径覆写，例如 ['rl.lr=2e-6', 'sandbox.max_workers=16']。"""
    if not overrides:
        return cfg
    merged = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"无效的配置覆写项（缺少 '='）: {item}")
        key_path, raw_val = item.split("=", 1)
        parts = [p.strip() for p in key_path.split(".") if p.strip()]
        if not parts:
            raise ValueError(f"无效的配置键路径: {item}")
        parsed_val = yaml.safe_load(raw_val)
        cursor: dict[str, Any] = merged
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = parsed_val
    return merged


def load_stage_config(
    stage_name: str,
    hardware_profile: str | None = None,
    config_dir: str | Path | None = None,
    overrides: list[str] | None = None,
    extra_dicts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """按 base -> stage -> hardware_profile -> extra -> cli_overrides 顺序合并最终生效配置。"""
    cfg_root = Path(config_dir) if config_dir else get_project_root() / "configs"
    cfg = load_yaml(cfg_root / "base.yaml")

    if stage_name:
        stage_file = cfg_root / f"{stage_name}.yaml"
        if stage_file.exists():
            cfg = deep_merge(cfg, load_yaml(stage_file))

    if hardware_profile:
        hw_file = cfg_root / "hardware" / f"{hardware_profile}.yaml"
        if hw_file.exists():
            cfg = deep_merge(cfg, load_yaml(hw_file))

    if extra_dicts:
        for extra in extra_dicts:
            cfg = deep_merge(cfg, extra)

    if overrides:
        cfg = apply_dot_overrides(cfg, overrides)

    cfg = expand_env_vars(cfg)

    # 若阶段最大生成长度高于当前硬件档位上限，自动安全截断
    hw_cap = cfg.get("hardware", {}).get("max_response_length_cap")
    if hw_cap and isinstance(cfg.get("rl"), dict) and "max_response_length" in cfg["rl"]:
        cfg["rl"]["max_response_length"] = min(int(cfg["rl"]["max_response_length"]), int(hw_cap))

    return cfg


def save_yaml(data: dict[str, Any], path: str | Path) -> Path:
    """将配置字典以可读 YAML 格式写入磁盘。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
    return out_path
