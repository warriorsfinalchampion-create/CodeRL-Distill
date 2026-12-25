"""Thinking-Aware 自包含四基准评测引擎（LiveCodeBench v5 + HumanEval+ + MBPP+ + BigCodeBench）。

核心解决痛点：
1. 生成阶段统一使用 8192 长上下文预算保留完整 `<think>...</think>` 推理过程，记录平均思考长度与截断率；
2. 判题前使用 `extract_code_and_think` 精准剥离 `</think>` 后的最终代码块，杜绝思考草稿干扰代码提取；
3. 直接读取内置打包的 Parquet 基准并在隔离沙箱运行单元测试，自动按难度分桶（Easy/Medium/Hard）及多 K 值
   （Pass@1, Pass@8 等）输出完整结构化 `metrics.json`，彻底消除外部 CLI 分数无法自动回填的问题。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from code_rl.data.formatters import build_chat_messages
from code_rl.evaluation.metrics import aggregate_eval_results
from code_rl.experiment import ExperimentTracker
from code_rl.hardware import HardwareInfo
from code_rl.rewards.code_extractor import extract_code_and_think
from code_rl.sandbox.local_subprocess import LocalSubprocessSandbox

_STDLIB_PRELUDE = (
    "from typing import *\n"
    "import math, sys, re, heapq, bisect, itertools, functools, collections\n"
    "from collections import Counter, defaultdict, deque\n"
)


def load_bundled_benchmark_tasks(
    benchmarks_dir: str | Path,
    selected_benchmarks: list[str] | None = None,
    bigcodebench_limit: int = 160,
) -> dict[str, list[dict[str, Any]]]:
    """从内置打包的 Parquet 加载标准评测任务与可执行 pytest_module 测试规格。"""
    import pyarrow.parquet as pq  # type: ignore

    bdir = Path(benchmarks_dir)
    wanted = set(selected_benchmarks or ["livecodebench", "evalplus", "bigcodebench"])
    suites: dict[str, list[dict[str, Any]]] = {}

    # 1. HumanEval+ (164 tasks)
    he_path = bdir / "humaneval_plus.parquet"
    if "evalplus" in wanted and he_path.exists():
        tasks = []
        for row in pq.read_table(he_path).to_pylist():
            ep = str(row["entry_point"]).strip()
            raw_p = str(row["prompt"]).strip()
            user_prompt = (
                "Complete the following Python function according to its docstring. "
                "Provide the complete self-contained implementation (including imports and the `def` header) "
                f"for `{ep}` inside a ```python``` code block.\n\n```python\n{raw_p}\n```"
            )
            test_code = (
                f"from solution import *\n{row['test']}\n\n"
                f"def test_humaneval_entry():\n    check({ep})\n"
            )
            tasks.append(
                {
                    "task_id": str(row["task_id"]),
                    "benchmark": "humaneval_plus",
                    "difficulty": "standard",
                    "user_prompt": user_prompt,
                    "prefix_code": raw_p,
                    "entry_point": ep,
                    "canonical_solution": f"{raw_p}\n{row['canonical_solution']}",
                    "test_spec": {"mode": "pytest_module", "test_code": test_code},
                    "allow_unsafe_libs": False,
                }
            )
        suites["humaneval_plus"] = tasks

    # 2. MBPP+ (378 tasks)
    mbpp_path = bdir / "mbpp_plus.parquet"
    if "evalplus" in wanted and mbpp_path.exists():
        tasks = []
        for row in pq.read_table(mbpp_path).to_pylist():
            test_list = list(row.get("test_list") or [])
            example_assert = str(test_list[0]) if test_list else ""
            fn_match = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", str(row.get("code", "")))
            ep = fn_match.group(1) if fn_match else ""
            imports_txt = "\n".join(str(x) for x in (row.get("test_imports") or []))
            user_prompt = (
                f"{str(row['prompt']).strip()}\n\n"
                "Ensure your Python function matches the exact function name and calling convention "
                f"shown in this test assertion:\n```python\n{example_assert}\n```"
            )
            test_code = (
                f"{imports_txt}\nfrom solution import *\n{row['test']}\n\n"
                "def test_mbpp_completed():\n    assert True\n"
            )
            tasks.append(
                {
                    "task_id": f"MBPP/{row['task_id']}",
                    "benchmark": "mbpp_plus",
                    "difficulty": "standard",
                    "user_prompt": user_prompt,
                    "prefix_code": "",
                    "entry_point": ep,
                    "canonical_solution": str(row.get("code", "")),
                    "test_spec": {"mode": "pytest_module", "test_code": test_code},
                    "allow_unsafe_libs": False,
                }
            )
        suites["mbpp_plus"] = tasks

    # 3. LiveCodeBench v5 (182 unique contest tasks grouped from 442 functional test rows)
    lcb_path = bdir / "livecodebench_v5.parquet"
    if "livecodebench" in wanted and lcb_path.exists():
        grouped: dict[str, dict[str, Any]] = {}
        for row in pq.read_table(lcb_path).to_pylist():
            qid = str(row["question_id"])
            t_cases = json.loads(str(row["test"]))
            if qid not in grouped:
                grouped[qid] = {
                    "row": row,
                    "cases": list(t_cases),
                }
            else:
                grouped[qid]["cases"].extend(t_cases)

        tasks = []
        for qid, bundle in grouped.items():
            row = bundle["row"]
            cases = bundle["cases"]
            starter = str(row.get("starter_code") or "").strip()
            fn_name = str(row.get("function_name") or "").strip()
            is_method = "self" in starter
            template = f"class Solution:\n    {starter}" if (is_method and "class Solution" not in starter) else starter
            user_prompt = (
                f"{str(row['question_content']).strip()}\n\n"
                "Implement your solution in Python following the exact signature below inside a ```python``` block:\n"
                f"```python\n{template}\n```"
            )
            cases_json = json.dumps(cases, ensure_ascii=False)
            test_code = (
                "import json\nimport solution as _sol\n\n"
                f"_CASES = json.loads({cases_json!r})\n"
                f"_FN_NAME = {fn_name!r}\n\n"
                "def _resolve_callable():\n"
                "    if hasattr(_sol, 'Solution'):\n"
                "        inst = _sol.Solution()\n"
                "        return getattr(inst, _FN_NAME)\n"
                "    return getattr(_sol, _FN_NAME)\n\n"
                "def test_lcb_functional():\n"
                "    fn = _resolve_callable()\n"
                "    for idx, c in enumerate(_CASES):\n"
                "        raw_in = str(c['input']).strip().splitlines()\n"
                "        args = [json.loads(line) for line in raw_in if line.strip() != '']\n"
                "        expected = json.loads(str(c['output']).strip())\n"
                "        actual = fn(*args)\n"
                "        assert actual == expected, f'Case #{idx+1}: expected {expected!r}, got {actual!r}'\n"
            )
            tasks.append(
                {
                    "task_id": f"LCB/{qid}",
                    "benchmark": "livecodebench",
                    "difficulty": str(row.get("difficulty", "medium")).lower(),
                    "user_prompt": user_prompt,
                    "prefix_code": "",
                    "entry_point": fn_name,
                    "canonical_solution": "",
                    "test_spec": {"mode": "pytest_module", "test_code": test_code},
                    "allow_unsafe_libs": False,
                }
            )
        suites["livecodebench"] = tasks

    # 4. BigCodeBench Instruct subset
    bcb_path = bdir / "bigcodebench_v014.parquet"
    if "bigcodebench" in wanted and bcb_path.exists():
        std_friendly_rows = []
        all_bcb = pq.read_table(bcb_path).to_pylist()
        for row in all_bcb:
            std_friendly_rows.append(row)
            if len(std_friendly_rows) >= bigcodebench_limit:
                break

        tasks = []
        for row in std_friendly_rows:
            ep = str(row.get("entry_point", "task_func")).strip()
            code_prompt = str(row.get("code_prompt", "")).strip()
            test_code = (
                f"from solution import *\n{row['test']}\n\n"
                "def test_bigcodebench_unittest():\n"
                "    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestCases)\n"
                "    stream = unittest.runner._WritelnDecorator(__import__('io').StringIO())\n"
                "    res = unittest.TextTestRunner(stream=stream, verbosity=0).run(suite)\n"
                "    if not res.wasSuccessful():\n"
                "        msg = (res.failures + res.errors)[0][1][-600:]\n"
                "        raise AssertionError(msg)\n"
            )
            tasks.append(
                {
                    "task_id": str(row["task_id"]),
                    "benchmark": "bigcodebench",
                    "difficulty": "instruct",
                    "user_prompt": str(row["instruct_prompt"]).strip(),
                    "prefix_code": code_prompt,
                    "entry_point": ep,
                    "canonical_solution": f"{code_prompt}\n{row['canonical_solution']}",
                    "test_spec": {"mode": "pytest_module", "test_code": test_code},
                    "allow_unsafe_libs": True,
                }
            )
        suites["bigcodebench"] = tasks

    return suites


def prepare_candidate_code(extracted_code: str, task: dict[str, Any]) -> str:
    """为剥离 <think> 后的候选代码补齐必要的标准库 typing 导入或函数头前缀。"""
    code = (extracted_code or "").strip()
    if not code:
        return ""
    ep = str(task.get("entry_point", "")).strip()
    prefix = str(task.get("prefix_code", "")).strip()
    if ep and f"def {ep}" not in code and "class Solution" not in code and prefix:
        indented = "\n".join(("    " + ln if ln.strip() else "") for ln in code.splitlines())
        return f"{_STDLIB_PRELUDE}\n{prefix}\n{indented}\n"
    return f"{_STDLIB_PRELUDE}\n{code}\n"


def evaluate_task_responses(
    tasks: list[dict[str, Any]],
    responses_per_task: list[list[dict[str, Any]]],
    timeout_seconds: float = 6.0,
    max_workers: int = 8,
    ks: tuple[int, ...] = (1, 8),
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """对一个基准的所有采样响应执行 Thinking 剥离、沙箱并发判分与难度分桶聚合。"""
    from concurrent.futures import ThreadPoolExecutor

    strict_sbx = LocalSubprocessSandbox(timeout_seconds=timeout_seconds, memory_limit_mb=1536, enable_ast_guard=True)
    lib_sbx = LocalSubprocessSandbox(timeout_seconds=timeout_seconds + 15.0, memory_limit_mb=2048, enable_ast_guard=False)

    jobs: list[tuple[dict[str, Any], int, dict[str, Any], str]] = []
    for task, cand_list in zip(tasks, responses_per_task):
        for s_idx, cand in enumerate(cand_list):
            raw_text = str(cand.get("text", ""))
            ext = extract_code_and_think(raw_text)
            final_code = prepare_candidate_code(ext.code, task)
            jobs.append((task, s_idx, {**cand, "think_closed": ext.think_closed, "think_chars": len(ext.think_text)}, final_code))

    def _run_one(job: tuple[dict[str, Any], int, dict[str, Any], str]):
        t_item, _, _, code_str = job
        sbx = lib_sbx if t_item.get("allow_unsafe_libs") else strict_sbx
        return sbx.run_tests(code_str, t_item["test_spec"])

    workers = max(1, min(int(max_workers), len(jobs) or 1))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        sbx_results = list(pool.map(_run_one, jobs))

    records: list[dict[str, Any]] = []
    by_diff: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for (task, s_idx, meta_cand, _), res in zip(jobs, sbx_results):
        rec = {
            "task_id": task["task_id"],
            "benchmark": task["benchmark"],
            "difficulty": task.get("difficulty", "standard"),
            "sample_idx": s_idx,
            "passed": bool(res.passed),
            "error_type": res.error_type,
            "first_failure": res.first_failure,
            "response_chars": len(str(meta_cand.get("text", ""))),
            "think_chars": int(meta_cand.get("think_chars", 0)),
            "think_closed": bool(meta_cand.get("think_closed", False)),
            "truncated": str(meta_cand.get("finish_reason", "")) == "length",
            "stage1_truncated": str(meta_cand.get("stage1_finish_reason", meta_cand.get("finish_reason", ""))) == "length",
            "budget_continued": bool(meta_cand.get("budget_continued", False)),
        }
        records.append(rec)
        by_diff[rec["difficulty"]].append(rec)

    overall = aggregate_eval_results(records, ks=ks)
    overall["avg_think_chars"] = round(
        sum(r["think_chars"] for r in records) / max(1, len(records)), 1
    )
    overall["think_closed_rate"] = round(
        sum(1 for r in records if r["think_closed"]) / max(1, len(records)), 4
    )
    overall["stage1_truncation_rate"] = round(
        sum(1 for r in records if r["stage1_truncated"]) / max(1, len(records)), 4
    )
    overall["budget_continued_rate"] = round(
        sum(1 for r in records if r["budget_continued"]) / max(1, len(records)), 4
    )
    if len(by_diff) > 1:
        overall["difficulty_breakdown"] = {
            diff: aggregate_eval_results(d_recs, ks=ks)["pass_at_k"] for diff, d_recs in sorted(by_diff.items())
        }
    return overall, records


def _resolve_eval_visible_gpus(n_gpus: int) -> list[str]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw and raw.lower() not in {"none", "-1", "void"}:
        devs = [d.strip() for d in raw.split(",") if d.strip() and d.strip() != "-1"]
        if len(devs) >= n_gpus:
            return devs[:n_gpus]
    return [str(i) for i in range(n_gpus)]


def _apply_thinking_budget_continuations(
    llm: Any,
    prompts_with_prefill: list[str],
    resp_per_task: list[list[dict[str, Any]]],
    prefill_prefix: str,
    temperature: float,
    top_p: float,
    cont_max_tokens: int,
    max_model_len: int,
    closing_tag: str = "</tool_call>",
) -> tuple[list[list[dict[str, Any]]], int]:
    """Qwen3 Thinking-Budget 二阶段代码续写：对思考预算耗尽或停在闭合符尚未输出代码的轨迹闭合思考并续写最终代码块。"""
    from vllm import SamplingParams  # type: ignore

    if cont_max_tokens <= 0 or not prefill_prefix:
        return resp_per_task, 0

    tok = llm.get_tokenizer()
    max_prompt_ids = max(512, int(max_model_len) - int(cont_max_tokens) - 24)

    need_indices: list[tuple[int, int, str, str]] = []
    cont_prompts: list[str] = []

    for t_idx, (p_full, cand_list) in enumerate(zip(prompts_with_prefill, resp_per_task)):
        base_p = p_full[: -len(prefill_prefix)] if (prefill_prefix and p_full.endswith(prefill_prefix)) else p_full
        base_ids = tok.encode(base_p, add_special_tokens=False)
        for c_idx, cand in enumerate(cand_list):
            ext = extract_code_and_think(str(cand.get("text", "")))
            if ext.code:
                continue
            raw_t = str(cand.get("text", "")).rstrip()
            if raw_t.endswith(("</think>", "</tool_call>", "<tool_call>")):
                bridge = "\n\n```python\n"
            else:
                bridge = f"\n{closing_tag}\n\n```python\n"

            bridge_ids = tok.encode(bridge, add_special_tokens=False)
            raw_ids = tok.encode(raw_t, add_special_tokens=False)
            allow_raw = max(128, max_prompt_ids - len(base_ids) - len(bridge_ids))
            if len(raw_ids) > allow_raw:
                head_n = allow_raw // 3
                tail_n = max(64, allow_raw - head_n - 8)
                raw_t = tok.decode(raw_ids[:head_n], skip_special_tokens=False) + "\n...\n" + tok.decode(raw_ids[-tail_n:], skip_special_tokens=False)

            need_indices.append((t_idx, c_idx, raw_t, bridge))
            cont_prompts.append(base_p + raw_t + bridge)

    if not cont_prompts:
        return resp_per_task, 0

    cont_sp = SamplingParams(
        n=1,
        temperature=float(temperature),
        top_p=float(top_p),
        max_tokens=int(cont_max_tokens),
        stop=["\n```", "```"],
    )
    cont_outs = llm.generate(cont_prompts, cont_sp)
    for (t_idx, c_idx, raw_t, bridge), out_item in zip(need_indices, cont_outs):
        gen_cand = out_item.outputs[0]
        gen_txt = str(gen_cand.text or "").strip()
        for prefix in ("```python", "```py", "```"):
            if gen_txt.lower().startswith(prefix):
                gen_txt = gen_txt[len(prefix) :].lstrip()
        if gen_txt.endswith("```"):
            gen_txt = gen_txt[:-3].rstrip()
        orig_finish = str(resp_per_task[t_idx][c_idx].get("finish_reason", ""))
        resp_per_task[t_idx][c_idx] = {
            "text": f"{raw_t}{bridge}{gen_txt}\n```",
            "finish_reason": str(gen_cand.finish_reason),
            "stage1_finish_reason": orig_finish,
            "budget_continued": True,
        }
    return resp_per_task, len(cont_prompts)


def _ensure_short_tmpdir() -> None:
    if os.name != "nt" and len(os.environ.get("TMPDIR", "")) > 32:
        short_tmp = Path(f"/tmp/crl_ev_{os.getpid()}")
        short_tmp.mkdir(parents=True, exist_ok=True)
        os.environ["TMPDIR"] = str(short_tmp)


def _run_eval_generate_worker(payload_path: Path, out_path: Path) -> None:
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    _ensure_short_tmpdir()
    from vllm import LLM, SamplingParams  # type: ignore

    req = json.loads(payload_path.read_text(encoding="utf-8"))
    max_model_len = int(req["max_model_len"])
    llm = LLM(
        model=req["checkpoint_path"],
        tensor_parallel_size=1,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=float(req.get("gpu_mem", 0.82)),
        max_model_len=max_model_len,
    )
    sp = SamplingParams(
        n=int(req["n_samples"]),
        temperature=float(req["temperature"]),
        top_p=float(req["top_p"]),
        max_tokens=int(req["max_tokens"]),
    )
    prompts = req["prompts"]
    outputs = llm.generate(prompts, sp)
    prefill_prefix = str(req.get("prefill_prefix", ""))
    res = [
        [{"text": prefill_prefix + cand.text, "finish_reason": str(cand.finish_reason)} for cand in out.outputs]
        for out in outputs
    ]
    stage1_backup = out_path.with_name(f"{out_path.stem}_stage1.json")
    stage1_backup.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    if bool(req.get("enable_continuation", True)) and prefill_prefix:
        res, _ = _apply_thinking_budget_continuations(
            llm=llm,
            prompts_with_prefill=prompts,
            resp_per_task=res,
            prefill_prefix=prefill_prefix,
            temperature=float(req["temperature"]),
            top_p=float(req["top_p"]),
            cont_max_tokens=int(req.get("cont_max_tokens", 2048)),
            max_model_len=max_model_len,
            closing_tag=str(req.get("closing_tag", "</tool_call>")),
        )
    out_path.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")


def run_native_benchmark_eval(
    cfg: dict[str, Any],
    hw_info: HardwareInfo,
    checkpoint_path: str,
    label: str,
    tracker: ExperimentTracker,
) -> dict[str, Any]:
    """使用 vLLM 在内置四基准上运行完整 Thinking-Aware + Thinking-Budget 代码续写评测（支持单卡与多卡数据并行）。"""
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    _ensure_short_tmpdir()
    from transformers import AutoTokenizer  # type: ignore

    try:
        from code_rl.model_compat import ensure_compat_model_dir  # type: ignore

        checkpoint_path = ensure_compat_model_dir(checkpoint_path)
    except ImportError:
        pass

    eval_cfg = cfg["eval"]
    dec = eval_cfg.get("decoding", {})
    bdir = Path(eval_cfg.get("benchmarks_dir", Path(cfg["paths"]["data_dir"]) / "benchmarks"))
    suites = load_bundled_benchmark_tasks(bdir, selected_benchmarks=eval_cfg.get("benchmarks"))
    if not suites:
        raise FileNotFoundError(f"未在 {bdir} 下找到任何内置评测基准 Parquet 文件")

    temp = float(dec.get("temperature", 0.6))
    top_p = float(dec.get("top_p", 0.95))
    n_samples = int(dec.get("n_samples", 8))
    max_tokens = int(dec.get("max_new_tokens", 8192))
    enable_cont = bool(dec.get("enable_thinking_budget_continuation", True))
    cont_max_tokens = int(dec.get("answer_continuation_tokens", 2048)) if enable_cont else 0
    max_model_len = min(32768, max_tokens + cont_max_tokens + 4096)
    ks = tuple(sorted({int(k) for k in eval_cfg.get("ks", [1, 8]) if int(k) <= n_samples} | {1}))
    n_gpus = max(1, hw_info.effective_gpus)
    dp_workers = n_gpus if n_gpus >= 2 else 1
    sbx_workers = max(int(cfg.get("hardware", {}).get("sandbox_max_workers", 8)), min(32, 8 * dp_workers))

    label_norm = str(label).strip().lower()
    use_think_prefill = label_norm != "base"
    prefill_prefix = "<think>\n" if use_think_prefill else ""
    closing_tag = "</think>" if label_norm == "opd" else "</tool_call>"
    tracker.log(
        f"[NativeEval] 加载模型: {checkpoint_path} (label={label}, think_prefill={use_think_prefill}, "
        f"thinking_budget_cont={enable_cont} (+{cont_max_tokens}), dp_workers={dp_workers}, n={n_samples}, max_tokens={max_tokens})"
    )
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, trust_remote_code=True)

    all_predictions: list[dict[str, Any]] = []
    bench_summaries: dict[str, Any] = {}

    if dp_workers <= 1:
        from vllm import LLM, SamplingParams  # type: ignore

        llm = LLM(
            model=checkpoint_path,
            tensor_parallel_size=1,
            trust_remote_code=True,
            dtype="bfloat16",
            gpu_memory_utilization=0.82,
            max_model_len=max_model_len,
        )
        sp = SamplingParams(n=n_samples, temperature=temp, top_p=top_p, max_tokens=max_tokens)

        for suite_name, tasks in suites.items():
            tracker.log(f"[NativeEval] 开始生成基准 [{suite_name}] ({len(tasks)} 题 x {n_samples} 采样)...")
            prompts = [
                tokenizer.apply_chat_template(
                    build_chat_messages(t["user_prompt"]), tokenize=False, add_generation_prompt=True
                )
                + prefill_prefix
                for t in tasks
            ]
            outputs = llm.generate(prompts, sp)
            resp_per_task = [
                [{"text": prefill_prefix + cand.text, "finish_reason": str(cand.finish_reason)} for cand in out.outputs]
                for out in outputs
            ]
            if enable_cont and use_think_prefill:
                resp_per_task, n_cont = _apply_thinking_budget_continuations(
                    llm=llm,
                    prompts_with_prefill=prompts,
                    resp_per_task=resp_per_task,
                    prefill_prefix=prefill_prefix,
                    temperature=temp,
                    top_p=top_p,
                    cont_max_tokens=cont_max_tokens,
                    max_model_len=max_model_len,
                    closing_tag=closing_tag,
                )
                tracker.log(f"[NativeEval] [{suite_name}] Thinking-Budget 二阶段代码续写完成: {n_cont} 条")
            suite_summary, suite_records = evaluate_task_responses(
                tasks=tasks,
                responses_per_task=resp_per_task,
                timeout_seconds=float(cfg.get("sandbox", {}).get("timeout_seconds", 5.0)),
                max_workers=sbx_workers,
                ks=ks,
            )
            bench_summaries[suite_name] = suite_summary
            all_predictions.extend(suite_records)
            tracker.log(f"[NativeEval] [{suite_name}] 完成: {json.dumps(suite_summary['pass_at_k'], ensure_ascii=False)}")
    else:
        work_dir = tracker.exp_dir / "eval_shards"
        work_dir.mkdir(parents=True, exist_ok=True)
        visible_devs = _resolve_eval_visible_gpus(dp_workers)

        flat_prompts: list[str] = []
        suite_slices: list[tuple[str, list[dict[str, Any]], int, int]] = []
        for suite_name, tasks in suites.items():
            s_start = len(flat_prompts)
            for t in tasks:
                flat_prompts.append(
                    tokenizer.apply_chat_template(
                        build_chat_messages(t["user_prompt"]), tokenize=False, add_generation_prompt=True
                    )
                    + prefill_prefix
                )
            suite_slices.append((suite_name, tasks, s_start, len(flat_prompts)))

        tracker.log(f"[NativeEval] 启动 {dp_workers} 卡并行采样（共 {len(flat_prompts)} 题 x {n_samples} 采样, max_tokens={max_tokens}, max_model_len={max_model_len}）...")
        procs: list[tuple[int, list[int], Path, Path, Any, subprocess.Popen[Any]]] = []
        src_dir = str(Path(__file__).resolve().parents[2])
        for s_idx in range(dp_workers):
            orig_indices = list(range(s_idx, len(flat_prompts), dp_workers))
            s_req = work_dir / f"eval_req_s{s_idx}.json"
            s_out = work_dir / f"eval_out_s{s_idx}.json"
            w_log_path = work_dir / f"worker_s{s_idx}.log"
            s_req.write_text(
                json.dumps(
                    {
                        "checkpoint_path": checkpoint_path,
                        "prompts": [flat_prompts[i] for i in orig_indices],
                        "n_samples": n_samples,
                        "temperature": temp,
                        "top_p": top_p,
                        "max_tokens": max_tokens,
                        "max_model_len": max_model_len,
                        "prefill_prefix": prefill_prefix,
                        "enable_continuation": enable_cont and use_think_prefill,
                        "cont_max_tokens": cont_max_tokens,
                        "closing_tag": closing_tag,
                        "gpu_mem": 0.82,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(visible_devs[s_idx])
            env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
            env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{env.get('PYTHONPATH', '')}".strip(os.pathsep)
            cdir = work_dir / f"gpu_cache_{s_idx}"
            for sub in ("xdg", "vllm", "inductor", "triton"):
                (cdir / sub).mkdir(parents=True, exist_ok=True)
            short_tmp = Path(f"/tmp/crl_ev_{os.getpid()}_{s_idx}")
            short_tmp.mkdir(parents=True, exist_ok=True)
            env["TMPDIR"] = str(short_tmp)
            env["XDG_CACHE_HOME"] = str(cdir / "xdg")
            env["VLLM_CACHE_ROOT"] = str(cdir / "vllm")
            env["TORCHINDUCTOR_CACHE_DIR"] = str(cdir / "inductor")
            env["TRITON_CACHE_DIR"] = str(cdir / "triton")
            cmd = [
                sys.executable,
                "-m",
                "code_rl.evaluation.native_eval",
                "--worker-generate",
                "--payload",
                str(s_req),
                "--out",
                str(s_out),
            ]
            w_log_fh = w_log_path.open("w", encoding="utf-8", errors="replace")
            p = subprocess.Popen(cmd, stdout=w_log_fh, stderr=subprocess.STDOUT, env=env)
            procs.append((s_idx, orig_indices, s_out, w_log_path, w_log_fh, p))

        flat_responses: list[list[dict[str, Any]]] = [[] for _ in range(len(flat_prompts))]
        errors: list[str] = []
        for s_idx, orig_indices, s_out, w_log_path, w_log_fh, p in procs:
            rc = p.wait()
            w_log_fh.close()
            if rc != 0:
                log_tail = w_log_path.read_text(encoding="utf-8", errors="replace")[-2000:] if w_log_path.exists() else ""
                errors.append(f"[eval_shard={s_idx} rc={rc}] {log_tail}")
                continue
            shard_res = json.loads(s_out.read_text(encoding="utf-8"))
            for local_i, global_i in enumerate(orig_indices):
                flat_responses[global_i] = shard_res[local_i]
        if errors:
            raise RuntimeError("并行评测生成失败:\n" + "\n".join(errors))

        for suite_name, tasks, s_start, s_end in suite_slices:
            suite_summary, suite_records = evaluate_task_responses(
                tasks=tasks,
                responses_per_task=flat_responses[s_start:s_end],
                timeout_seconds=float(cfg.get("sandbox", {}).get("timeout_seconds", 5.0)),
                max_workers=sbx_workers,
                ks=ks,
            )
            bench_summaries[suite_name] = suite_summary
            all_predictions.extend(suite_records)
            tracker.log(f"[NativeEval] [{suite_name}] 完成: {json.dumps(suite_summary['pass_at_k'], ensure_ascii=False)}")

    overall = aggregate_eval_results(all_predictions, ks=ks)
    final_metrics = {
        "dry_run": False,
        "executed": True,
        "mode": "native",
        "label": label,
        "checkpoint": checkpoint_path,
        "pass_at_k": overall["pass_at_k"],
        "avg_response_chars": overall["avg_response_chars"],
        "truncation_rate": overall["truncation_rate"],
        "error_breakdown": overall["error_breakdown"],
        "lcb_pass1": bench_summaries.get("livecodebench", {}).get("pass_at_k", {}).get("pass@1", "N/A"),
        "humaneval_plus_pass1": bench_summaries.get("humaneval_plus", {}).get("pass_at_k", {}).get("pass@1", "N/A"),
        "mbpp_plus_pass1": bench_summaries.get("mbpp_plus", {}).get("pass_at_k", {}).get("pass@1", "N/A"),
        "bigcodebench_pass1": bench_summaries.get("bigcodebench", {}).get("pass_at_k", {}).get("pass@1", "N/A"),
        "benchmarks": bench_summaries,
    }
    tracker.write_predictions(all_predictions)
    tracker.record_metrics(final_metrics)
    return final_metrics


def _main_eval_worker() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-generate", action="store_true", required=True)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    _run_eval_generate_worker(args.payload, args.out)


if __name__ == "__main__":
    _main_eval_worker()
