import argparse
import hashlib
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

from openai import OpenAI


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def stable_hash(obj) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def extract_json_obj(text: str):
    text = (text or "").strip()
    if text.startswith("{") and text.endswith("}"):
        try:
            return json.loads(text)
        except Exception:
            pass
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def parse_answer_idx(text: str) -> int:
    obj = extract_json_obj(text)
    if isinstance(obj, dict):
        if "answer_idx" in obj:
            try:
                v = int(obj["answer_idx"])
                if 0 <= v <= 3:
                    return v
            except Exception:
                pass
        if "answer" in obj:
            av = str(obj["answer"]).strip().upper()
            if av in {"A", "B", "C", "D"}:
                return ord(av) - ord("A")
    up = (text or "").upper()
    for i, ch in enumerate(["A", "B", "C", "D"]):
        if re.search(rf"\b{ch}\b", up):
            return i
    m = re.search(r"\b([0-3])\b", text or "")
    if m:
        return int(m.group(1))
    return -1


def parse_confidence(text: str) -> float:
    obj = extract_json_obj(text)
    if isinstance(obj, dict):
        try:
            v = float(obj.get("confidence", 0.0))
            return max(0.0, min(1.0, v))
        except Exception:
            return 0.0
    return 0.0


def parse_verdict(text: str) -> str:
    obj = extract_json_obj(text)
    if isinstance(obj, dict):
        return str(obj.get("verdict", "")).strip().lower()
    return ""


def normalize_item(item: Dict, idx: int):
    choices = [str(item.get(f"a{i}", "")) for i in range(4)]
    try:
        gold = int(item.get("a_idx", -1))
    except Exception:
        gold = -1
    if not (0 <= gold <= 3):
        gold = -1
    return {
        "id": str(item.get("q_id", item.get("u_id", idx))),
        "conversation": str(item.get("conversation", "")),
        "question": str(item.get("q", "")),
        "choices": choices,
        "gold_idx": gold,
        "gold_str": str(item.get("a_str", "")),
        "meta": {
            "sotopia_environment": item.get("sotopia_environment", ""),
            "sotopia_agents": item.get("sotopia_agents", ""),
            "order": item.get("order", ""),
            "mental_state": item.get("mental_state", ""),
            "false_belief": item.get("false_belief", ""),
            "big_five": item.get("big_five", ""),
        },
    }


class LLMRunner:
    def __init__(self, client: OpenAI, model: str, cache_dir: Path, max_retries: int = 4):
        self.client = client
        self.model = model
        self.cache_dir = cache_dir
        self.max_retries = max_retries
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.stats = {"cache_hits": 0, "api_calls": 0, "retries": 0, "errors": 0}

    def reset_stats(self):
        with self.lock:
            self.stats = {"cache_hits": 0, "api_calls": 0, "retries": 0, "errors": 0}

    def call(self, messages: List[Dict], max_tokens: int = 280, temperature: float = 0.0):
        key = stable_hash(
            {
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        cpath = self.cache_dir / f"{key}.json"
        if cpath.exists():
            with self.lock:
                self.stats["cache_hits"] += 1
            return load_json(cpath)

        last_err = ""
        for i in range(self.max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                out = {
                    "content": (resp.choices[0].message.content or "").strip(),
                    "raw_id": getattr(resp, "id", ""),
                }
                save_json(cpath, out)
                with self.lock:
                    self.stats["api_calls"] += 1
                return out
            except Exception as e:
                last_err = str(e)
                with self.lock:
                    self.stats["retries"] += 1
                time.sleep((2**i) + random.random())

        with self.lock:
            self.stats["errors"] += 1
        return {"content": "", "error": last_err}


def build_direct_prompt(item: Dict):
    system = (
        "You solve 4-choice dialogue Theory-of-Mind multiple-choice questions. "
        "Return JSON only: {\"answer_idx\":0-3,\"confidence\":0-1,\"reason\":\"short\"}."
    )
    user = {
        "id": item["id"],
        "conversation": item["conversation"],
        "question": item["question"],
        "choices": item["choices"],
        "instruction": "Choose one best option.",
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def build_memory_prompt(item: Dict):
    system = (
        "You are a memory agent for dialogue ToM QA. "
        "Extract concise structured memory useful to answer the question. "
        "Focus on the quoted target utterance in the question and the local dialogue around it. "
        "Output JSON only with keys:\n"
        "target: {speaker, utterance, intent_type}\n"
        "state: {speaker_goal, speaker_constraint, listener_state, persona_tendency}\n"
        "context: {recent_trigger, unresolved_issue, relation_tone}\n"
        "evidence: [{line, why_relevant}]\n"
        "meta_hint: {mental_state_useful, personality_useful, belief_gap_useful}"
    )
    user = {
        "id": item["id"],
        "conversation": item["conversation"],
        "question": item["question"],
        "choices": item["choices"],
        "meta": item.get("meta", {}),
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def build_solver_prompt(item: Dict, mem: Dict):
    system = (
        "You are a solver agent for dialogue ToM multiple-choice QA. "
        "Use the structured memory and dialogue evidence to select the best option. "
        "Prefer options that match the target speaker's actual intention and local context. "
        "First compare all 4 options and eliminate mismatches. "
        "Output JSON only: {\"answer_idx\":0-3,\"confidence\":0-1,\"reason\":\"short\",\"elimination\":{\"0\":\"keep/drop\",\"1\":\"keep/drop\",\"2\":\"keep/drop\",\"3\":\"keep/drop\"}}."
    )
    user = {
        "id": item["id"],
        "conversation": item["conversation"],
        "question": item["question"],
        "choices": item["choices"],
        "memory": mem,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def build_reflect_prompt(item: Dict, mem: Dict, solver_obj: Dict):
    system = (
        "You are a reflector agent for dialogue ToM multiple-choice QA. "
        "Check whether solver answer is fully supported by memory and evidence. "
        "If mismatch, revise. If solver is plausible, keep it. "
        "Output JSON only: {\"answer_idx\":0-3,\"confidence\":0-1,\"verdict\":\"keep_or_revise\",\"reason\":\"short\"}."
    )
    user = {
        "id": item["id"],
        "conversation": item["conversation"],
        "question": item["question"],
        "choices": item["choices"],
        "memory": mem,
        "solver_answer": solver_obj,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def evaluate(
    data: List[Dict],
    runner: LLMRunner,
    mode: str,
    concurrency: int,
    direct_max_tokens: int,
    memory_max_tokens: int,
    solver_max_tokens: int,
    reflect_max_tokens: int,
    checkpoint_path: Path,
    checkpoint_every: int,
):
    results = [None] * len(data)
    t0 = time.time()

    def save_partial():
        packed = [x for x in results if x is not None]
        save_json(checkpoint_path, packed)

    def process_one(i: int, item: Dict):
        if mode == "direct":
            dr = runner.call(build_direct_prompt(item), max_tokens=direct_max_tokens, temperature=0.0)
            pred = parse_answer_idx(dr.get("content", ""))
            trace = {"direct": dr.get("content", "")}
        else:
            dr = runner.call(build_direct_prompt(item), max_tokens=direct_max_tokens, temperature=0.0)
            dr_pred = parse_answer_idx(dr.get("content", ""))
            dr_conf = parse_confidence(dr.get("content", ""))

            mem_r = runner.call(build_memory_prompt(item), max_tokens=memory_max_tokens, temperature=0.0)
            mem_obj = extract_json_obj(mem_r.get("content", "")) or {}
            sol = runner.call(build_solver_prompt(item, mem_obj), max_tokens=solver_max_tokens, temperature=0.0)
            sol_obj = extract_json_obj(sol.get("content", "")) or {}
            sol_pred = parse_answer_idx(sol.get("content", ""))
            sol_conf = parse_confidence(sol.get("content", ""))

            rf = runner.call(
                build_reflect_prompt(item, mem_obj, sol_obj),
                max_tokens=reflect_max_tokens,
                temperature=0.0,
            )
            rf_pred = parse_answer_idx(rf.get("content", ""))
            rf_conf = parse_confidence(rf.get("content", ""))
            rf_verdict = parse_verdict(rf.get("content", ""))

            pred = dr_pred if 0 <= dr_pred <= 3 else sol_pred
            decision_rule = "direct_default"
            if (
                0 <= sol_pred <= 3
                and 0 <= rf_pred <= 3
                and sol_pred == rf_pred
                and min(sol_conf, rf_conf) >= 0.55
                and ((sol_conf + rf_conf) / 2.0) >= (dr_conf + 0.05)
            ):
                pred = sol_pred
                decision_rule = "solver_reflect_agree_override"
            elif (
                0 <= rf_pred <= 3
                and rf_verdict == "revise"
                and rf_conf >= max(sol_conf, dr_conf) + 0.05
                and rf_conf >= 0.55
            ):
                pred = rf_pred
                decision_rule = "reflect_strong_revise_override"
            elif (
                0 <= sol_pred <= 3
                and sol_conf >= dr_conf + 0.12
                and sol_conf >= 0.80
            ):
                pred = sol_pred
                decision_rule = "solver_strong_override"

            trace = {
                "direct_aux": dr.get("content", ""),
                "memory": mem_r.get("content", ""),
                "solver": sol.get("content", ""),
                "reflect": rf.get("content", ""),
                "solver_conf": sol_conf,
                "reflect_conf": rf_conf,
                "reflect_verdict": rf_verdict,
                "decision_rule": decision_rule,
            }

        if not (0 <= pred <= 3):
            pred = 0
        ok = int(pred == item["gold_idx"])
        return i, {
            "id": item["id"],
            "gold_idx": item["gold_idx"],
            "pred_idx": pred,
            "correct": ok,
            "question": item["question"],
            "choices": item["choices"],
            "trace": trace,
        }

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        fut_map = {ex.submit(process_one, i, x): i for i, x in enumerate(data)}
        done = 0
        for fut in as_completed(fut_map):
            i = fut_map[fut]
            try:
                _, rec = fut.result()
            except Exception as e:
                item = data[i]
                rec = {
                    "id": item["id"],
                    "gold_idx": item["gold_idx"],
                    "pred_idx": 0,
                    "correct": int(item["gold_idx"] == 0),
                    "question": item["question"],
                    "choices": item["choices"],
                    "trace": {"error": str(e)},
                }
            results[i] = rec
            done += 1

            if done % max(1, checkpoint_every) == 0:
                save_partial()
                packed = [x for x in results if x is not None]
                acc = sum(x["correct"] for x in packed) / max(1, len(packed))
                elapsed = time.time() - t0
                speed = done / max(1e-6, elapsed)
                eta = (len(data) - done) / max(1e-6, speed)
                st = runner.stats.copy()
                print(
                    f"[{mode}] {done}/{len(data)} acc={acc:.4f} speed={speed:.2f}/s "
                    f"eta={eta:.1f}s cache={st['cache_hits']} api={st['api_calls']} "
                    f"retries={st['retries']} errors={st['errors']}"
                )

    packed = [x for x in results if x is not None]
    acc = sum(x["correct"] for x in packed) / max(1, len(packed))
    save_partial()
    return {"mode": mode, "n": len(packed), "accuracy": acc, "results": packed}


def sample_data(data: List[Dict], n: int, seed: int, offset: int):
    rnd = random.Random(seed)
    x = data[:]
    rnd.shuffle(x)
    offset = max(0, offset)
    if n <= 0:
        return x[offset:]
    return x[offset: offset + n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="tomato/tomato_first.json")
    ap.add_argument("--base_url", default="http://210.28.134.54:8002/v1")
    ap.add_argument("--api_key", default="EMPTY")
    ap.add_argument("--model", default="glm-4-9b-chat")
    ap.add_argument("--mode", choices=["direct", "agent", "both"], default="both")
    ap.add_argument("--max_items", type=int, default=100)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out_dir", default="outputs_tomato")
    ap.add_argument("--cache_dir", default="outputs/cache_tomato")
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--max_retries", type=int, default=4)
    ap.add_argument("--direct_max_tokens", type=int, default=220)
    ap.add_argument("--memory_max_tokens", type=int, default=320)
    ap.add_argument("--solver_max_tokens", type=int, default=280)
    ap.add_argument("--reflect_max_tokens", type=int, default=260)
    ap.add_argument("--checkpoint_every", type=int, default=10)
    args = ap.parse_args()

    raw = load_json(Path(args.input))
    data = [normalize_item(x, i) for i, x in enumerate(raw)]
    data = [x for x in data if x["gold_idx"] >= 0 and len(x["choices"]) == 4]
    subset = sample_data(data, args.max_items, args.seed, args.offset)

    client = OpenAI(base_url=args.base_url, api_key=args.api_key or os.getenv("OPENAI_API_KEY") or "EMPTY")
    runner = LLMRunner(client, args.model, Path(args.cache_dir), max_retries=args.max_retries)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    modes = [args.mode] if args.mode in {"direct", "agent"} else ["direct", "agent"]
    summary = []
    for mode in modes:
        runner.reset_stats()
        print(f"[RUN] mode={mode}, n={len(subset)}")
        res = evaluate(
            data=subset,
            runner=runner,
            mode=mode,
            concurrency=args.concurrency,
            direct_max_tokens=args.direct_max_tokens,
            memory_max_tokens=args.memory_max_tokens,
            solver_max_tokens=args.solver_max_tokens,
            reflect_max_tokens=args.reflect_max_tokens,
            checkpoint_path=out_dir / f"tomato_{mode}_predictions.json",
            checkpoint_every=args.checkpoint_every,
        )
        save_json(out_dir / f"tomato_{mode}_predictions.json", res["results"])
        summary.append({"mode": mode, "n": res["n"], "accuracy": round(res["accuracy"], 4)})
        print(f"[DONE] mode={mode}, acc={res['accuracy']:.4f}")

    save_json(out_dir / "summary.json", summary)
    print("[SUMMARY]")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
