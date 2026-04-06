import argparse
import hashlib
import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

from openai import OpenAI

LETTERS = ["A", "B", "C", "D"]


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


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


def extract_answer_letter(text: str) -> str:
    if not text:
        return ""
    obj = extract_json_obj(text)
    if isinstance(obj, dict):
        for k in ("answer", "final_answer"):
            v = str(obj.get(k, "")).strip().upper()
            if any(x in v for x in ["|", ",", "/", " "]):
                continue
            if v in LETTERS:
                return v
    # strict fallback: only explicit single-letter answer tag
    m = re.search(r'"(?:answer|final_answer)"\s*:\s*"([ABCD])"', text, flags=re.I)
    if m:
        return m.group(1).upper()
    return ""


def parse_confidence(text: str) -> float:
    obj = extract_json_obj(text)
    if isinstance(obj, dict):
        for k in ["confidence", "conf"]:
            try:
                v = float(obj.get(k, 0.0))
                return max(0.0, min(1.0, v))
            except Exception:
                pass
    return 0.0


def extract_best_from_score(text: str) -> str:
    obj = extract_json_obj(text)
    if not isinstance(obj, dict):
        return ""
    score = obj.get("score", {})
    if not isinstance(score, dict):
        return ""
    vals = {}
    for k in LETTERS:
        try:
            vals[k] = float(score.get(k, -1e9))
        except Exception:
            vals[k] = -1e9
    if not vals:
        return ""
    best = max(vals, key=vals.get)
    if vals[best] <= -1e8:
        return ""
    return best


class LLMRunner:
    def __init__(self, client: OpenAI, model: str, cache_dir: Path, max_retries: int = 4):
        self.client = client
        self.model = model
        self.cache_dir = cache_dir
        self.max_retries = max_retries
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.stats = {"cache_hits": 0, "api_calls": 0, "retries": 0, "errors": 0}

    def reset_stats(self):
        with self._lock:
            self.stats = {"cache_hits": 0, "api_calls": 0, "retries": 0, "errors": 0}

    def call(self, messages: List[Dict], temperature: float = 0.0, max_tokens: int = 220):
        key = stable_hash({"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens})
        p = self.cache_dir / f"{key}.json"
        if p.exists():
            with self._lock:
                self.stats["cache_hits"] += 1
            return json.loads(p.read_text(encoding="utf-8"))

        last_err = None
        for i in range(self.max_retries):
            try:
                res = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                out = {"content": (res.choices[0].message.content or "").strip()}
                p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
                with self._lock:
                    self.stats["api_calls"] += 1
                return out
            except Exception as e:
                last_err = str(e)
                with self._lock:
                    self.stats["retries"] += 1
                time.sleep((2 ** i) + random.random())

        with self._lock:
            self.stats["errors"] += 1
        return {"content": "", "error": last_err or "unknown"}


def row_to_item(i: int, row: Dict):
    answer_key = ""
    for k in row.keys():
        if "ANSWER" in str(k).upper():
            answer_key = k
            break
    return {
        "id": str(i),
        "story": row.get("STORY", ""),
        "question": row.get("QUESTION", ""),
        "choices": [
            row.get("OPTION-A", ""),
            row.get("OPTION-B", ""),
            row.get("OPTION-C", ""),
            row.get("OPTION-D", ""),
        ],
        "gold": str(row.get(answer_key, "")).strip().upper(),
    }


def build_direct_prompt(item: Dict) -> List[Dict]:
    system = (
        "You solve multiple-choice Theory-of-Mind persuasion questions. "
        "Return JSON only: {\"answer\":\"A|B|C|D\",\"confidence\":0-1}. "
        "IMPORTANT: answer must be exactly ONE letter from A/B/C/D, never multiple letters."
    )
    user = {
        "story": item["story"],
        "question": item["question"],
        "options": {"A": item["choices"][0], "B": item["choices"][1], "C": item["choices"][2], "D": item["choices"][3]},
    }
    return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]


def build_memory_prompt(item: Dict) -> List[Dict]:
    system = (
        "You are a memory agent for persuasion strategy QA. "
        "Decide useful memory fields by yourself, but you MUST capture the core blocker/objection from the story. "
        "Output JSON only with wrapper schema: "
        "{\"memory_plan\":[...],\"memory\":{...},\"why_useful\":\"short\"}."
    )
    user = {
        "story": item["story"],
        "question": item["question"],
        "options": {"A": item["choices"][0], "B": item["choices"][1], "C": item["choices"][2], "D": item["choices"][3]},
    }
    return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]


def build_solver_prompt(item: Dict, memory_obj: Dict) -> List[Dict]:
    system = (
        "You are a solver for persuasion strategy selection. "
        "Use memory to score each option by how directly it addresses the blocker in the story. "
        "Output JSON only with keys: "
        "{\"score\":{\"A\":0-10,\"B\":0-10,\"C\":0-10,\"D\":0-10},"
        "\"answer\":\"A|B|C|D\",\"confidence\":0-1,\"reason\":\"short\"}. "
        "IMPORTANT: answer must be exactly ONE letter from A/B/C/D, never multiple letters."
    )
    user = {
        "story": item["story"],
        "question": item["question"],
        "options": {"A": item["choices"][0], "B": item["choices"][1], "C": item["choices"][2], "D": item["choices"][3]},
        "memory": memory_obj,
    }
    return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]


def build_reflector_prompt(item: Dict, memory_obj: Dict, solver_obj: Dict) -> List[Dict]:
    system = (
        "You are a reflector/verifier. "
        "Check whether solver's selected option truly addresses the blocker from memory. "
        "If solver misses blocker alignment, revise to a better option. "
        "Output JSON only: {\"final_answer\":\"A|B|C|D\",\"confidence\":0-1,\"verdict\":\"keep|revise\",\"note\":\"short\"}. "
        "IMPORTANT: final_answer must be exactly ONE letter from A/B/C/D, never multiple letters."
    )
    user = {
        "story": item["story"],
        "question": item["question"],
        "options": {"A": item["choices"][0], "B": item["choices"][1], "C": item["choices"][2], "D": item["choices"][3]},
        "memory": memory_obj,
        "solver": solver_obj,
    }
    return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]


def build_force_choice_prompt(item: Dict) -> List[Dict]:
    system = (
        "Choose exactly one best option letter. "
        "Output JSON only: {\"answer\":\"A|B|C|D\"}. "
        "Do not output multiple letters."
    )
    user = {
        "story": item["story"],
        "question": item["question"],
        "options": {"A": item["choices"][0], "B": item["choices"][1], "C": item["choices"][2], "D": item["choices"][3]},
    }
    return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]


def evaluate(data: List[Dict], runner: LLMRunner, mode: str, concurrency: int, checkpoint_path: Path):
    results = [None] * len(data)
    t0 = time.time()

    def save_partial():
        packed = [r for r in results if r is not None]
        save_json(checkpoint_path, packed)

    def one(i: int, item: Dict):
        if mode == "direct":
            d = runner.call(build_direct_prompt(item), temperature=0.0, max_tokens=180)
            pred = extract_answer_letter(d.get("content", ""))
            if pred not in LETTERS:
                fx = runner.call(build_force_choice_prompt(item), temperature=0.0, max_tokens=80)
                pred = extract_answer_letter(fx.get("content", ""))
            trace = {"direct": d.get("content", "")}
        else:
            d = runner.call(build_direct_prompt(item), temperature=0.0, max_tokens=180)
            d_pred = extract_answer_letter(d.get("content", ""))

            m = runner.call(build_memory_prompt(item), temperature=0.0, max_tokens=220)
            mem_raw = extract_json_obj(m.get("content", "")) or {}
            mem_obj = mem_raw.get("memory", mem_raw) if isinstance(mem_raw, dict) else {}

            s = runner.call(build_solver_prompt(item, mem_obj), temperature=0.0, max_tokens=220)
            s_obj = extract_json_obj(s.get("content", "")) or {}
            s_pred = extract_answer_letter(s.get("content", ""))
            if s_pred not in LETTERS:
                s_pred = extract_best_from_score(s.get("content", ""))
            s_conf = parse_confidence(s.get("content", ""))

            r = runner.call(build_reflector_prompt(item, mem_obj, s_obj), temperature=0.0, max_tokens=220)
            r_pred = extract_answer_letter(r.get("content", ""))
            r_conf = parse_confidence(r.get("content", ""))

            pred = d_pred if d_pred in LETTERS else (s_pred if s_pred in LETTERS else "")
            if s_pred in LETTERS and r_pred in LETTERS and s_pred == r_pred and s_pred != pred:
                pred = s_pred
            elif r_pred in LETTERS and r_conf >= 0.70 and r_pred != pred:
                pred = r_pred
            elif s_pred in LETTERS and s_conf >= 0.75 and s_pred != pred:
                pred = s_pred
            if pred not in LETTERS:
                fx = runner.call(build_force_choice_prompt(item), temperature=0.0, max_tokens=80)
                pred = extract_answer_letter(fx.get("content", ""))

            trace = {
                "direct_aux": d.get("content", ""),
                "memory": m.get("content", ""),
                "solver": s.get("content", ""),
                "reflector": r.get("content", ""),
            }

        if pred not in LETTERS:
            pred = "A"
        ok = int(pred == item["gold"])
        return i, {
            "id": item["id"],
            "gold": item["gold"],
            "pred": pred,
            "correct": ok,
            "trace": trace,
        }

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        futs = {ex.submit(one, i, it): i for i, it in enumerate(data)}
        done = 0
        for fut in as_completed(futs):
            i = futs[fut]
            try:
                _, rec = fut.result()
            except Exception as e:
                rec = {"id": data[i]["id"], "gold": data[i]["gold"], "pred": "A", "correct": int(data[i]["gold"] == "A"), "trace": {"error": str(e)}}
            results[i] = rec
            done += 1
            if done % 10 == 0:
                save_partial()
                packed = [r for r in results if r is not None]
                acc = sum(r["correct"] for r in packed) / max(1, len(packed))
                dt = time.time() - t0
                spd = done / max(1e-6, dt)
                eta = (len(data) - done) / max(1e-6, spd)
                st = runner.stats.copy()
                print(f"[{mode}] {done}/{len(data)} acc={acc:.4f} speed={spd:.2f}/s eta={eta:.1f}s cache={st['cache_hits']} api={st['api_calls']} retries={st['retries']} errors={st['errors']}")

    packed = [r for r in results if r is not None]
    save_json(checkpoint_path, packed)
    return sum(r["correct"] for r in packed) / max(1, len(packed)), packed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="tombench/Persuasion Story Task.jsonl")
    ap.add_argument("--base_url", default="http://210.28.134.54:8002/v1")
    ap.add_argument("--api_key", default="EMPTY")
    ap.add_argument("--model", default="glm-4-9b-chat")
    ap.add_argument("--mode", choices=["direct", "agent", "both"], default="both")
    ap.add_argument("--max_items", type=int, default=0)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out_dir", default="outputs_tombench")
    ap.add_argument("--cache_dir", default="outputs/cache_tombench")
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--max_retries", type=int, default=4)
    args = ap.parse_args()

    rows = load_jsonl(Path(args.input))
    items = [row_to_item(i, r) for i, r in enumerate(rows)]
    rnd = random.Random(args.seed)
    rnd.shuffle(items)
    if args.max_items > 0:
        items = items[: args.max_items]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    runner = LLMRunner(client=client, model=args.model, cache_dir=Path(args.cache_dir), max_retries=args.max_retries)

    modes = [args.mode] if args.mode in ("direct", "agent") else ["direct", "agent"]
    summary = []
    for m in modes:
        runner.reset_stats()
        print(f"[RUN] mode={m}, n={len(items)}")
        acc, _ = evaluate(items, runner, m, args.concurrency, out_dir / f"tombench_{m}_predictions.json")
        summary.append({"dataset": "tombench", "mode": m, "n": len(items), "accuracy": round(acc, 4)})
        print(f"[DONE] mode={m}, acc={acc:.4f}")

    save_json(out_dir / "summary.json", summary)
    print("[SUMMARY]")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
