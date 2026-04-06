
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


TASK_FILES = {
    "desire": "desire_ee.json",
    "behavior": "behavior_qa.json",
    "judge": "judge_qa.json",
}

LETTER_SETS = {
    "desire": ["A", "B", "C", "D", "E"],
    "behavior": ["A", "B", "C", "D"],
    "judge": ["A", "B"],
}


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


def extract_answer_letter(text: str, legal: List[str]) -> str:
    if not text:
        return ""
    obj = extract_json_obj(text)
    if isinstance(obj, dict):
        ans = str(obj.get("answer", "")).strip().upper()
        if ans in legal:
            return ans
    up = text.upper()
    for ch in legal:
        if re.search(rf"\b{ch}\b", up):
            return ch
    return ""


def parse_confidence(text: str) -> float:
    obj = extract_json_obj(text)
    if isinstance(obj, dict):
        try:
            v = float(obj.get("confidence", 0.0))
            return max(0.0, min(1.0, v))
        except Exception:
            return 0.0
    return 0.0


def parse_judge_support(text: str):
    obj = extract_json_obj(text)
    if not isinstance(obj, dict):
        return {
            "answer": "",
            "confidence": 0.0,
            "last_turn_focus": "",
            "remaining_confusion": "",
            "strategy_fit": "",
            "is_relevant": False,
            "addresses_confusion": False,
            "negative_signal": False,
        }

    def as_bool(v):
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return v != 0
        if isinstance(v, str):
            s = v.strip().lower()
            if s in {"true", "yes", "y", "1"}:
                return True
            if s in {"false", "no", "n", "0", ""}:
                return False
        return False

    answer = str(obj.get("answer", "")).strip().upper()
    try:
        confidence = float(obj.get("confidence", 0.0))
    except Exception:
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    return {
        "answer": answer,
        "confidence": confidence,
        "last_turn_focus": str(obj.get("last_turn_focus", "")).strip(),
        "remaining_confusion": str(obj.get("remaining_confusion", "")).strip(),
        "strategy_fit": str(obj.get("strategy_fit", "")).strip(),
        "is_relevant": as_bool(obj.get("is_relevant", False)),
        "addresses_confusion": as_bool(obj.get("addresses_confusion", False)),
        "negative_signal": as_bool(obj.get("negative_signal", False)),
    }


class LLMRunner:
    def __init__(self, client: OpenAI, model: str, cache_dir: Path, max_retries: int = 6):
        self.client = client
        self.model = model
        self.cache_dir = cache_dir
        self.max_retries = max_retries
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.stats = {
            "cache_hits": 0,
            "api_calls": 0,
            "retries": 0,
            "errors": 0,
        }

    def reset_stats(self):
        with self._lock:
            self.stats = {
                "cache_hits": 0,
                "api_calls": 0,
                "retries": 0,
                "errors": 0,
            }

    def call(self, messages: List[Dict], temperature: float = 0.0, max_tokens: int = 256):
        key = stable_hash(
            {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            with self._lock:
                self.stats["cache_hits"] += 1
            return load_json(cache_file)

        last_err = None
        for i in range(self.max_retries):
            try:
                res = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                out = {
                    "content": (res.choices[0].message.content or "").strip(),
                    "usage": res.usage.model_dump() if getattr(res, "usage", None) else {},
                    "raw_id": getattr(res, "id", ""),
                }
                save_json(cache_file, out)
                with self._lock:
                    self.stats["api_calls"] += 1
                return out
            except Exception as e:
                last_err = str(e)
                with self._lock:
                    self.stats["retries"] += 1
                wait_s = (2**i) + random.random()
                time.sleep(wait_s)

        with self._lock:
            self.stats["errors"] += 1
        return {"content": "", "usage": {}, "error": last_err or "unknown error"}


def build_direct_prompt(task: str, item: Dict) -> List[Dict]:
    legal = LETTER_SETS[task]
    system = (
        "You solve multiple-choice questions about persuasive dialogue Theory-of-Mind. "
        "Return JSON only: {\"answer\":\"<LETTER>\",\"confidence\":0-1}. "
        f"Valid letters: {','.join(legal)}."
    )
    user = {
        "task": task,
        "dialogue_id": item["dialogue_id"],
        "background": item.get("background", ""),
        "dialogue": item.get("dialogue", ""),
        "question": item.get("question", ""),
        "choices": item.get("choices", []),
        "instruction": "Pick exactly one best answer letter.",
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def build_memory_prompt(task: str, item: Dict) -> List[Dict]:
    if task == "behavior":
        system = (
            "You are a short-term memory manager for persuasion strategy prediction. "
            "Build a structured agent memory with two layers. Output JSON only with keys:\n"
            "state_memory: {willingness, concern, trend, readiness}\n"
            "interaction_memory: {attempted_strategies, rejected_points, accepted_points, last_turn_signal, unresolved_objection}\n"
            "planning_hints: {needed_response_style, avoid_response_style, evidence}\n"
            "Keep values concise and grounded in dialogue."
        )
    elif task == "judge":
        system = (
            "You are a short-term memory manager for persuasion strategy effectiveness judgment. "
            "Build structured memory focused on the persuadee's latest need. Output JSON only with keys:\n"
            "state_memory: {willingness, concern, trend, readiness}\n"
            "interaction_memory: {attempted_strategies, rejected_points, accepted_points, last_turn_signal, unresolved_objection}\n"
            "judge_memory: {last_persuadee_focus, remaining_confusion, asked_or_implied_need, strategy_requirement, evidence}\n"
            "Keep values concise, grounded in dialogue, and centered on the persuadee's last utterance."
        )
    else:
        system = (
            "You are a short-term memory manager for persuasive dialogue ToM QA. "
            "Build a structured agent memory with two layers. Output JSON only with keys:\n"
            "state_memory: {willingness, concern, trend, readiness}\n"
            "interaction_memory: {attempted_strategies, rejected_points, accepted_points, last_turn_signal, unresolved_objection}\n"
            "planning_hints: {focus, evidence}\n"
            "Keep values concise and grounded in dialogue."
        )
    user = {
        "dialogue_id": item["dialogue_id"],
        "background": item.get("background", ""),
        "dialogue": item.get("dialogue", ""),
        "question": item.get("question", ""),
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def build_solver_prompt(task: str, item: Dict, memory_json: Dict) -> List[Dict]:
    legal = LETTER_SETS[task]
    if task == "behavior":
        system = (
            "You are a Solver Agent for persuasion strategy prediction. "
            "Use memory state to choose the next strategy option. "
            "Reason by: (1) identify persuadee core concern, (2) reject mismatched options, (3) pick best fit. "
            "Output JSON only: {\"answer\":\"<LETTER>\",\"confidence\":0-1,\"reason\":\"short\"}. "
            f"Valid letters: {','.join(legal)}."
        )
    elif task == "judge":
        system = (
            "You are a Solver Agent for persuasion strategy effectiveness judgment. "
            "The task is to judge whether the given strategy is the MOST effective one for the current moment. "
            "Focus heavily on the persuadee's LAST utterance. First identify what confusion, hesitation, or concern still remains. "
            "Then inspect the candidate strategy and judge whether it directly addresses that remaining confusion. "
            "If the strategy does not address the confusion, only partially addresses it, or shifts to an irrelevant topic, negate it. "
            "Treat A as yes/effective and B as no/not most effective unless the choices explicitly define otherwise. "
            "Output JSON only with keys: "
            "{\"answer\":\"A|B\",\"confidence\":0-1,"
            "\"last_turn_focus\":\"short\","
            "\"remaining_confusion\":\"short\","
            "\"strategy_fit\":\"direct|partial|irrelevant|counterproductive\","
            "\"reason\":\"short\"}."
        )
    else:
        system = (
            "You are a Solver Agent for persuasive dialogue QA. "
            "Use the provided memory state to answer the MCQ. "
            "Output JSON only: {\"answer\":\"<LETTER>\",\"confidence\":0-1,\"reason\":\"short\"}. "
            f"Valid letters: {','.join(legal)}."
        )
    user = {
        "task": task,
        "dialogue_id": item["dialogue_id"],
        "background": item.get("background", ""),
        "dialogue": item.get("dialogue", ""),
        "question": item.get("question", ""),
        "choices": item.get("choices", []),
        "memory": memory_json,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def build_reflect_prompt(task: str, item: Dict, memory_json: Dict, solver_answer: Dict) -> List[Dict]:
    legal = LETTER_SETS[task]
    if task == "judge":
        system = (
            "You are the FINAL Reflect Agent for persuasion strategy effectiveness judgment. "
            "You make the final decision. Re-read the dialogue and focus on the persuadee's LAST utterance. "
            "Identify the remaining confusion, hesitation, or direction of doubt. Then judge whether the candidate strategy could still be effective right now. "
            "Decision rule: if the persuadee clearly expresses a confusion/need and the strategy does NOT satisfy it, output the negative option. "
            "If the strategy is irrelevant, misses the expressed confusion, or shifts to another topic, output the negative option. "
            "But if the strategy could plausibly help with the current confusion, even partially or indirectly, keep the positive option. "
            "Be recall-oriented for effectiveness: only choose the negative option when the mismatch is clear. "
            "Output JSON only with keys: "
            "{\"answer\":\"A|B\",\"confidence\":0-1,\"verdict\":\"keep_or_revise\","
            "\"last_turn_focus\":\"short\",\"remaining_confusion\":\"short\","
            "\"is_relevant\":true_or_false,\"addresses_confusion\":true_or_false,"
            "\"negative_signal\":true_or_false,\"reason\":\"short\"}."
        )
    else:
        system = (
            "You are a Reflect Agent. Check if the solver answer is consistent with dialogue evidence and memory state. "
            "If wrong, revise it. Output JSON only: {\"answer\":\"<LETTER>\",\"confidence\":0-1,\"verdict\":\"keep_or_revise\"}. "
            f"Valid letters: {','.join(legal)}."
        )
    user = {
        "task": task,
        "dialogue_id": item["dialogue_id"],
        "background": item.get("background", ""),
        "dialogue": item.get("dialogue", ""),
        "question": item.get("question", ""),
        "choices": item.get("choices", []),
        "memory": memory_json,
        "solver_answer": solver_answer,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def build_behavior_scorer_prompt(item: Dict, memory_json: Dict) -> List[Dict]:
    system = (
        "You are an option-scoring agent for persuasion strategy prediction. "
        "Given dialogue state and four options A-D, score how suitable each option is as the NEXT strategy. "
        "Use the persuadee's latest concern and readiness. "
        "Output JSON only: "
        "{\"A\":0-10,\"B\":0-10,\"C\":0-10,\"D\":0-10,\"best\":\"A|B|C|D\",\"why\":\"short\"}."
    )
    user = {
        "dialogue_id": item["dialogue_id"],
        "background": item.get("background", ""),
        "dialogue": item.get("dialogue", ""),
        "question": item.get("question", ""),
        "choices": item.get("choices", []),
        "memory": memory_json,
        "instruction": "Prefer options that directly address the last persuadee concern.",
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def build_behavior_last_turn_judge_prompt(
    item: Dict,
    memory_json: Dict,
    last_persuadee_utt: str,
    direct_pred: str,
    solver_pred: str,
    scorer_pred: str,
) -> List[Dict]:
    system = (
        "You are a tie-break judge for persuasion strategy prediction. "
        "Focus on the persuadee's LAST utterance and unresolved objection. "
        "Choose one option A-D that best addresses the latest concern right now. "
        "Output JSON only: {\"answer\":\"A|B|C|D\",\"confidence\":0-1,\"focus\":\"short\"}."
    )
    user = {
        "dialogue_id": item["dialogue_id"],
        "background": item.get("background", ""),
        "dialogue": item.get("dialogue", ""),
        "question": item.get("question", ""),
        "choices": item.get("choices", []),
        "memory": memory_json,
        "last_persuadee_utterance": last_persuadee_utt,
        "candidate_answers": {
            "direct": direct_pred,
            "solver": solver_pred,
            "scorer": scorer_pred,
        },
        "instruction": (
            "Prioritize the option that directly responds to the latest concern signal in the final persuadee turn. "
            "Avoid options that skip or mismatch that concern."
        ),
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def build_judge_alignment_prompt(item: Dict, memory_json: Dict, solver_answer: Dict, last_persuadee_utt: str) -> List[Dict]:
    system = (
        "You are a strategy-alignment judge for persuasion effectiveness. "
        "The input contains a current dialogue and a candidate strategy to evaluate. "
        "Focus on the persuadee's LAST utterance. Extract the remaining confusion, hesitation, or information need. "
        "Then judge whether the candidate strategy directly satisfies that need. "
        "Rules: "
        "1) If the strategy directly answers the remaining confusion, it can be effective. "
        "2) If it only weakly relates, partially addresses, or skips the actual concern, mark it negative. "
        "3) If it changes topic, pushes pressure, or gives irrelevant persuasion, mark it negative. "
        "Assume A means effective / yes and B means not effective / no unless choices explicitly indicate otherwise. "
        "Output JSON only with keys: "
        "{\"answer\":\"A|B\",\"confidence\":0-1,"
        "\"last_turn_focus\":\"short\","
        "\"remaining_confusion\":\"short\","
        "\"is_relevant\":true_or_false,"
        "\"addresses_confusion\":true_or_false,"
        "\"negative_signal\":true_or_false,"
        "\"reason\":\"short\"}."
    )
    user = {
        "dialogue_id": item["dialogue_id"],
        "background": item.get("background", ""),
        "dialogue": item.get("dialogue", ""),
        "question": item.get("question", ""),
        "choices": item.get("choices", []),
        "memory": memory_json,
        "last_persuadee_utterance": last_persuadee_utt,
        "solver_answer": solver_answer,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def last_utterance(dialogue: str) -> str:
    lines = [x.strip().lower() for x in (dialogue or "").split("\n") if x.strip()]
    return lines[-1] if lines else ""


def last_persuadee_utterance(dialogue: str) -> str:
    lines = [x.strip() for x in (dialogue or "").split("\n") if x.strip()]
    for ln in reversed(lines):
        low = ln.lower()
        if "persuadee" in low or "user" in low or "seeker" in low or "listener" in low:
            return ln
    return lines[-1] if lines else ""


def build_desire_calibrator_prompt(item: Dict, memory_json: Dict) -> List[Dict]:
    system = (
        "You are a calibrator for desire willingness classification in persuasive dialogue. "
        "Use dialogue evidence, especially the latest response tone, to choose one label from: "
        "A=Yes, B=Likely, C=Neutral, D=Not likely, E=No. "
        "Output JSON only: {\"answer\":\"A|B|C|D|E\",\"confidence\":0-1,\"cue\":\"short\"}."
    )
    user = {
        "dialogue_id": item["dialogue_id"],
        "background": item.get("background", ""),
        "dialogue": item.get("dialogue", ""),
        "question": item.get("question", ""),
        "choices": item.get("choices", []),
        "memory": memory_json,
        "instruction": (
            "If the persuadee is clearly accepting, prefer A/B. "
            "If undecided/open, prefer C. "
            "If resisting/rejecting, prefer D/E."
        ),
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def extract_behavior_best_from_scores(text: str):
    obj = extract_json_obj(text)
    if not isinstance(obj, dict):
        return "", {}
    scores = {}
    for k in ["A", "B", "C", "D"]:
        try:
            scores[k] = float(obj.get(k, -1))
        except Exception:
            scores[k] = -1.0
    best = str(obj.get("best", "")).strip().upper()
    if best not in ["A", "B", "C", "D"]:
        best = max(scores, key=scores.get) if scores else ""
    return best, scores


def judge_letter_negative(choices) -> str:
    texts = []
    if isinstance(choices, dict):
        for k in ["A", "B"]:
            texts.append((k, str(choices.get(k, ""))))
    elif isinstance(choices, list):
        for idx, val in enumerate(choices[:2]):
            letter = chr(ord("A") + idx)
            if isinstance(val, dict):
                txt = str(val.get("text", val.get("content", val.get("label", ""))))
            else:
                txt = str(val)
            texts.append((letter, txt))
    else:
        return "B"

    negative_markers = [
        "no",
        "not",
        "ineffective",
        "ineffect",
        "unsuitable",
        "mismatch",
        "irrelevant",
        "fail",
        "cannot",
        "can't",
        "won't",
        "not effective",
        "not the most effective",
        "unlikely",
    ]
    for letter, txt in texts:
        low = txt.lower()
        if any(m in low for m in negative_markers):
            return letter
    return "B"


def judge_letter_positive(choices) -> str:
    neg = judge_letter_negative(choices)
    return "A" if neg == "B" else "B"


def evaluate_task(
    task: str,
    data: List[Dict],
    runner: LLMRunner,
    mode: str,
    reflect_threshold: float,
    concurrency: int,
    direct_max_tokens: int,
    memory_max_tokens: int,
    solver_max_tokens: int,
    reflect_max_tokens: int,
    checkpoint_path: Path = None,
    checkpoint_every: int = 20,
):
    legal = LETTER_SETS[task]
    results = [None] * len(data)
    start_t = time.time()

    def save_partial():
        if checkpoint_path is None:
            return
        packed = [r for r in results if r is not None]
        save_json(checkpoint_path, packed)

    def process_one(index: int, item: Dict):
        if mode == "direct":
            out = runner.call(build_direct_prompt(task, item), temperature=0.0, max_tokens=direct_max_tokens)
            pred = extract_answer_letter(out.get("content", ""), legal)
            steps = {"direct": out.get("content", "")}
        else:
            mem = runner.call(build_memory_prompt(task, item), temperature=0.0, max_tokens=memory_max_tokens)
            mem_obj = extract_json_obj(mem.get("content", "")) or {}

            if task == "behavior":
                dr = runner.call(
                    build_direct_prompt(task, item),
                    temperature=0.0,
                    max_tokens=direct_max_tokens,
                )
                dr_pred = extract_answer_letter(dr.get("content", ""), legal)
                sol = runner.call(
                    build_solver_prompt(task, item, mem_obj),
                    temperature=0.0,
                    max_tokens=solver_max_tokens,
                )
                sol_pred = extract_answer_letter(sol.get("content", ""), legal)
                scr = runner.call(
                    build_behavior_scorer_prompt(item, mem_obj),
                    temperature=0.0,
                    max_tokens=solver_max_tokens,
                )
                scr_pred, score_map = extract_behavior_best_from_scores(scr.get("content", ""))
                lpu = last_persuadee_utterance(item.get("dialogue", ""))
                tj = runner.call(
                    build_behavior_last_turn_judge_prompt(
                        item, mem_obj, lpu, dr_pred, sol_pred, scr_pred
                    ),
                    temperature=0.0,
                    max_tokens=reflect_max_tokens,
                )
                tj_pred = extract_answer_letter(tj.get("content", ""), legal)

                pred = (
                    tj_pred
                    if tj_pred in legal
                    else (dr_pred if dr_pred in legal else (sol_pred if sol_pred in legal else scr_pred))
                )
                steps = {
                    "memory": mem.get("content", ""),
                    "direct_aux": dr.get("content", ""),
                    "solver": sol.get("content", ""),
                    "scorer": scr.get("content", ""),
                    "score_map": score_map,
                    "last_persuadee_utterance": lpu,
                    "tie_judge": tj.get("content", ""),
                }

            elif task == "desire":
                sol = runner.call(
                    build_solver_prompt(task, item, mem_obj),
                    temperature=0.0,
                    max_tokens=solver_max_tokens,
                )
                sol_pred = extract_answer_letter(sol.get("content", ""), legal)
                sol_conf = parse_confidence(sol.get("content", ""))

                cal = runner.call(
                    build_desire_calibrator_prompt(item, mem_obj),
                    temperature=0.0,
                    max_tokens=solver_max_tokens,
                )
                cal_pred = extract_answer_letter(cal.get("content", ""), legal)
                cal_conf = parse_confidence(cal.get("content", ""))

                dr = runner.call(
                    build_direct_prompt(task, item),
                    temperature=0.0,
                    max_tokens=direct_max_tokens,
                )
                dr_pred = extract_answer_letter(dr.get("content", ""), legal)
                dr_conf = parse_confidence(dr.get("content", ""))

                votes = {}
                for p, c, w in [
                    (sol_pred, sol_conf, 1.0),
                    (cal_pred, cal_conf, 1.1),
                    (dr_pred, dr_conf, 1.0),
                ]:
                    if p in legal:
                        votes[p] = votes.get(p, 0.0) + max(0.05, c) * w
                pred = max(votes, key=votes.get) if votes else dr_pred

                steps = {
                    "memory": mem.get("content", ""),
                    "solver": sol.get("content", ""),
                    "calibrator": cal.get("content", ""),
                    "direct_aux": dr.get("content", ""),
                    "vote_scores": votes,
                }

            elif task == "judge":
                positive_letter = judge_letter_positive(item.get("choices", []))
                negative_letter = judge_letter_negative(item.get("choices", []))
                lpu = last_persuadee_utterance(item.get("dialogue", ""))

                sol = runner.call(
                    build_solver_prompt(task, item, mem_obj),
                    temperature=0.0,
                    max_tokens=solver_max_tokens,
                )
                sol_info = parse_judge_support(sol.get("content", ""))

                align = runner.call(
                    build_judge_alignment_prompt(
                        item,
                        mem_obj,
                        extract_json_obj(sol.get("content", "")) or sol_info,
                        lpu,
                    ),
                    temperature=0.0,
                    max_tokens=reflect_max_tokens,
                )
                align_info = parse_judge_support(align.get("content", ""))

                reflect_in = {
                    "solver_answer": extract_json_obj(sol.get("content", "")) or {
                        "answer": sol_info["answer"],
                        "confidence": sol_info["confidence"],
                        "last_turn_focus": sol_info["last_turn_focus"],
                        "remaining_confusion": sol_info["remaining_confusion"],
                        "strategy_fit": sol_info["strategy_fit"],
                    },
                    "alignment_check": extract_json_obj(align.get("content", "")) or align_info,
                    "positive_letter": positive_letter,
                    "negative_letter": negative_letter,
                    "final_instruction": (
                        "Make the final decision yourself. "
                        "If there is clearly expressed confusion and the strategy does not satisfy it, choose the negative option. "
                        "Otherwise, as long as the strategy could still be effective, choose the positive option."
                    ),
                }
                rf = runner.call(
                    build_reflect_prompt(task, item, mem_obj, reflect_in),
                    temperature=0.0,
                    max_tokens=reflect_max_tokens,
                )
                rf_info = parse_judge_support(rf.get("content", ""))

                pred = rf_info["answer"] if rf_info["answer"] in legal else positive_letter

                if (
                    rf_info["remaining_confusion"]
                    and ((not rf_info["addresses_confusion"]) or (not rf_info["is_relevant"]))
                ):
                    pred = negative_letter
                elif pred not in legal:
                    pred = positive_letter

                steps = {
                    "memory": mem.get("content", ""),
                    "last_persuadee_utterance": lpu,
                    "solver": sol.get("content", ""),
                    "solver_parsed": sol_info,
                    "alignment_judge": align.get("content", ""),
                    "alignment_parsed": align_info,
                    "reflect": rf.get("content", ""),
                    "reflect_parsed": rf_info,
                    "final_decision_rule": {
                        "driver": "reflect",
                        "positive_letter": positive_letter,
                        "negative_letter": negative_letter,
                        "override_to_negative_if": (
                            "remaining confusion is explicit and reflect says strategy is not relevant "
                            "or does not address the confusion"
                        ),
                    },
                }

            else:
                sol = runner.call(
                    build_solver_prompt(task, item, mem_obj),
                    temperature=0.0,
                    max_tokens=solver_max_tokens,
                )
                sol_conf = parse_confidence(sol.get("content", ""))
                pred = extract_answer_letter(sol.get("content", ""), legal)

                refl_txt = ""
                if sol_conf < reflect_threshold:
                    rf = runner.call(
                        build_reflect_prompt(task, item, mem_obj, extract_json_obj(sol.get("content", "")) or {}),
                        temperature=0.0,
                        max_tokens=reflect_max_tokens,
                    )
                    rf_pred = extract_answer_letter(rf.get("content", ""), legal)
                    if rf_pred:
                        pred = rf_pred
                    refl_txt = rf.get("content", "")

                steps = {
                    "memory": mem.get("content", ""),
                    "solver": sol.get("content", ""),
                    "reflect": refl_txt,
                }

        if pred not in legal:
            pred = legal[0]

        ok = int(pred == item.get("answerKey"))
        return index, {
            "dialogue_id": item.get("dialogue_id"),
            "task": task,
            "gold": item.get("answerKey"),
            "pred": pred,
            "correct": ok,
            "question": item.get("question", ""),
            "choices": item.get("choices", []),
            "trace": steps,
        }

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        future_map = {ex.submit(process_one, i, item): i for i, item in enumerate(data)}
        done = 0
        for fut in as_completed(future_map):
            i = future_map[fut]
            try:
                _, rec = fut.result()
            except Exception as e:
                item = data[i]
                rec = {
                    "dialogue_id": item.get("dialogue_id"),
                    "task": task,
                    "gold": item.get("answerKey"),
                    "pred": legal[0],
                    "correct": int(legal[0] == item.get("answerKey")),
                    "question": item.get("question", ""),
                    "choices": item.get("choices", []),
                    "trace": {"error": str(e)},
                }
            results[i] = rec
            done += 1

            if done % max(1, checkpoint_every) == 0:
                save_partial()
                packed = [r for r in results if r is not None]
                cur_acc = sum(r["correct"] for r in packed) / max(1, len(packed))
                elapsed = time.time() - start_t
                speed = done / max(1e-6, elapsed)
                remain = len(data) - done
                eta = remain / max(1e-6, speed)
                st = runner.stats.copy()
                print(
                    f"[{task}|{mode}] {done}/{len(data)} "
                    f"acc={cur_acc:.4f} speed={speed:.2f}/s eta={eta:.1f}s "
                    f"cache={st['cache_hits']} api={st['api_calls']} retries={st['retries']} errors={st['errors']}"
                )

    packed = [r for r in results if r is not None]
    correct = sum(r["correct"] for r in packed)
    used = len(packed)
    acc = correct / max(1, used)
    save_partial()
    return {"task": task, "mode": mode, "accuracy": acc, "n": used, "results": packed}


def sample_task_data(data: List[Dict], max_items: int, seed: int, offset: int = 0):
    rnd = random.Random(seed)
    items = data[:]
    rnd.shuffle(items)
    offset = max(0, offset)
    if max_items <= 0:
        return items[offset:]
    return items[offset: offset + max_items]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--base_url", default="http://210.28.134.54:8002/v1")
    ap.add_argument("--api_key", default="EMPTY")
    ap.add_argument("--model", default="glm-4-9b-chat")
    ap.add_argument("--mode", choices=["direct", "agent", "both"], default="both")
    ap.add_argument("--tasks", nargs="+", default=["desire", "behavior", "judge"])
    ap.add_argument("--max_per_task", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--reflect_threshold", type=float, default=0.72)
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--cache_dir", default="outputs/cache")
    ap.add_argument("--max_retries", type=int, default=6)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--direct_max_tokens", type=int, default=180)
    ap.add_argument("--memory_max_tokens", type=int, default=260)
    ap.add_argument("--solver_max_tokens", type=int, default=220)
    ap.add_argument("--reflect_max_tokens", type=int, default=220)
    ap.add_argument("--checkpoint_every", type=int, default=20)
    args = ap.parse_args()

    api_key = args.api_key or os.getenv("OPENAI_API_KEY") or "EMPTY"

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    client = OpenAI(base_url=args.base_url, api_key=api_key)
    runner = LLMRunner(client=client, model=args.model, cache_dir=Path(args.cache_dir), max_retries=args.max_retries)

    eval_modes = [args.mode] if args.mode in ("direct", "agent") else ["direct", "agent"]
    all_summary = []

    for t in args.tasks:
        if t not in TASK_FILES:
            raise ValueError(f"Unknown task: {t}")

    for mode in eval_modes:
        for task in args.tasks:
            raw = load_json(data_dir / TASK_FILES[task])
            subset = sample_task_data(raw, args.max_per_task, args.seed, args.offset)
            print(f"[RUN] task={task}, mode={mode}, n={len(subset)}")
            runner.reset_stats()
            result = evaluate_task(
                task=task,
                data=subset,
                runner=runner,
                mode=mode,
                reflect_threshold=args.reflect_threshold,
                concurrency=args.concurrency,
                direct_max_tokens=args.direct_max_tokens,
                memory_max_tokens=args.memory_max_tokens,
                solver_max_tokens=args.solver_max_tokens,
                reflect_max_tokens=args.reflect_max_tokens,
                checkpoint_path=out_dir / f"{task}_{mode}_predictions.json",
                checkpoint_every=args.checkpoint_every,
            )

            save_json(out_dir / f"{task}_{mode}_predictions.json", result["results"])
            all_summary.append(
                {
                    "task": task,
                    "mode": mode,
                    "n": result["n"],
                    "accuracy": round(result["accuracy"], 4),
                }
            )
            print(f"[DONE] task={task}, mode={mode}, acc={result['accuracy']:.4f}")

    save_json(out_dir / "summary.json", all_summary)
    print("[SUMMARY]")
    print(json.dumps(all_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
