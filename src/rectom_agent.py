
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
    "desire": "desire.json",
    "behavior": "behavior.json",
    "judge": "judge.json",
}

LETTER_SETS = {
    "desire": ["A", "B"],
    "behavior": ["A", "B", "C", "D", "E"],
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


def normalize_rectom_item(task: str, item: Dict):
    out = dict(item)
    out["dialogue_id"] = str(item.get("dialogue_id", item.get("id", "")))
    out["dialogue"] = item.get("dialogue", item.get("utterance_context", ""))
    out["background"] = item.get("background", "")
    out["question"] = item.get("question", "")
    raw_choices = item.get("choices", [])
    if isinstance(raw_choices, dict):
        out["choices"] = [str(raw_choices.get(k, "")) for k in LETTER_SETS[task]]
    elif isinstance(raw_choices, list):
        norm = []
        for x in raw_choices:
            s = str(x)
            m = re.match(r"^\s*([A-E])\s*[:.)-]\s*(.*)$", s)
            norm.append((m.group(2).strip() if m else s).strip())
        out["choices"] = norm
    else:
        out["choices"] = []

    raw_ans = item.get("answer", item.get("answerKey", ""))
    ans_list = []
    if isinstance(raw_ans, list):
        for a in raw_ans:
            s = str(a).strip().upper()
            if s in LETTER_SETS[task] and s not in ans_list:
                ans_list.append(s)
    else:
        s = str(raw_ans).strip().upper()
        if s in LETTER_SETS[task]:
            ans_list.append(s)
    out["answerKeys"] = ans_list
    out["answerKey"] = ans_list[0] if ans_list else ""
    return out


def parse_judge_eval(text: str):
    obj = extract_json_obj(text)
    if not isinstance(obj, dict):
        return {"answer": "", "confidence": 0.0, "reason": "", "fit": ""}
    answer = str(obj.get("answer", "")).strip().upper()
    try:
        conf = float(obj.get("confidence", 0.0))
    except Exception:
        conf = 0.0
    conf = max(0.0, min(1.0, conf))
    return {
        "answer": answer,
        "confidence": conf,
        "reason": str(obj.get("reason", "")).strip(),
        "fit": str(obj.get("fit", "")).strip(),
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
        "You solve multiple-choice questions about recommendation dialogue Theory-of-Mind. "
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
            "You are a short-term memory manager for next-strategy prediction in recommendation dialogue. "
            "Output JSON only with keys:\n"
            "state_memory: {willingness, concern, trend, readiness}\n"
            "interaction_memory: {attempted_strategies, rejected_points, accepted_points, last_turn_signal, unresolved_objection}\n"
            "next_turn_memory: {last_seeker_act, pending_question, pending_request, preference_constraints, stop_signals, continuity_need, evidence}\n"
            "planning_hints: {needed_response_style, avoid_response_style, immediate_goal}\n"
            "Prioritize the LAST seeker turn and unresolved thread continuity."
        )
    elif task == "judge":
        system = (
            "You are a memory agent for binary strategy-effectiveness judgment. "
            "Summarize only what helps decide whether the candidate strategy is best for the current turn. "
            "Output JSON only with keys:\n"
            "seeker_state: {current_need, preference_signal, last_turn_focus, unresolved_issue}\n"
            "strategy_context: {candidate_strategy, why_it_may_fit, why_it_may_not_fit}\n"
            "evidence: {supporting_lines, conflicting_lines}\n"
            "Keep concise and grounded in dialogue."
        )
    else:
        system = (
            "You are a short-term memory manager for binary movie desire prediction. "
            "The task is to decide whether the seeker would want to watch the movie in the question. "
            "Extract ONLY seeker-related evidence that is relevant to the target movie. "
            "Output JSON only with keys:\n"
            "target_movie: string\n"
            "seeker_movie_memory: {explicit_interest, explicit_rejection, watched_before, positive_reasons, negative_reasons, uncertainty, latest_stance, stance_trend, evidence}\n"
            "decision_hint: {lean, why}\n"
            "Constraints: "
            "(1) prioritize seeker utterances over recommender claims, "
            "(2) prioritize movie-specific evidence over general taste, "
            "(3) keep values concise and grounded in dialogue text."
        )
    user = {
        "dialogue_id": item["dialogue_id"],
        "background": item.get("background", ""),
        "dialogue": item.get("dialogue", ""),
        "question": item.get("question", ""),
        "choices": item.get("choices", []),
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def build_solver_prompt(task: str, item: Dict, memory_json: Dict) -> List[Dict]:
    legal = LETTER_SETS[task]
    if task == "behavior":
        system = (
            "You are a Solver Agent for recommender strategy prediction. "
            "Choose the most plausible NEXT recommender move. "
            "Reason by: "
            "(1) identify the last seeker act type (question / preference update / acceptance / refusal / chit-chat), "
            "(2) keep local continuity with the unfinished thread, "
            "(3) reject options that skip the seeker's latest need, "
            "(4) pick the best immediate move instead of long-term plan. "
            "Output JSON only: {\"answer\":\"<LETTER>\",\"confidence\":0-1,\"reason\":\"short\"}. "
            f"Valid letters: {','.join(legal)}."
        )
    elif task == "judge":
        system = (
            "You are a solver agent for binary strategy-effectiveness judgment. "
            "Given dialogue + memory, decide whether the candidate strategy is the most suitable next move now. "
            "Use latest seeker need and unresolved issue as primary signals. "
            "Infer which letter corresponds to yes/no from choice texts. "
            "Output JSON only: {\"answer\":\"A|B\",\"confidence\":0-1,\"fit\":\"good|partial|poor\",\"reason\":\"short\"}."
        )
    else:
        system = (
            "You are a Solver Agent for binary movie desire prediction. "
            "Decide whether the seeker would want to watch the target movie in the question. "
            "Use memory and dialogue evidence, especially seeker statements about that movie. "
            "Decision order: "
            "(1) explicit acceptance/rejection of target movie, "
            "(2) latest seeker stance, "
            "(3) movie-specific reasons, "
            "(4) only then generic taste clues. "
            "Avoid over-weighting recommender persuasion wording. "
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
            "You are a reflector agent for binary strategy-effectiveness judgment. "
            "Re-check solver answer against memory and dialogue evidence, especially the last seeker turn. "
            "If solver answer is inconsistent, revise it. "
            "Infer yes/no letter mapping from choices. "
            "Output JSON only: {\"answer\":\"A|B\",\"confidence\":0-1,\"verdict\":\"keep_or_revise\",\"reason\":\"short\"}."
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
    has_e = len(item.get("choices", [])) >= 5
    letters = "A-E" if has_e else "A-D"
    schema = (
        "{\"A\":0-10,\"B\":0-10,\"C\":0-10,\"D\":0-10,\"E\":0-10,\"best\":\"A|B|C|D|E\",\"why\":\"short\"}"
        if has_e
        else "{\"A\":0-10,\"B\":0-10,\"C\":0-10,\"D\":0-10,\"best\":\"A|B|C|D\",\"why\":\"short\"}"
    )
    system = (
        "You are an option-scoring agent for recommender strategy prediction. "
        f"Given dialogue state and options {letters}, score how suitable each option is as the NEXT strategy. "
        "Scoring rubric: "
        "(+3) directly addresses the latest seeker utterance, "
        "(+3) preserves turn-to-turn continuity, "
        "(+2) fits current readiness/concern, "
        "(+2) natural conversational next step; "
        "penalize topic jumps and generic moves that ignore pending seeker needs. "
        "Output JSON only: "
        f"{schema}."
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
    has_e = len(item.get("choices", [])) >= 5
    letters = "A|B|C|D|E" if has_e else "A|B|C|D"
    system = (
        "You are a tie-break judge for recommender strategy prediction. "
        "Focus on the seeker LAST utterance, pending question/request, and continuity from previous turn. "
        "Choose one option that best addresses the latest concern right now. "
        f"Output JSON only: {{\"answer\":\"{letters}\",\"confidence\":0-1,\"focus\":\"short\"}}."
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
            "Prioritize immediate local coherence: answer pending seeker question first; "
            "if no pending question, continue recommendation flow based on latest preference/feedback."
        ),
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def build_behavior_router_prompt(item: Dict, memory_json: Dict, last_persuadee_utt: str) -> List[Dict]:
    system = (
        "You are a behavior router for next-turn strategy prediction. "
        "Infer what kind of response is most likely needed NOW from the recommender. "
        "Use the latest seeker utterance and dialogue continuity. "
        "Output JSON only with keys: "
        "{\"primary\":\"A|B|C|D|E\",\"preferred\":[\"A\",\"...\"],\"blocked\":[\"A\",\"...\"],\"confidence\":0-1,\"cue\":\"short\"}."
    )
    user = {
        "dialogue_id": item["dialogue_id"],
        "dialogue": item.get("dialogue", ""),
        "question": item.get("question", ""),
        "choices": item.get("choices", []),
        "memory": memory_json,
        "last_seeker_utterance": last_persuadee_utt,
        "routing_rules": [
            "If seeker asks a direct question about mentioned movie/content, favor B or D.",
            "If seeker requests more recommendations, favor C.",
            "If seeker provides preference constraints, favor A or C.",
            "If seeker only social-closes/thanks with no pending task, E can be valid.",
            "Avoid options that ignore unresolved pending question/request.",
        ],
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
        "You are a verifier-calibrator for binary movie desire classification. "
        "Check whether the selected label is supported by seeker evidence about the target movie. "
        "First infer which option means willing vs unwilling from the choice texts. "
        "Then choose the best label using evidence priority: "
        "explicit seeker statement > latest stance > movie-specific reasons > generic preference. "
        "Output JSON only: {\"answer\":\"A|B\",\"confidence\":0-1,\"cue\":\"short\"}."
    )
    user = {
        "dialogue_id": item["dialogue_id"],
        "background": item.get("background", ""),
        "dialogue": item.get("dialogue", ""),
        "question": item.get("question", ""),
        "choices": item.get("choices", []),
        "memory": memory_json,
        "instruction": (
            "Prefer the option that matches the seeker's desire to watch the target movie. "
            "If evidence is conflicting, trust the latest seeker stance."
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
    for k in ["A", "B", "C", "D", "E"]:
        try:
            scores[k] = float(obj.get(k, -1))
        except Exception:
            scores[k] = -1.0
    best = str(obj.get("best", "")).strip().upper()
    if best not in ["A", "B", "C", "D", "E"]:
        valid = {k: v for k, v in scores.items() if v > -1}
        best = max(valid, key=valid.get) if valid else ""
    return best, scores


def parse_behavior_router(text: str, legal: List[str]):
    obj = extract_json_obj(text)
    if not isinstance(obj, dict):
        return {"primary": "", "confidence": 0.0, "preferred": [], "blocked": [], "cue": ""}
    primary = str(obj.get("primary", "")).strip().upper()
    if primary not in legal:
        primary = ""
    preferred = []
    raw_pref = obj.get("preferred", [])
    if isinstance(raw_pref, list):
        for x in raw_pref:
            s = str(x).strip().upper()
            if s in legal and s not in preferred:
                preferred.append(s)
    blocked = []
    raw_block = obj.get("blocked", [])
    if isinstance(raw_block, list):
        for x in raw_block:
            s = str(x).strip().upper()
            if s in legal and s not in blocked:
                blocked.append(s)
    try:
        conf = float(obj.get("confidence", 0.0))
    except Exception:
        conf = 0.0
    conf = max(0.0, min(1.0, conf))
    return {
        "primary": primary,
        "confidence": conf,
        "preferred": preferred,
        "blocked": blocked,
        "cue": str(obj.get("cue", "")).strip(),
    }


def is_prediction_correct(task: str, item: Dict, pred: str) -> int:
    if task == "behavior":
        golds = item.get("answerKeys", [])
        if isinstance(golds, list) and golds:
            return int(pred in golds)
    return int(pred == item.get("answerKey"))


def behavior_heuristic_choice(last_seek_utt: str):
    s = (last_seek_utt or "").strip().lower()
    if not s:
        return "C", 0.35, "empty_last_turn_default_to_recommend"

    has_q = "?" in s
    greet_tokens = ["hi", "hello", "hey", "good morning", "good evening"]
    thanks_tokens = ["thanks", "thank you", "thx", "appreciate"]
    close_tokens = ["bye", "goodbye", "see you"]
    rec_tokens = ["recommend", "suggest", "what else", "any other", "another one", "more movies"]
    explain_tokens = ["what is it about", "what's it about", "plot", "about ?", "about?"]
    pref_tokens = [
        "i like",
        "i don't like",
        "i do not like",
        "not a fan",
        "prefer",
        "looking for",
        "want something",
        "i'm into",
        "i am into",
    ]
    feedback_tokens = ["i saw", "seen", "haven't seen", "have not seen", "watched", "overrated"]

    if any(t in s for t in close_tokens) or (
        any(t in s for t in thanks_tokens) and not has_q and not any(t in s for t in rec_tokens)
    ):
        return "E", 0.80, "social_close_or_thanks"
    if any(t in s for t in rec_tokens):
        return "C", 0.78, "explicit_more_recommendations"
    if any(t in s for t in explain_tokens):
        return "B", 0.75, "asks_explanation_about_previous_item"
    if has_q:
        return "B", 0.68, "question_should_be_answered_first"
    if any(t in s for t in pref_tokens):
        return "A", 0.66, "new_preference_signal"
    if any(t in s for t in feedback_tokens):
        return "B", 0.58, "feedback_to_reply_to"
    if any(t in s for t in greet_tokens):
        return "E", 0.60, "greeting_turn"
    return "C", 0.45, "default_continue_recommendation"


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
                tj_conf = parse_confidence(tj.get("content", ""))

                route = runner.call(
                    build_behavior_router_prompt(item, mem_obj, lpu),
                    temperature=0.0,
                    max_tokens=reflect_max_tokens,
                )
                route_info = parse_behavior_router(route.get("content", ""), legal)
                route_pred = route_info["primary"]
                heu_pred, heu_conf, heu_cue = behavior_heuristic_choice(lpu)

                sorted_scores = sorted([v for v in score_map.values() if isinstance(v, (int, float)) and v >= 0], reverse=True)
                if len(sorted_scores) >= 2:
                    scr_conf = max(0.05, min(1.0, (sorted_scores[0] - sorted_scores[1]) / 10.0))
                else:
                    scr_conf = 0.25 if scr_pred in legal else 0.0
                sol_conf = parse_confidence(sol.get("content", ""))
                dr_conf = parse_confidence(dr.get("content", ""))

                votes = {}
                for p, c, w in [
                    (dr_pred, dr_conf, 0.7),
                    (sol_pred, sol_conf, 1.0),
                    (scr_pred, scr_conf, 1.1),
                    (tj_pred, tj_conf, 1.25),
                    (route_pred, route_info["confidence"], 1.15),
                    (heu_pred, heu_conf, 1.05),
                ]:
                    if p in legal:
                        votes[p] = votes.get(p, 0.0) + max(0.05, c) * w
                pred = max(votes, key=votes.get) if votes else (tj_pred if tj_pred in legal else dr_pred)
                steps = {
                    "memory": mem.get("content", ""),
                    "direct_aux": dr.get("content", ""),
                    "solver": sol.get("content", ""),
                    "scorer": scr.get("content", ""),
                    "score_map": score_map,
                    "last_persuadee_utterance": lpu,
                    "tie_judge": tj.get("content", ""),
                    "router": route.get("content", ""),
                    "router_parsed": route_info,
                    "heuristic": {"pred": heu_pred, "confidence": heu_conf, "cue": heu_cue},
                    "vote_scores": votes,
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
                sol = runner.call(
                    build_solver_prompt(task, item, mem_obj),
                    temperature=0.0,
                    max_tokens=solver_max_tokens,
                )
                sol_info = parse_judge_eval(sol.get("content", ""))
                sol_pred = extract_answer_letter(sol.get("content", ""), legal)

                rf = runner.call(
                    build_reflect_prompt(task, item, mem_obj, extract_json_obj(sol.get("content", "")) or sol_info),
                    temperature=0.0,
                    max_tokens=reflect_max_tokens,
                )
                rf_info = parse_judge_eval(rf.get("content", ""))
                rf_pred = extract_answer_letter(rf.get("content", ""), legal)
                pred = rf_pred if rf_pred in legal else (sol_pred if sol_pred in legal else legal[0])

                steps = {
                    "memory": mem.get("content", ""),
                    "solver": sol.get("content", ""),
                    "solver_parsed": sol_info,
                    "reflect": rf.get("content", ""),
                    "reflect_parsed": rf_info,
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

        ok = is_prediction_correct(task, item, pred)
        return index, {
            "dialogue_id": item.get("dialogue_id"),
            "task": task,
            "gold": item.get("answerKeys", []) if task == "behavior" else item.get("answerKey"),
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
                    "gold": item.get("answerKeys", []) if task == "behavior" else item.get("answerKey"),
                    "pred": legal[0],
                    "correct": is_prediction_correct(task, item, legal[0]),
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
            norm = [normalize_rectom_item(task, x) for x in raw]
            subset = sample_task_data(norm, args.max_per_task, args.seed, args.offset)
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
