import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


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


def extract_answer_letter(text: str, legal: List[str]):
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


def parse_conf(text: str) -> float:
    obj = extract_json_obj(text)
    if isinstance(obj, dict):
        try:
            v = float(obj.get("confidence", 0.0))
            return max(0.0, min(1.0, v))
        except Exception:
            return 0.0
    return 0.0


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def classification_report_df(gold: List[str], pred: List[str], labels: List[str], label_name: Dict[str, str]):
    rows = []
    g = np.array(gold)
    p = np.array(pred)
    for lb in labels:
        tp = int(np.sum((g == lb) & (p == lb)))
        fp = int(np.sum((g != lb) & (p == lb)))
        fn = int(np.sum((g == lb) & (p != lb)))
        support = int(np.sum(g == lb))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / support if support else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        rows.append(
            {
                "label": lb,
                "label_name": label_name.get(lb, lb),
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "support": support,
            }
        )
    m_prec = float(np.mean([x["precision"] for x in rows])) if rows else 0.0
    m_rec = float(np.mean([x["recall"] for x in rows])) if rows else 0.0
    m_f1 = float(np.mean([x["f1"] for x in rows])) if rows else 0.0
    rows.append(
        {
            "label": "macro",
            "label_name": "macro",
            "precision": m_prec,
            "recall": m_rec,
            "f1": m_f1,
            "support": len(gold),
        }
    )
    return pd.DataFrame(rows)


def confusion_df(gold: List[str], pred: List[str], labels: List[str]):
    cm = pd.DataFrame(0, index=labels, columns=labels)
    for g, p in zip(gold, pred):
        if g in labels and p in labels:
            cm.loc[g, p] += 1
    return cm


def plot_bar(values: Dict[str, float], title: str, ylabel: str, path: Path, ylim=(0, 1.0)):
    ensure_dir(path.parent)
    keys = list(values.keys())
    vals = [values[k] for k in keys]
    fig = plt.figure(figsize=(6, 4))
    plt.bar(keys, vals)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.ylim(*ylim)
    for i, v in enumerate(vals):
        plt.text(i, v + 0.01 * (ylim[1] - ylim[0]), f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close(fig)


def plot_cm(cm: pd.DataFrame, title: str, path: Path):
    ensure_dir(path.parent)
    arr = cm.values
    fig = plt.figure(figsize=(5.2, 4.8))
    plt.imshow(arr, cmap="Blues")
    plt.title(title)
    plt.xticks(range(len(cm.columns)), cm.columns)
    plt.yticks(range(len(cm.index)), cm.index)
    plt.xlabel("Pred")
    plt.ylabel("Gold")
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            plt.text(j, i, str(int(arr[i, j])), ha="center", va="center", fontsize=8)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direct", default="charts/behavior/behavior_direct_predictions.json")
    ap.add_argument("--agent", default="charts/behavior/behavior_agent_predictions.json")
    ap.add_argument("--out_dir", default="charts/behavior_analysis_outputs")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    tab_dir = out_dir / "tables"
    case_dir = out_dir / "cases"
    for p in [out_dir, fig_dir, tab_dir, case_dir]:
        ensure_dir(p)

    direct = load_json(Path(args.direct))
    agent = load_json(Path(args.agent))

    d_map = {str(x.get("dialogue_id")): x for x in direct}
    a_map = {str(x.get("dialogue_id")): x for x in agent}
    ids = sorted(set(d_map.keys()) & set(a_map.keys()))

    rows = []
    for did in ids:
        d = d_map[did]
        a = a_map[did]
        gold = str(d.get("gold", "")).strip().upper()
        d_pred = str(d.get("pred", "")).strip().upper()
        a_pred = str(a.get("pred", "")).strip().upper()
        d_ok = int(d_pred == gold)
        a_ok = int(a_pred == gold)

        tr = a.get("trace", {}) or {}
        sp = tr.get("solver_pack", {}) or {}
        legal = ["A", "B", "C", "D", "E"]
        comp_direct = extract_answer_letter(sp.get("direct", ""), legal)
        comp_solver = extract_answer_letter(sp.get("solver", ""), legal)
        comp_tie = extract_answer_letter(sp.get("tie_judge", ""), legal)
        comp_route = str(sp.get("route", tr.get("route", ""))).strip()
        comp_conf_d = float((sp.get("conf", {}) or {}).get("direct", parse_conf(sp.get("direct", ""))))
        comp_conf_s = float((sp.get("conf", {}) or {}).get("solver", parse_conf(sp.get("solver", ""))))
        score_map = sp.get("score_map", {}) if isinstance(sp.get("score_map", {}), dict) else {}
        scorer_best = ""
        if score_map:
            try:
                scorer_best = max(score_map.items(), key=lambda kv: float(kv[1]))[0]
            except Exception:
                scorer_best = ""

        rows.append(
            {
                "dialogue_id": did,
                "gold": gold,
                "direct_pred": d_pred,
                "agent_pred": a_pred,
                "direct_ok": d_ok,
                "agent_ok": a_ok,
                "transition": (
                    "both_correct"
                    if d_ok and a_ok
                    else "agent_only_correct"
                    if (not d_ok and a_ok)
                    else "direct_only_correct"
                    if (d_ok and not a_ok)
                    else "both_wrong"
                ),
                "route": str(tr.get("route", "")),
                "router_raw": str(tr.get("router", "")),
                "memory_raw": str(tr.get("memory", "")),
                "comp_direct_pred": comp_direct,
                "comp_solver_pred": comp_solver,
                "comp_tie_pred": comp_tie,
                "comp_scorer_best": scorer_best,
                "comp_route": comp_route,
                "comp_conf_direct": comp_conf_d,
                "comp_conf_solver": comp_conf_s,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(tab_dir / "direct_agent_merged.csv", index=False, encoding="utf-8-sig")

    labels = sorted([x for x in set(df["gold"].tolist() + df["direct_pred"].tolist() + df["agent_pred"].tolist()) if x])
    label_name = {
        "A": "Ask preference/feedback",
        "B": "Respond to seeker",
        "C": "Recommend/inquire",
        "D": "Explain reasoning",
        "E": "Greeting/chit-chat",
    }

    # Overall
    n = len(df)
    d_acc = float(df["direct_ok"].mean()) if n else 0.0
    a_acc = float(df["agent_ok"].mean()) if n else 0.0
    delta = a_acc - d_acc

    # Per-gold accuracy
    per_rows = []
    for lb in labels:
        sub = df[df["gold"] == lb]
        if len(sub) == 0:
            continue
        per_rows.append(
            {
                "gold": lb,
                "gold_name": label_name.get(lb, lb),
                "count": int(len(sub)),
                "accuracy_direct": float(sub["direct_ok"].mean()),
                "accuracy_agent": float(sub["agent_ok"].mean()),
                "delta": float(sub["agent_ok"].mean() - sub["direct_ok"].mean()),
            }
        )
    per_gold = pd.DataFrame(per_rows).sort_values("gold")
    per_gold.to_csv(tab_dir / "per_gold_accuracy.csv", index=False, encoding="utf-8-sig")

    # Reports and confusion
    d_rep = classification_report_df(df["gold"].tolist(), df["direct_pred"].tolist(), labels, label_name)
    a_rep = classification_report_df(df["gold"].tolist(), df["agent_pred"].tolist(), labels, label_name)
    d_rep.to_csv(tab_dir / "direct_classification_report.csv", index=False, encoding="utf-8-sig")
    a_rep.to_csv(tab_dir / "agent_classification_report.csv", index=False, encoding="utf-8-sig")

    cm_d = confusion_df(df["gold"].tolist(), df["direct_pred"].tolist(), labels)
    cm_a = confusion_df(df["gold"].tolist(), df["agent_pred"].tolist(), labels)
    cm_d.to_csv(tab_dir / "confusion_direct.csv", encoding="utf-8-sig")
    cm_a.to_csv(tab_dir / "confusion_agent.csv", encoding="utf-8-sig")

    # transitions
    trans = df["transition"].value_counts().rename_axis("transition").reset_index(name="count")
    trans.to_csv(tab_dir / "transition_counts.csv", index=False, encoding="utf-8-sig")

    # route
    route_counts = df["route"].fillna("").replace("", "NA").value_counts().rename_axis("route").reset_index(name="count")
    route_counts.to_csv(tab_dir / "route_counts.csv", index=False, encoding="utf-8-sig")

    # Component accuracy on same gold
    comp_rows = []
    for col, name in [
        ("comp_direct_pred", "direct_component"),
        ("comp_solver_pred", "solver_component"),
        ("comp_scorer_best", "scorer_component"),
        ("comp_tie_pred", "tie_judge_component"),
        ("agent_pred", "final_agent"),
    ]:
        sub = df[df[col].isin(labels)]
        acc = float((sub[col] == sub["gold"]).mean()) if len(sub) else 0.0
        comp_rows.append({"component": name, "coverage": float(len(sub) / max(1, len(df))), "accuracy": acc})
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(tab_dir / "agent_component_accuracy.csv", index=False, encoding="utf-8-sig")

    # cases
    for c in ["both_correct", "agent_only_correct", "direct_only_correct", "both_wrong"]:
        df[df["transition"] == c].to_csv(case_dir / f"{c}.csv", index=False, encoding="utf-8-sig")

    # Summary json
    summary = {
        "n_common": n,
        "direct_accuracy": d_acc,
        "agent_accuracy": a_acc,
        "delta_accuracy": delta,
        "macro_f1_direct": float(d_rep[d_rep["label"] == "macro"]["f1"].iloc[0]),
        "macro_f1_agent": float(a_rep[a_rep["label"] == "macro"]["f1"].iloc[0]),
    }
    save_json(out_dir / "summary.json", summary)

    # Figures
    plot_bar(
        {"Direct": d_acc, "Agent": a_acc},
        "Behavior Overall Accuracy",
        "Accuracy",
        fig_dir / "overall_accuracy.png",
        ylim=(0, 1.0),
    )

    # per-gold acc
    fig = plt.figure(figsize=(7.2, 4.2))
    x = np.arange(len(per_gold))
    w = 0.36
    plt.bar(x - w / 2, per_gold["accuracy_direct"], width=w, label="Direct")
    plt.bar(x + w / 2, per_gold["accuracy_agent"], width=w, label="Agent")
    plt.xticks(x, per_gold["gold"])
    plt.ylim(0, 1)
    plt.ylabel("Accuracy")
    plt.title("Per-gold Accuracy (Behavior)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "per_gold_accuracy.png", dpi=180)
    plt.close(fig)

    fig = plt.figure(figsize=(7.2, 4.2))
    plt.bar(per_gold["gold"], per_gold["delta"])
    plt.axhline(0, color="black", linewidth=1)
    plt.ylabel("Delta (Agent - Direct)")
    plt.title("Per-gold Accuracy Delta (Behavior)")
    plt.tight_layout()
    plt.savefig(fig_dir / "per_gold_delta.png", dpi=180)
    plt.close(fig)

    # label distribution
    ld = df["gold"].value_counts().reindex(labels).fillna(0)
    fig = plt.figure(figsize=(6.4, 4))
    plt.bar(ld.index, ld.values)
    plt.title("Gold Label Distribution (Behavior)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(fig_dir / "label_distribution.png", dpi=180)
    plt.close(fig)
    pd.DataFrame({"label": ld.index, "count": ld.values}).to_csv(
        tab_dir / "label_distribution.csv", index=False, encoding="utf-8-sig"
    )

    # confusion matrices
    plot_cm(cm_d, "Confusion Matrix - Direct", fig_dir / "confusion_direct.png")
    plot_cm(cm_a, "Confusion Matrix - Agent", fig_dir / "confusion_agent.png")

    # transitions
    fig = plt.figure(figsize=(7, 4))
    plt.bar(trans["transition"], trans["count"])
    plt.title("Error Transition Counts")
    plt.ylabel("Count")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(fig_dir / "transition_counts.png", dpi=180)
    plt.close(fig)

    # route dist
    fig = plt.figure(figsize=(6.4, 4))
    plt.bar(route_counts["route"], route_counts["count"])
    plt.title("Route Distribution (Agent)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(fig_dir / "route_distribution.png", dpi=180)
    plt.close(fig)

    # component accuracy
    fig = plt.figure(figsize=(7.4, 4.2))
    plt.bar(comp_df["component"], comp_df["accuracy"])
    plt.ylim(0, 1)
    plt.ylabel("Accuracy")
    plt.title("Agent Component Accuracy (same sample set)")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(fig_dir / "agent_component_accuracy.png", dpi=180)
    plt.close(fig)

    # confidence hist
    fig = plt.figure(figsize=(7, 4))
    plt.hist(df["comp_conf_direct"], bins=20, alpha=0.7, label="direct_conf")
    plt.hist(df["comp_conf_solver"], bins=20, alpha=0.7, label="solver_conf")
    plt.legend()
    plt.title("Direct/Solver Confidence Distribution")
    plt.tight_layout()
    plt.savefig(fig_dir / "direct_solver_conf_hist.png", dpi=180)
    plt.close(fig)

    print("[DONE] Behavior analysis generated.")
    print(f"Output dir: {out_dir}")


if __name__ == "__main__":
    main()
