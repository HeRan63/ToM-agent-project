import json
import re
import os
import math
import argparse
from pathlib import Path
from collections import Counter, defaultdict

import pandas as pd
import matplotlib.pyplot as plt


LABELS = ["A", "B", "C", "D", "E"]
LABEL_NAMES = {
    "A": "Yes",
    "B": "Likely",
    "C": "Neutral",
    "D": "Not likely",
    "E": "No",
}
LABEL_TO_INT = {k: i for i, k in enumerate(LABELS)}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def strip_code_fence(text):
    if not isinstance(text, str):
        return text
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def safe_json_loads(text):
    if not isinstance(text, str):
        return None
    text = strip_code_fence(text)
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None


def extract_agent_trace_fields(row):
    trace = row.get("trace", {}) or {}

    memory_obj = safe_json_loads(trace.get("memory", ""))
    router_obj = safe_json_loads(trace.get("router", ""))

    solver_pack = trace.get("solver_pack", {}) or {}
    solver_obj = safe_json_loads(solver_pack.get("solver", ""))
    calibrator_obj = safe_json_loads(solver_pack.get("calibrator", ""))

    out = {
        "route": trace.get("route", None),
        "router_route": None,
        "router_difficulty": None,
        "router_risk": None,
        "router_note": None,
        "solver_answer": None,
        "solver_confidence": None,
        "solver_reason": None,
        "calibrator_answer": None,
        "calibrator_confidence": None,
        "calibrator_cue": None,
        "direct_used": solver_pack.get("direct_used", None),
        "direct_conf": solver_pack.get("direct_conf", None),
        "vote_scores": solver_pack.get("vote_scores", None),
        "state_willingness": None,
        "state_concern": None,
        "state_trend": None,
        "state_readiness": None,
        "last_turn_signal": None,
        "unresolved_objection": None,
        "planning_focus": None,
        "planning_evidence": None,
    }

    if isinstance(router_obj, dict):
        out["router_route"] = router_obj.get("route")
        out["router_difficulty"] = router_obj.get("difficulty")
        out["router_risk"] = router_obj.get("risk")
        out["router_note"] = router_obj.get("note")

    if isinstance(solver_obj, dict):
        out["solver_answer"] = solver_obj.get("answer")
        out["solver_confidence"] = solver_obj.get("confidence")
        out["solver_reason"] = solver_obj.get("reason")

    if isinstance(calibrator_obj, dict):
        out["calibrator_answer"] = calibrator_obj.get("answer")
        out["calibrator_confidence"] = calibrator_obj.get("confidence")
        out["calibrator_cue"] = calibrator_obj.get("cue")

    if isinstance(memory_obj, dict):
        state_memory = memory_obj.get("state_memory", {}) or {}
        interaction_memory = memory_obj.get("interaction_memory", {}) or {}
        planning_hints = memory_obj.get("planning_hints", {}) or {}

        out["state_willingness"] = state_memory.get("willingness")
        out["state_concern"] = state_memory.get("concern")
        out["state_trend"] = state_memory.get("trend")
        out["state_readiness"] = state_memory.get("readiness")
        out["last_turn_signal"] = interaction_memory.get("last_turn_signal")
        out["unresolved_objection"] = interaction_memory.get("unresolved_objection")
        out["planning_focus"] = planning_hints.get("focus")
        out["planning_evidence"] = planning_hints.get("evidence")

    return out


def build_dataframe(data, mode):
    rows = []
    for item in data:
        row = {
            "dialogue_id": item.get("dialogue_id"),
            "task": item.get("task"),
            "gold": item.get("gold"),
            "pred": item.get("pred"),
            "correct": int(item.get("correct", 0)),
            "question": item.get("question"),
            "choices": item.get("choices"),
            "mode": mode,
        }
        if mode == "agent":
            row.update(extract_agent_trace_fields(item))
        else:
            trace = item.get("trace", {}) or {}
            direct_obj = safe_json_loads(trace.get("direct", ""))
            row.update({
                "route": None,
                "router_route": None,
                "router_difficulty": None,
                "router_risk": None,
                "router_note": None,
                "solver_answer": None,
                "solver_confidence": None,
                "solver_reason": None,
                "calibrator_answer": None,
                "calibrator_confidence": None,
                "calibrator_cue": None,
                "direct_used": None,
                "direct_conf": direct_obj.get("confidence") if isinstance(direct_obj, dict) else None,
                "vote_scores": None,
                "state_willingness": None,
                "state_concern": None,
                "state_trend": None,
                "state_readiness": None,
                "last_turn_signal": None,
                "unresolved_objection": None,
                "planning_focus": None,
                "planning_evidence": None,
            })
        rows.append(row)
    return pd.DataFrame(rows)


def accuracy(df):
    return float(df["correct"].mean()) if len(df) else 0.0


def per_gold_accuracy(df):
    result = []
    for lab in LABELS:
        sub = df[df["gold"] == lab]
        result.append({
            "gold": lab,
            "gold_name": LABEL_NAMES[lab],
            "count": len(sub),
            "accuracy": float(sub["correct"].mean()) if len(sub) else None,
        })
    return pd.DataFrame(result)


def confusion_matrix_df(df):
    mat = pd.DataFrame(0, index=LABELS, columns=LABELS)
    for _, r in df.iterrows():
        g, p = r["gold"], r["pred"]
        if g in LABELS and p in LABELS:
            mat.loc[g, p] += 1
    return mat


def classification_report_like(df):
    rows = []
    for lab in LABELS:
        tp = ((df["gold"] == lab) & (df["pred"] == lab)).sum()
        fp = ((df["gold"] != lab) & (df["pred"] == lab)).sum()
        fn = ((df["gold"] == lab) & (df["pred"] != lab)).sum()

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

        rows.append({
            "label": lab,
            "label_name": LABEL_NAMES[lab],
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int((df["gold"] == lab).sum()),
        })
    rep = pd.DataFrame(rows)
    macro = {
        "label": "macro",
        "label_name": "macro",
        "precision": rep["precision"].mean(),
        "recall": rep["recall"].mean(),
        "f1": rep["f1"].mean(),
        "support": rep["support"].sum(),
    }
    rep = pd.concat([rep, pd.DataFrame([macro])], ignore_index=True)
    return rep


def ordinal_distance(df):
    distances = []
    signed = []
    for _, r in df.iterrows():
        g, p = r["gold"], r["pred"]
        if g in LABEL_TO_INT and p in LABEL_TO_INT:
            d = abs(LABEL_TO_INT[g] - LABEL_TO_INT[p])
            s = LABEL_TO_INT[p] - LABEL_TO_INT[g]
            distances.append(d)
            signed.append(s)
    return {
        "mean_abs_distance": sum(distances) / len(distances) if distances else 0.0,
        "median_abs_distance": float(pd.Series(distances).median()) if distances else 0.0,
        "max_abs_distance": max(distances) if distances else 0.0,
        "mean_signed_distance": sum(signed) / len(signed) if signed else 0.0,
        "distance_distribution": dict(Counter(distances)),
    }


def compare_direct_agent(df_direct, df_agent):
    merged = df_direct.merge(
        df_agent,
        on="dialogue_id",
        suffixes=("_direct", "_agent")
    )
    merged["transition"] = merged.apply(
        lambda r: (
            "both_correct" if r["correct_direct"] == 1 and r["correct_agent"] == 1 else
            "direct_only_correct" if r["correct_direct"] == 1 and r["correct_agent"] == 0 else
            "agent_only_correct" if r["correct_direct"] == 0 and r["correct_agent"] == 1 else
            "both_wrong"
        ),
        axis=1
    )
    return merged


def plot_bar(values1, values2, labels, name1, name2, title, ylabel, out_path):
    x = range(len(labels))
    width = 0.35
    plt.figure(figsize=(8.4, 4.8))
    plt.bar([i - width/2 for i in x], values1, width, label=name1)
    plt.bar([i + width/2 for i in x], values2, width, label=name2)
    plt.xticks(list(x), labels)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def plot_single_bar(labels, values, title, ylabel, out_path):
    plt.figure(figsize=(8.0, 4.6))
    plt.bar(labels, values)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def plot_confusion(mat, title, out_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(mat.values)
    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels([f"{x}\n{LABEL_NAMES[x]}" for x in LABELS])
    ax.set_yticklabels([f"{x}\n{LABEL_NAMES[x]}" for x in LABELS])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    ax.set_title(title)

    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, str(mat.iloc[i, j]), ha="center", va="center")

    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def plot_hist(values, bins, title, xlabel, ylabel, out_path):
    plt.figure(figsize=(7.6, 4.6))
    plt.hist(values, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def normalize_text_bucket(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "missing"
    s = str(x).strip().lower()
    if not s:
        return "missing"
    return s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--direct", required=True, help="path to direct desire json")
    parser.add_argument("--agent", required=True, help="path to agent desire json")
    parser.add_argument("--out_dir", default="desire_analysis_outputs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)
    ensure_dir(out_dir / "figures")
    ensure_dir(out_dir / "tables")
    ensure_dir(out_dir / "cases")

    direct_data = load_json(args.direct)
    agent_data = load_json(args.agent)

    df_direct = build_dataframe(direct_data, "direct")
    df_agent = build_dataframe(agent_data, "agent")

    # keep common dialogue ids only
    common_ids = sorted(set(df_direct["dialogue_id"]) & set(df_agent["dialogue_id"]))
    df_direct = df_direct[df_direct["dialogue_id"].isin(common_ids)].copy()
    df_agent = df_agent[df_agent["dialogue_id"].isin(common_ids)].copy()

    # overall summary
    summary = {
        "n_common": len(common_ids),
        "direct_accuracy": accuracy(df_direct),
        "agent_accuracy": accuracy(df_agent),
        "delta_accuracy": accuracy(df_agent) - accuracy(df_direct),
        "direct_ordinal": ordinal_distance(df_direct),
        "agent_ordinal": ordinal_distance(df_agent),
    }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # save flat csv
    df_direct.to_csv(out_dir / "tables" / "direct_flat.csv", index=False, encoding="utf-8-sig")
    df_agent.to_csv(out_dir / "tables" / "agent_flat.csv", index=False, encoding="utf-8-sig")

    # label distribution
    label_dist = pd.DataFrame({
        "label": LABELS,
        "label_name": [LABEL_NAMES[x] for x in LABELS],
        "count": [(df_direct["gold"] == x).sum() for x in LABELS],
    })
    label_dist.to_csv(out_dir / "tables" / "label_distribution.csv", index=False, encoding="utf-8-sig")

    # per gold accuracy
    direct_gold_acc = per_gold_accuracy(df_direct)
    agent_gold_acc = per_gold_accuracy(df_agent)
    gold_acc = direct_gold_acc.merge(
        agent_gold_acc[["gold", "accuracy"]],
        on="gold",
        suffixes=("_direct", "_agent")
    )
    gold_acc["delta"] = gold_acc["accuracy_agent"] - gold_acc["accuracy_direct"]
    gold_acc.to_csv(out_dir / "tables" / "per_gold_accuracy.csv", index=False, encoding="utf-8-sig")

    # classification metrics
    direct_report = classification_report_like(df_direct)
    agent_report = classification_report_like(df_agent)
    direct_report.to_csv(out_dir / "tables" / "direct_classification_report.csv", index=False, encoding="utf-8-sig")
    agent_report.to_csv(out_dir / "tables" / "agent_classification_report.csv", index=False, encoding="utf-8-sig")

    # confusion matrices
    cm_direct = confusion_matrix_df(df_direct)
    cm_agent = confusion_matrix_df(df_agent)
    cm_direct.to_csv(out_dir / "tables" / "confusion_direct.csv", encoding="utf-8-sig")
    cm_agent.to_csv(out_dir / "tables" / "confusion_agent.csv", encoding="utf-8-sig")

    # transitions
    merged = compare_direct_agent(df_direct, df_agent)
    merged.to_csv(out_dir / "tables" / "direct_agent_merged.csv", index=False, encoding="utf-8-sig")

    transition_counts = merged["transition"].value_counts().rename_axis("transition").reset_index(name="count")
    transition_counts.to_csv(out_dir / "tables" / "transition_counts.csv", index=False, encoding="utf-8-sig")

    for t in ["both_correct", "direct_only_correct", "agent_only_correct", "both_wrong"]:
        merged[merged["transition"] == t].to_csv(
            out_dir / "cases" / f"{t}.csv", index=False, encoding="utf-8-sig"
        )

    # agent-specific route / difficulty / risk
    for col in ["route", "router_route", "router_difficulty", "state_willingness", "state_trend", "state_readiness"]:
        counts = df_agent[col].map(normalize_text_bucket).value_counts().rename_axis(col).reset_index(name="count")
        counts.to_csv(out_dir / "tables" / f"{col}_counts.csv", index=False, encoding="utf-8-sig")

    # risk histogram raw
    risk_values = pd.to_numeric(df_agent["router_risk"], errors="coerce").dropna().tolist()
    if risk_values:
        pd.DataFrame({"risk": risk_values}).to_csv(out_dir / "tables" / "router_risk_values.csv", index=False, encoding="utf-8-sig")

    # solver / calibrator / direct_used agreement
    agreement_rows = []
    for _, r in df_agent.iterrows():
        gold = r["gold"]
        agreement_rows.append({
            "gold": gold,
            "solver_correct": int(r["solver_answer"] == gold) if pd.notna(r["solver_answer"]) else None,
            "calibrator_correct": int(r["calibrator_answer"] == gold) if pd.notna(r["calibrator_answer"]) else None,
            "direct_used_correct": int(r["direct_used"] == gold) if pd.notna(r["direct_used"]) else None,
            "final_correct": int(r["pred"] == gold),
        })
    agreement_df = pd.DataFrame(agreement_rows)
    agreement_df.to_csv(out_dir / "tables" / "agent_component_agreement.csv", index=False, encoding="utf-8-sig")

    # aggregate component accuracy
    comp_summary = {}
    for col in ["solver_correct", "calibrator_correct", "direct_used_correct", "final_correct"]:
        vals = pd.to_numeric(agreement_df[col], errors="coerce").dropna()
        comp_summary[col] = float(vals.mean()) if len(vals) else None
    with open(out_dir / "tables" / "agent_component_summary.json", "w", encoding="utf-8") as f:
        json.dump(comp_summary, f, ensure_ascii=False, indent=2)

    # ========== FIGURES ==========
    fig_dir = out_dir / "figures"

    # 1 overall accuracy
    plot_single_bar(
        ["Direct", "Agent"],
        [summary["direct_accuracy"], summary["agent_accuracy"]],
        "Overall Accuracy on Desire Task",
        "Accuracy",
        fig_dir / "overall_accuracy.png"
    )

    # 2 label distribution
    plot_single_bar(
        [f"{x}\n{LABEL_NAMES[x]}" for x in LABELS],
        label_dist["count"].tolist(),
        "Gold Label Distribution",
        "Count",
        fig_dir / "label_distribution.png"
    )

    # 3 per gold label accuracy
    plot_bar(
        gold_acc["accuracy_direct"].tolist(),
        gold_acc["accuracy_agent"].tolist(),
        [f"{x}\n{LABEL_NAMES[x]}" for x in LABELS],
        "Direct",
        "Agent",
        "Accuracy by Gold Label",
        "Accuracy",
        fig_dir / "per_gold_accuracy.png"
    )

    # 4 delta by gold label
    plot_single_bar(
        [f"{x}\n{LABEL_NAMES[x]}" for x in LABELS],
        gold_acc["delta"].fillna(0).tolist(),
        "Accuracy Improvement by Gold Label",
        "Delta Accuracy",
        fig_dir / "per_gold_delta.png"
    )

    # 5 confusion
    plot_confusion(cm_direct, "Confusion Matrix: Direct", fig_dir / "confusion_direct.png")
    plot_confusion(cm_agent, "Confusion Matrix: Agent", fig_dir / "confusion_agent.png")

    # 6 transition counts
    trans_map = {r["transition"]: r["count"] for _, r in transition_counts.iterrows()}
    trans_labels = ["both_correct", "agent_only_correct", "direct_only_correct", "both_wrong"]
    trans_values = [trans_map.get(x, 0) for x in trans_labels]
    plot_single_bar(
        trans_labels,
        trans_values,
        "Error Transition between Direct and Agent",
        "Count",
        fig_dir / "transition_counts.png"
    )

    # 7 ordinal distance compare
    dist_compare = [
        summary["direct_ordinal"]["mean_abs_distance"],
        summary["agent_ordinal"]["mean_abs_distance"]
    ]
    plot_single_bar(
        ["Direct", "Agent"],
        dist_compare,
        "Mean Absolute Ordinal Distance",
        "Distance",
        fig_dir / "ordinal_distance_compare.png"
    )

    # 8 route distribution
    route_counts = df_agent["route"].map(normalize_text_bucket).value_counts()
    if len(route_counts):
        plot_single_bar(
            route_counts.index.tolist(),
            route_counts.values.tolist(),
            "Final Route Distribution",
            "Count",
            fig_dir / "route_distribution.png"
        )

    # 9 difficulty distribution
    diff_counts = df_agent["router_difficulty"].map(normalize_text_bucket).value_counts()
    if len(diff_counts):
        plot_single_bar(
            diff_counts.index.tolist(),
            diff_counts.values.tolist(),
            "Router Difficulty Distribution",
            "Count",
            fig_dir / "difficulty_distribution.png"
        )

    # 10 risk histogram
    if risk_values:
        plot_hist(
            risk_values,
            bins=10,
            title="Router Risk Distribution",
            xlabel="Risk",
            ylabel="Count",
            out_path=fig_dir / "risk_histogram.png"
        )

    # 11 component accuracy
    comp_labels = ["solver", "calibrator", "direct_used", "final"]
    comp_values = [
        comp_summary["solver_correct"] or 0,
        comp_summary["calibrator_correct"] or 0,
        comp_summary["direct_used_correct"] or 0,
        comp_summary["final_correct"] or 0,
    ]
    plot_single_bar(
        comp_labels,
        comp_values,
        "Accuracy of Agent Internal Components",
        "Accuracy",
        fig_dir / "agent_component_accuracy.png"
    )

    # 12 confidence distributions if available
    direct_conf = pd.to_numeric(df_direct["direct_conf"], errors="coerce").dropna().tolist()
    agent_solver_conf = pd.to_numeric(df_agent["solver_confidence"], errors="coerce").dropna().tolist()
    agent_cal_conf = pd.to_numeric(df_agent["calibrator_confidence"], errors="coerce").dropna().tolist()

    if direct_conf:
        plot_hist(direct_conf, bins=10, title="Direct Confidence Distribution", xlabel="Confidence", ylabel="Count",
                  out_path=fig_dir / "direct_confidence_hist.png")
    if agent_solver_conf:
        plot_hist(agent_solver_conf, bins=10, title="Solver Confidence Distribution", xlabel="Confidence", ylabel="Count",
                  out_path=fig_dir / "solver_confidence_hist.png")
    if agent_cal_conf:
        plot_hist(agent_cal_conf, bins=10, title="Calibrator Confidence Distribution", xlabel="Confidence", ylabel="Count",
                  out_path=fig_dir / "calibrator_confidence_hist.png")

    # 13 label-wise transition table
    label_transition_rows = []
    for lab in LABELS:
        sub = merged[merged["gold_direct"] == lab]
        vc = sub["transition"].value_counts()
        label_transition_rows.append({
            "gold": lab,
            "gold_name": LABEL_NAMES[lab],
            "count": len(sub),
            "both_correct": int(vc.get("both_correct", 0)),
            "agent_only_correct": int(vc.get("agent_only_correct", 0)),
            "direct_only_correct": int(vc.get("direct_only_correct", 0)),
            "both_wrong": int(vc.get("both_wrong", 0)),
        })
    label_transition_df = pd.DataFrame(label_transition_rows)
    label_transition_df.to_csv(out_dir / "tables" / "label_transition_breakdown.csv", index=False, encoding="utf-8-sig")

    print(f"Saved analysis outputs to: {out_dir.resolve()}")
    print("Main figures:")
    for name in [
        "overall_accuracy.png",
        "label_distribution.png",
        "per_gold_accuracy.png",
        "per_gold_delta.png",
        "confusion_direct.png",
        "confusion_agent.png",
        "transition_counts.png",
        "ordinal_distance_compare.png",
        "route_distribution.png",
        "difficulty_distribution.png",
        "risk_histogram.png",
        "agent_component_accuracy.png",
    ]:
        p = fig_dir / name
        if p.exists():
            print(" -", p)


if __name__ == "__main__":
    main()