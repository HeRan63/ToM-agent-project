import argparse
import json
from pathlib import Path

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


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def confusion_df(gold, pred, labels):
    cm = pd.DataFrame(0, index=labels, columns=labels)
    for g, p in zip(gold, pred):
        if g in labels and p in labels:
            cm.loc[g, p] += 1
    return cm


def cm_normalize_rows(cm: pd.DataFrame):
    arr = cm.values.astype(float)
    row_sum = arr.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    nrm = arr / row_sum
    return pd.DataFrame(nrm, index=cm.index, columns=cm.columns)


def plot_cm(cm: pd.DataFrame, title: str, path: Path, fmt="d", cmap="Blues", vmin=None, vmax=None):
    ensure_dir(path.parent)
    arr = cm.values
    fig = plt.figure(figsize=(4.8, 4.2))
    plt.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
    plt.title(title)
    plt.xticks(range(len(cm.columns)), cm.columns)
    plt.yticks(range(len(cm.index)), cm.index)
    plt.xlabel("Pred")
    plt.ylabel("Gold")
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val = arr[i, j]
            txt = f"{int(val)}" if fmt == "d" else f"{val:.3f}"
            plt.text(j, i, txt, ha="center", va="center", fontsize=10)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direct", default="charts/judge/judge_direct_predictions.json")
    ap.add_argument("--agent", default="charts/judge/judge_agent_predictions.json")
    ap.add_argument("--out_dir", default="charts/judge_analysis_outputs")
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
                    if ((not d_ok) and a_ok)
                    else "direct_only_correct"
                    if (d_ok and (not a_ok))
                    else "both_wrong"
                ),
                "direct_type": f"{gold}->{d_pred}",
                "agent_type": f"{gold}->{a_pred}",
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(tab_dir / "direct_agent_merged.csv", index=False, encoding="utf-8-sig")

    labels = ["A", "B"]
    cm_d = confusion_df(df["gold"], df["direct_pred"], labels)
    cm_a = confusion_df(df["gold"], df["agent_pred"], labels)
    cm_d_n = cm_normalize_rows(cm_d)
    cm_a_n = cm_normalize_rows(cm_a)
    cm_delta = cm_a_n - cm_d_n

    cm_d.to_csv(tab_dir / "confusion_direct.csv", encoding="utf-8-sig")
    cm_a.to_csv(tab_dir / "confusion_agent.csv", encoding="utf-8-sig")
    cm_d_n.to_csv(tab_dir / "confusion_direct_normalized.csv", encoding="utf-8-sig")
    cm_a_n.to_csv(tab_dir / "confusion_agent_normalized.csv", encoding="utf-8-sig")
    cm_delta.to_csv(tab_dir / "confusion_delta_normalized.csv", encoding="utf-8-sig")

    n = len(df)
    d_acc = float(df["direct_ok"].mean()) if n else 0.0
    a_acc = float(df["agent_ok"].mean()) if n else 0.0
    delta = a_acc - d_acc

    # class-wise recall from confusion matrix (row-normalized diagonal)
    recall_A_d = float(cm_d_n.loc["A", "A"])
    recall_B_d = float(cm_d_n.loc["B", "B"])
    recall_A_a = float(cm_a_n.loc["A", "A"])
    recall_B_a = float(cm_a_n.loc["B", "B"])

    # transitions and error-types
    trans = df["transition"].value_counts().rename_axis("transition").reset_index(name="count")
    trans.to_csv(tab_dir / "transition_counts.csv", index=False, encoding="utf-8-sig")

    err_direct = df[df["direct_ok"] == 0]["direct_type"].value_counts().rename_axis("error_type").reset_index(name="count")
    err_agent = df[df["agent_ok"] == 0]["agent_type"].value_counts().rename_axis("error_type").reset_index(name="count")
    err_direct.to_csv(tab_dir / "direct_error_types.csv", index=False, encoding="utf-8-sig")
    err_agent.to_csv(tab_dir / "agent_error_types.csv", index=False, encoding="utf-8-sig")

    # case exports
    for c in ["both_correct", "agent_only_correct", "direct_only_correct", "both_wrong"]:
        df[df["transition"] == c].to_csv(case_dir / f"{c}.csv", index=False, encoding="utf-8-sig")

    # Plots: key focus on confusion change
    plot_cm(cm_d, "Judge Confusion (Direct)", fig_dir / "confusion_direct.png", fmt="d", cmap="Blues")
    plot_cm(cm_a, "Judge Confusion (Agent)", fig_dir / "confusion_agent.png", fmt="d", cmap="Blues")
    plot_cm(cm_d_n, "Judge Confusion Row-Norm (Direct)", fig_dir / "confusion_direct_normalized.png", fmt=".3f", cmap="Blues", vmin=0, vmax=1)
    plot_cm(cm_a_n, "Judge Confusion Row-Norm (Agent)", fig_dir / "confusion_agent_normalized.png", fmt=".3f", cmap="Blues", vmin=0, vmax=1)
    vmax = float(np.max(np.abs(cm_delta.values))) if len(cm_delta.values.flatten()) else 0.2
    vmax = max(vmax, 0.05)
    plot_cm(
        cm_delta,
        "Confusion Change (Agent - Direct, Row-Norm)",
        fig_dir / "confusion_delta_normalized.png",
        fmt=".3f",
        cmap="bwr",
        vmin=-vmax,
        vmax=vmax,
    )

    fig = plt.figure(figsize=(6, 4))
    plt.bar(["Direct", "Agent"], [d_acc, a_acc])
    plt.ylim(0, 1.0)
    plt.ylabel("Accuracy")
    plt.title("Judge Overall Accuracy")
    for i, v in enumerate([d_acc, a_acc]):
        plt.text(i, v + 0.01, f"{v:.3f}", ha="center")
    plt.tight_layout()
    plt.savefig(fig_dir / "overall_accuracy.png", dpi=180)
    plt.close(fig)

    # per-gold recall (A/B)
    per_gold = pd.DataFrame(
        [
            {"gold": "A", "direct_recall": recall_A_d, "agent_recall": recall_A_a, "delta": recall_A_a - recall_A_d, "count": int(cm_d.loc["A"].sum())},
            {"gold": "B", "direct_recall": recall_B_d, "agent_recall": recall_B_a, "delta": recall_B_a - recall_B_d, "count": int(cm_d.loc["B"].sum())},
        ]
    )
    per_gold.to_csv(tab_dir / "per_gold_recall.csv", index=False, encoding="utf-8-sig")

    fig = plt.figure(figsize=(5.8, 4))
    x = np.arange(2)
    w = 0.35
    plt.bar(x - w / 2, [recall_A_d, recall_B_d], width=w, label="Direct")
    plt.bar(x + w / 2, [recall_A_a, recall_B_a], width=w, label="Agent")
    plt.xticks(x, ["A", "B"])
    plt.ylim(0, 1)
    plt.ylabel("Recall")
    plt.title("Judge Recall by Gold Label")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "per_gold_recall.png", dpi=180)
    plt.close(fig)

    summary = {
        "n_common": n,
        "direct_accuracy": d_acc,
        "agent_accuracy": a_acc,
        "delta_accuracy": delta,
        "direct_recall_A": recall_A_d,
        "agent_recall_A": recall_A_a,
        "direct_recall_B": recall_B_d,
        "agent_recall_B": recall_B_a,
        "transition_counts": {r["transition"]: int(r["count"]) for _, r in trans.iterrows()},
    }
    save_json(out_dir / "summary.json", summary)

    print("[DONE] Judge analysis generated.")
    print(f"Output dir: {out_dir}")


if __name__ == "__main__":
    main()

