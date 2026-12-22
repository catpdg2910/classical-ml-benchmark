"""Regenerate summaries, tests and figures without model fitting."""

from pathlib import Path

import pandas as pd
import yaml

from .statistics import KEY, comparisons, summarize
from .visualization import LABELS, render


def report(root: Path) -> bool:
    """Generate a Markdown report and return whether every job succeeded."""
    c = yaml.safe_load((root / "config_snapshot.yaml").read_text())
    raw = pd.read_csv(root / "raw_metrics.csv")
    bad = raw[raw.status != "ok"]
    df = raw[raw.status == "ok"].copy()
    lines = [
        f"# {root.name} · {c['profile']}",
        f"{len(df)} thành công, {len(bad)} lỗi.",
        "Smoke chỉ kiểm thử pipeline."
        if c["profile"] == "smoke"
        else "Trung bình ± SD mẫu giữa seed. Với một seed chỉ ghi giá trị quan sát.",
    ]
    if len(bad):
        lines.append(bad[["benchmark", "dataset", "error"]].to_markdown(index=False))
    if len(df):
        summary = summarize(df)
        summary.to_csv(root / "summary_metrics.csv", index=False)
        df.to_csv(root / "tables/valid.csv", index=False)
        tests = comparisons(root, df, c["bootstrap"])
        tests.to_csv(root / "statistical_tests.csv", index=False)
        for b, g in summary.groupby("benchmark"):
            table = g[KEY[1:] + ["model", "rank", "macro_f1_count"]].copy()
            for metric, label in LABELS.items():
                if metric == "delta_f1" and b != "label_noise":
                    continue
                table[label] = [
                    f"{x:.5f}" + (f" ± {s:.5f}" if pd.notna(s) else "")
                    for x, s in zip(g[metric + "_mean"], g[metric + "_std"])
                ]
                table[["dataset", "condition", "model", label]].to_csv(
                    root / "tables" / f"{b}_{metric}.csv", index=False
                )
            lines.extend(["## " + b, table.to_markdown(index=False)])
            if b == "label_noise":
                table[g.noise == g.noise.max()].to_csv(
                    root / "tables/high_noise.csv", index=False
                )
        render(root, df, summary, c)
        lines += [
            "## So sánh ghép cặp",
            "Chênh lệch Macro-F1 A − B, CI percentile 95% có điều kiện trên mô hình đã fit. McNemar kiểm tra lỗi phân loại. Holm áp dụng riêng trong mỗi điều kiện và seed.",
            tests.to_markdown(index=False, floatfmt=".5g")
            if len(tests)
            else "Không đủ cặp.",
        ]
        lines.extend(
            f"![{p.stem}](figures/{p.name})"
            for p in sorted((root / "figures").glob("*.png"))
        )
    (root / "report.md").write_text("\n\n".join(lines))
    return bad.empty
