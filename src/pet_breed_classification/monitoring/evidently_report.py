"""Generate an Evidently HTML drift report from scored batches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


def _records_to_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in records:
        pix = r.get("pixel_stats", {})
        rows.append(
            {
                "brightness": float(pix.get("brightness", 0.0)),
                "contrast": float(pix.get("contrast", 0.0)),
                "sharpness": float(pix.get("sharpness", 0.0)),
                "confidence": float(r.get("confidence", 0.0)),
                "decision": str(r.get("decision", "unknown")),
            }
        )
    return pd.DataFrame(rows)


def generate_evidently_report(
    ref_records: list[dict[str, Any]],
    cur_records: list[dict[str, Any]],
    output_html: Path = Path("reports/evidently_drift_report.html"),
) -> Path:
    """Run Evidently DataDriftPreset on reference vs current batch and save HTML."""
    ref_df = _records_to_dataframe(ref_records)
    cur_df = _records_to_dataframe(cur_records)
    report = Report([DataDriftPreset()])
    snapshot = report.run(current_data=cur_df, reference_data=ref_df)
    output_html.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(output_html))
    return output_html


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Evidently HTML drift report")
    parser.add_argument("--scoring-dir", type=Path, default=Path("data/scoring/output"))
    parser.add_argument("--ref-tag", default="clean_ref")
    parser.add_argument("--cur-tag", default="current")
    parser.add_argument(
        "--output-html", type=Path, default=Path("reports/evidently_drift_report.html")
    )
    args = parser.parse_args()

    ref_records = [
        json.loads(line)
        for line in (args.scoring_dir / f"scores_{args.ref_tag}.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    cur_records = [
        json.loads(line)
        for line in (args.scoring_dir / f"scores_{args.cur_tag}.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    out = generate_evidently_report(
        ref_records, cur_records, output_html=args.output_html
    )
    print(f"Saved Evidently report to {out}")


if __name__ == "__main__":
    main()
