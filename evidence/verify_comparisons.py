"""Recompute frozen paired estimates from an external, checksum-bound release."""

import hashlib
import json
import re
import sys
from pathlib import Path
import pandas as pd


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(study, matrix, summary):
    rows = pd.read_csv(matrix)
    table = pd.read_csv(summary)
    if study == "canonical_v2":
        length, value = "horizon", "rmse"
    elif study == "encoder_l_v1_r6":
        length, value = "L", "seed_mean_rmse"
    else:
        length, value = "lookback", "path_rmse"
    keys = ["group", length, "model", "series_id"]
    assert not rows.duplicated(keys + (["seed"] if "seed" in rows else [])).any()
    data = rows.groupby(keys)[value].mean().unstack("series_id")
    for row in table.itertuples():

        def get(model, window=384):
            return data.loc[(row.group, window, model)].dropna()

        if study == "canonical_v2":
            x, y = get(row.left_model, row.horizon), get(row.right_model, row.horizon)
            difference = x / y - 1 if row.metric == "relative_series_rmse" else x - y
            count = row.n
        elif study == "study3_v2":
            difference = get(row.left_model, row.lookback) - get(
                row.right_model, row.lookback
            )
            count = row.n_series
        else:
            c = row.contrast
            count = row.n_series
            if row.family.startswith("C2"):
                high, low = map(int, re.findall(r"L(\d+)", c))

                def change(name):
                    return get(name, high) - get(name, low)

                difference = (
                    change("MambaPhi") - change("TransformerPhi")
                    if "interaction" in c
                    else change(c.split()[0]) - change("M0")
                )
            elif row.family.startswith("C3"):
                difference = get("MambaPhi") - get("Mamba0")
                if "interaction" in c:
                    difference -= get("TransformerPhi") - get("Transformer0")
            elif row.family == "C1":
                difference = get("MambaPhi") - get(c.split()[-1].split("-")[0])
            else:
                difference = get(c.split("-")[0]) - get("M0")
        assert difference.notna().all() and len(difference) == count
        assert abs(difference.mean() - row.estimate) < 1e-7, (row, difference.mean())
    return {
        "release": study,
        "matrix_rows": len(rows),
        "comparisons": len(table),
        "matrix_sha256": digest(matrix),
        "summary_sha256": digest(summary),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    folder = Path(__file__).resolve().parent / sys.argv[1]
    result = verify(folder.name, Path(sys.argv[2]), folder / "comparisons.csv")
    target = json.loads((folder / "checksums.json").read_text())
    if result["matrix_sha256"] != target["matrix_sha256"]:
        # Git may have normalized the originally released CRLF CSV to LF.
        raw = Path(sys.argv[2]).read_bytes()
        if b"\r" not in raw and folder.name != "canonical_v2":
            result["matrix_sha256"] = hashlib.sha256(
                raw.replace(b"\n", b"\r\n")
            ).hexdigest()
    if result != json.loads((folder / "checksums.json").read_text()):
        raise ValueError("Release mismatch")
    print(result)
