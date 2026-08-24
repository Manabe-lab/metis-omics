#!/usr/bin/env python
"""SingleR annotation worker.

Runs BiocPy singler in a separate process, launched by pages/singleR.py.
The singlepp C++ classification deadlocked when run inside the streamlit
process (all threads futex-wait, 0% CPU), while the identical call completes
in seconds in a fresh process — so the computation lives here, and the
streamlit page only writes inputs, launches this worker with a timeout, and
reads outputs back.

Input:  a JSON config path (argv[1]) with matrix/feature paths and parameters.
Output: <out_prefix>_result.json  (labels, delta, elapsed)
        <out_prefix>_scores.npz   (scores matrix + label names)
"""
import json
import sys
import time

import numpy as np
import scipy.sparse as sp


def main():
    cfg = json.load(open(sys.argv[1]))

    if cfg["sparse"]:
        mat = sp.load_npz(cfg["matrix_path"]).tocsc()
        mat.sort_indices()
    else:
        mat = np.load(cfg["matrix_path"])
    features = json.load(open(cfg["features_path"]))

    import celldex
    import singler

    ref = celldex.fetch_reference(cfg["ref_name"], cfg["celldex_version"], realize_assays=True)

    t0 = time.time()
    results = singler.annotate_single(
        test_data=mat,
        test_features=features,
        ref_data=ref,
        ref_labels=cfg["label_level"],
        classify_args={"quantile": cfg["quantile"], "use_fine_tune": cfg["fine_tune"]},
        num_threads=cfg["num_threads"],
    )
    elapsed = time.time() - t0

    labels = list(results.get_column("best"))
    delta = [float(x) for x in results.get_column("delta")]
    scores_bf = results.get_column("scores")
    label_names = list(scores_bf.get_column_names())
    scores = np.column_stack([np.asarray(scores_bf.get_column(n), dtype=np.float32)
                              for n in label_names])

    np.savez_compressed(cfg["out_prefix"] + "_scores.npz",
                        scores=scores, label_names=np.array(label_names, dtype=object))
    with open(cfg["out_prefix"] + "_result.json", "w") as f:
        json.dump({"labels": labels, "delta": delta, "elapsed": elapsed}, f)


if __name__ == "__main__":
    main()
