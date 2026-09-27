#!/usr/bin/env python
"""
RegVelo in silico perturbation runner (subprocess; runs in regvelo_env).

Uses a trained REGVELOVI model (saved by run_regvelo.py with --save-model) to
perform in silico transcription-factor knock-out (KO) analysis, following the
RegVelo perturbation workflow (CellRank fate probabilities before vs after KO).

Modes
-----
discover : compute CellRank macrostates and report the valid terminal-state
           names + the model's regulator (KO-candidate) TFs.  -> JSON
screen   : TF KO screening via regvelo.tl.TFScanning_func over a KO_list and
           terminal states -> ranked driver table (CSV). Works for one or many
           TFs (single-TF KO == screen with one TF).
effect   : single-TF KO via in_silico_block_simulation + per-cell change in
           fate probability (perturbation_effect) -> adata.obs annotations.

Reference: Wang et al. (2024) RegVelo, bioRxiv 2024.12.11.627935.
"""

import os
import sys
import json
import argparse

# torch >= 2.6 defaults torch.load(weights_only=True), which breaks loading
# scvi/RegVelo checkpoints (they contain numpy objects). We trust our own model.
import torch  # noqa: E402
_ORIG_TORCH_LOAD = torch.load
torch.load = lambda *a, **k: _ORIG_TORCH_LOAD(*a, **{**k, "weights_only": False})


def _quiet():
    import scvi
    scvi.settings.seed = 0
    try:
        import scvelo as scv
        scv.settings.verbosity = 1
    except Exception:
        pass


def compute_macrostates(adata, cluster_label, n_states):
    """Build a CellRank VelocityKernel + GPCCA and compute macrostates."""
    import cellrank as cr
    vk = cr.kernels.VelocityKernel(adata).compute_transition_matrix()
    g = cr.estimators.GPCCA(vk)
    g.compute_macrostates(n_states=n_states, cluster_key=cluster_label)
    return g


def mode_discover(args):
    import scanpy as sc
    adata = sc.read_h5ad(args.adata)
    print(f"[Perturb] adata: {adata.n_obs} cells x {adata.n_vars} genes")
    regulators = list(adata.uns.get("regulators", []))
    regulators = [g for g in regulators if g in set(adata.var_names)]
    print(f"[Perturb] regulators (KO candidates): {len(regulators)}")

    g = compute_macrostates(adata, args.cluster_label, args.n_states)
    macro = g.macrostates.cat.categories.tolist()
    print(f"[Perturb] macrostates (n_states={args.n_states}): {macro}")

    out = {
        "macrostates": macro,
        "regulators": regulators,
        "cluster_label": args.cluster_label,
        "n_states": args.n_states,
        "clusters": sorted(map(str, adata.obs[args.cluster_label].unique().tolist())),
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Perturb] wrote discovery JSON -> {args.out}")


def mode_screen(args):
    import scanpy as sc
    import pandas as pd
    import regvelo as rgv

    adata = sc.read_h5ad(args.adata)
    terminal_states = args.terminal_states
    ko_list = args.ko_list

    # Validate terminal states against actual macrostates to avoid hard crashes.
    g = compute_macrostates(adata, args.cluster_label, args.n_states)
    macro = g.macrostates.cat.categories.tolist()
    valid = [t for t in terminal_states if t in macro]
    dropped = [t for t in terminal_states if t not in macro]
    if dropped:
        print(f"[Perturb] WARNING: dropping terminal states not in macrostates "
              f"{dropped}; available: {macro}")
    if not valid:
        print(f"[Perturb] ERROR: none of the requested terminal states are valid "
              f"macrostates ({macro}).")
        sys.exit(1)
    print(f"[Perturb] terminal states: {valid}")
    print(f"[Perturb] KO list ({len(ko_list)}): {ko_list[:10]}"
          f"{' ...' if len(ko_list) > 10 else ''}")

    res = rgv.tl.TFScanning_func(
        args.model_dir, adata,
        cluster_label=args.cluster_label,
        terminal_states=valid,
        KO_list=ko_list,
        n_states=args.n_states,
        method=args.method,
    )

    # res = {'TF': [...], 'coefficient': [Series per TF], 'pvalue': [Series per TF]}
    rows = []
    for i, tf in enumerate(res["TF"]):
        coef = res["coefficient"][i]
        pval = res["pvalue"][i]
        for state in coef.index:
            rows.append({
                "TF": tf,
                "terminal_state": state,
                "coefficient": float(coef[state]),
                "FDR_pvalue": float(pval[state]) if state in pval.index else float("nan"),
            })
    df = pd.DataFrame(rows)
    # driver score: most negative coefficient = strongest depletion driver
    df = df.sort_values(["terminal_state", "coefficient"]).reset_index(drop=True)
    df.to_csv(args.out, index=False)
    print(f"[Perturb] screening result -> {args.out} ({len(df)} TF x state rows)")


def mode_effect(args):
    import scanpy as sc
    import cellrank as cr
    import regvelo as rgv

    adata = sc.read_h5ad(args.adata)
    terminal_states = args.terminal_states
    tf = args.ko_list[0]
    print(f"[Perturb] single-TF KO effect for: {tf}")

    def fate_probs(ad):
        g = compute_macrostates(ad, args.cluster_label, args.n_states)
        macro = g.macrostates.cat.categories.tolist()
        valid = [t for t in terminal_states if t in macro]
        if not valid:
            raise ValueError(f"No valid terminal states in macrostates {macro}")
        g.set_terminal_states(valid)
        g.compute_fate_probabilities(solver="direct")
        return valid

    print("[Perturb] computing baseline fate probabilities...")
    valid = fate_probs(adata)

    print("[Perturb] simulating KO (in_silico_block_simulation)...")
    adata_perturb, _ = rgv.tl.in_silico_block_simulation(args.model_dir, adata, tf)
    print("[Perturb] computing perturbed fate probabilities...")
    fate_probs(adata_perturb)

    print("[Perturb] computing per-cell perturbation effect...")
    adata = rgv.tl.perturbation_effect(adata_perturb, adata, valid)
    eff_cols = [f"perturbation effect on {s}" for s in valid]
    print(f"[Perturb] added obs: {eff_cols}")
    adata.write(args.out)
    print(f"[Perturb] wrote adata with effects -> {args.out}")


def main():
    ap = argparse.ArgumentParser(description="RegVelo in silico perturbation")
    ap.add_argument("mode", choices=["discover", "screen", "effect"])
    ap.add_argument("--model-dir", help="Saved REGVELOVI model directory")
    ap.add_argument("--adata", required=True, help="adata h5ad (model's adata)")
    ap.add_argument("--cluster-label", required=True, help="obs key for clusters")
    ap.add_argument("--n-states", type=int, default=8, help="Number of macrostates")
    ap.add_argument("--terminal-states", nargs="*", default=[],
                    help="Terminal-state (macrostate) names")
    ap.add_argument("--ko-list", nargs="*", default=[],
                    help="TFs to knock out (regulators)")
    ap.add_argument("--method", choices=["likelihood", "t-statistics"],
                    default="likelihood", help="KO scoring method")
    ap.add_argument("--out", required=True, help="Output path (json/csv/h5ad)")
    args = ap.parse_args()

    _quiet()
    if args.mode == "discover":
        mode_discover(args)
    elif args.mode == "screen":
        if not args.model_dir or not args.ko_list or not args.terminal_states:
            ap.error("screen requires --model-dir, --ko-list, --terminal-states")
        mode_screen(args)
    elif args.mode == "effect":
        if not args.model_dir or not args.ko_list or not args.terminal_states:
            ap.error("effect requires --model-dir, --ko-list (1 TF), --terminal-states")
        mode_effect(args)


if __name__ == "__main__":
    main()
