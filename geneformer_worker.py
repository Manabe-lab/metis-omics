#!/usr/bin/env python3
"""
geneformer_worker.py — Background worker for heavyweight Geneformer processing

Usage: python3 geneformer_worker.py /path/to/job_dir

The page creates config.json / status.json in job_dir at submit time.
1 worker process = 1 job = 1 species (config["species_model"]).
GPU selection uses config["gpu_id"], set into CUDA_VISIBLE_DEVICES at the
top of main() (before torch / geneformer are imported).

config.json (common keys):
    task: "finetune" | "isp" | "state_transition"
    species_model: "human" | "mouse" (in ortholog mode this is "human")
    gpu_id: str | null (null means run on CPU)
    tokenized_dataset_path: directory of the tokenized HF dataset
    nproc, forward_batch_size, max_ncells, etc. (task-specific)

task="finetune" (Classifier / MTLClassifier):
    classifier_type: "cell" | "gene"
    training_mode: "single" | "multitask"
    label_column: str | null (single-task cell state_key)
    task_columns: [str] (multitask)
    gene_class_dict: {class: [ensembl_id]} | null (gene classifier)
    filter_data: {col: [values]} | null
    balance_n_per_class: int | null, balance_column: str | null
    n_classes: int
    model_path: base model (absolute path, or an HF Hub model id)
    is_hf_model: bool
    output_model_name: str
    num_epochs, batch_size, learning_rate, warmup_steps,
    gradient_accumulation_steps, train_split, freeze_layers, forward_batch_size

task="isp" (InSilicoPerturber + pickle→TSV conversion + InSilicoPerturberStats):
    model_path: absolute path (fine-tuned models already have ksplit resolved)
        or HF Hub id
    model_type: "Pretrained" | "CellClassifier"
    num_classes: int
    perturb_type: "delete" | "overexpress"
    perturb_rank_shift: int | null
    genes: [ensembl_id] (already resolved by the page)
    ensembl_to_symbol: {ensembl_id: symbol}
    emb_mode: "cell" | "cell_and_gene" (mouse only; human is fixed to "cls")
    filter_data: {col: [values]} | null
    cell_type_col_candidates: [str] (cell_type column candidates for TSV
        conversion)
    max_ncells: int | null, forward_batch_size: int, nproc: int

task="state_transition" (EmbExtractor + per-gene InSilicoPerturber + FDR):
    model_path: absolute path (ksplit-resolved CellClassifier)
    state_column, start_state, goal_state, alt_states
    state_num_classes: int
    gene_list: [ensembl_id] | "all" (already resolved/filtered by the page)
    ensembl_to_symbol: {ensembl_id: symbol}
    perturb_type: "delete" | "overexpress"
    max_ncells: int | null, forward_batch_size: int, nproc: int

Status transitions: queued → processing → done / error
Output: each task's artifacts (same format the page used to generate inline)
    + result.json
"""

import sys
import os
import json
import logging
import traceback
from datetime import datetime

REPO_DIR = os.path.dirname(os.path.abspath(__file__))


def now_iso():
    return datetime.now().isoformat(timespec='seconds')


def update_status(job_dir, **kwargs):
    status_path = os.path.join(job_dir, "status.json")
    try:
        with open(status_path) as f:
            status = json.load(f)
    except Exception:
        status = {}
    status.update(kwargs)
    tmp_path = status_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(status, f, indent=2, ensure_ascii=False)
    os.rename(tmp_path, status_path)


def setup_geneformer_import(species_model):
    """Put the vendored Geneformer package matching the species at the front
    of sys.path.

    The mouse and human Geneformer packages have different interfaces, so
    any already-cached geneformer module must be purged before inserting
    the correct package path (same logic as on the page side).
    """
    mouse_path = os.path.join(REPO_DIR, "geneformer_models/mouse-Geneformer-L12-E20")
    human_path = os.path.join(REPO_DIR, "geneformer_models/Geneformer")

    modules_to_remove = [key for key in sys.modules.keys() if key.startswith('geneformer')]
    for mod in modules_to_remove:
        del sys.modules[mod]

    if species_model == "mouse":
        if human_path in sys.path:
            sys.path.remove(human_path)
        if mouse_path not in sys.path:
            sys.path.insert(0, mouse_path)
    else:
        if mouse_path in sys.path:
            sys.path.remove(mouse_path)
        if human_path not in sys.path:
            sys.path.insert(0, human_path)


def token_dict_path_for(species_model):
    """Token dictionary path for the given species."""
    if species_model == "mouse":
        return os.path.join(
            REPO_DIR,
            "geneformer_models/mouse-Geneformer-L12-E20/mouse_dictionaries/MLM-re_token_dictionary_v1.pkl")
    return os.path.join(
        REPO_DIR, "geneformer_models/Geneformer/geneformer/token_dictionary_gc104M.pkl")


def json_safe(obj):
    """Recursively convert metrics etc. into JSON-serializable form."""
    import numpy as np
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items() if not callable(v)}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    return str(obj)


def write_result(job_dir, result):
    result_path = os.path.join(job_dir, "result.json")
    tmp = result_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(json_safe(result), f, indent=2, ensure_ascii=False)
    os.rename(tmp, result_path)
    return result_path


# ========================================
# task="finetune"
# ========================================
def run_finetune(job_dir, config, logger):
    import shutil
    import numpy as np

    tokenized_dataset_path = config["tokenized_dataset_path"]
    if not os.path.exists(tokenized_dataset_path):
        raise FileNotFoundError(
            f"Tokenized dataset not found: {tokenized_dataset_path}")

    model_path = config["model_path"]
    is_hf_model = bool(config.get("is_hf_model"))
    if not is_hf_model and not os.path.exists(model_path):
        raise FileNotFoundError(f"Base model not found: {model_path}")

    output_model_dir = os.path.join(job_dir, "finetuned_models",
                                    config["output_model_name"])
    prepared_data_dir = os.path.join(job_dir, "prepared_data")
    for d in [output_model_dir, prepared_data_dir]:
        os.makedirs(d, exist_ok=True)

    classifier_type = config.get("classifier_type", "cell")
    training_mode = config.get("training_mode", "single")
    label_column = config.get("label_column")
    filter_data_dict = config.get("filter_data")
    balance_n = config.get("balance_n_per_class")
    balance_col = config.get("balance_column")

    metrics = {"multi_task": False, "validation": None, "test": None}
    id_class_dict_dest = None

    if training_mode == "multitask":
        # ===== Multi-task Classification (MTLClassifier / optuna) =====
        from geneformer import MTLClassifier
        from datasets import load_from_disk
        from sklearn.model_selection import train_test_split

        task_columns = config["task_columns"]
        update_status(job_dir, step="Loading and splitting data for multi-task...",
                      progress_pct=10)
        dataset = load_from_disk(tokenized_dataset_path)

        # Apply filter_data
        if filter_data_dict:
            for col, values in filter_data_dict.items():
                if col in dataset.column_names:
                    dataset = dataset.filter(lambda x: x[col] in values)

        # Class balancing (downsampling)
        if balance_n and balance_col and balance_col in dataset.column_names:
            update_status(job_dir,
                          step=f"Balancing classes (each {balance_n} cells)...",
                          progress_pct=15)
            balanced_indices = []
            for class_val in set(dataset[balance_col]):
                class_indices = [i for i, v in enumerate(dataset[balance_col])
                                 if v == class_val]
                if len(class_indices) > balance_n:
                    np.random.seed(42)
                    class_indices = np.random.choice(
                        class_indices, balance_n, replace=False).tolist()
                balanced_indices.extend(class_indices)
            np.random.seed(42)
            np.random.shuffle(balanced_indices)
            dataset = dataset.select(balanced_indices)
            logger.info("Balanced dataset: %d cells", len(dataset))

        # train/val/test split
        indices = list(range(len(dataset)))
        train_idx, temp_idx = train_test_split(
            indices, train_size=config["train_split"], random_state=42)
        val_idx, test_idx = train_test_split(temp_idx, train_size=0.5,
                                             random_state=42)
        train_dataset = dataset.select(train_idx)
        val_dataset = dataset.select(val_idx)
        test_dataset = dataset.select(test_idx)

        mtl_data_dir = os.path.join(prepared_data_dir, "mtl_splits")
        os.makedirs(mtl_data_dir, exist_ok=True)
        train_path = os.path.join(mtl_data_dir, "train.dataset")
        val_path = os.path.join(mtl_data_dir, "val.dataset")
        test_path = os.path.join(mtl_data_dir, "test.dataset")
        train_dataset.save_to_disk(train_path)
        val_dataset.save_to_disk(val_path)
        test_dataset.save_to_disk(test_path)
        logger.info("Data split: Train=%d, Val=%d, Test=%d",
                    len(train_dataset), len(val_dataset), len(test_dataset))

        mtl_results_dir = os.path.join(output_model_dir, "mtl_results")
        os.makedirs(mtl_results_dir, exist_ok=True)

        mc = MTLClassifier(
            task_columns=task_columns,
            study_name=config["output_model_name"],
            pretrained_path=model_path,
            train_path=train_path,
            val_path=val_path,
            test_path=test_path,
            model_save_path=output_model_dir,
            results_dir=mtl_results_dir,
            trials_result_path=os.path.join(mtl_results_dir, "trials.txt"),
            tensorboard_log_dir=os.path.join(mtl_results_dir, "tb_logs"),
            batch_size=config["batch_size"],
            epochs=config["num_epochs"],
            n_trials=3,  # Reduced to shorten training time (same setting as the page)
            use_manual_hyperparameters=True,
            manual_hyperparameters={
                "learning_rate": config["learning_rate"],
                "max_layers_to_freeze": config["freeze_layers"],
                "task_weights": [1.0] * len(task_columns),
            },
        )

        update_status(job_dir,
                      step="Training Multi-task Classifier (optuna study)...",
                      progress_pct=30)
        mc.run_optuna_study()

        update_status(job_dir, step="Evaluating on test set...", progress_pct=80)
        mc.load_and_evaluate_test_model()
        mc.save_model_without_heads()

        metrics = {"multi_task": True, "task_columns": task_columns,
                   "validation": None, "test": None}

    else:
        # ===== Single-task Classification (Classifier) =====
        from geneformer import Classifier

        if classifier_type == "cell":
            cell_state_dict = {"state_key": label_column, "states": "all"}
            gene_class_dict = None
        else:
            cell_state_dict = None
            gene_class_dict = config.get("gene_class_dict")

        train_split = config["train_split"]
        training_args = {
            "num_train_epochs": config["num_epochs"],
            "per_device_train_batch_size": config["batch_size"],
            "per_device_eval_batch_size": config["batch_size"],
            "learning_rate": config["learning_rate"],
            "warmup_steps": config["warmup_steps"],
            "gradient_accumulation_steps": config["gradient_accumulation_steps"],
            # Save the best model based on eval_macro_f1
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_macro_f1",
            "greater_is_better": True,
            "evaluation_strategy": "epoch",
            "logging_strategy": "epoch",
        }
        classifier_kwargs = {
            "training_args": training_args,
            "freeze_layers": config["freeze_layers"],
            "num_crossval_splits": 1,
            "split_sizes": {"train": train_split,
                            "valid": (1 - train_split) / 2,
                            "test": (1 - train_split) / 2},
            "forward_batch_size": config["forward_batch_size"],
        }
        if filter_data_dict:
            classifier_kwargs["filter_data"] = filter_data_dict
        if balance_n:
            classifier_kwargs["max_ncells_per_class"] = balance_n
            logger.info("Class balancing enabled: max %d cells per class",
                        balance_n)

        if classifier_type == "cell":
            classifier = Classifier(classifier="cell",
                                    cell_state_dict=cell_state_dict,
                                    **classifier_kwargs)
        else:
            classifier = Classifier(classifier="gene",
                                    gene_class_dict=gene_class_dict,
                                    **classifier_kwargs)

        update_status(job_dir, step="Preparing dataset splits (prepare_data)...",
                      progress_pct=10)
        classifier.prepare_data(
            input_data_file=tokenized_dataset_path,
            output_directory=prepared_data_dir,
            output_prefix="classifier"
        )

        train_data_path = os.path.join(prepared_data_dir,
                                       "classifier_labeled_train.dataset")
        test_data_path = os.path.join(prepared_data_dir,
                                      "classifier_labeled_test.dataset")
        id_class_dict_path = os.path.join(prepared_data_dir,
                                          "classifier_id_class_dict.pkl")
        if os.path.exists(train_data_path):
            prepared_input_file = train_data_path
        else:
            prepared_input_file = os.path.join(prepared_data_dir,
                                               "classifier_labeled.dataset")

        update_status(job_dir,
                      step=f"Training classifier ({config['num_epochs']} epochs, validate)...",
                      progress_pct=25)
        all_metrics = classifier.validate(
            model_directory=model_path,
            prepared_input_data_file=os.path.abspath(prepared_input_file),
            id_class_dict_file=os.path.abspath(id_class_dict_path),
            output_directory=os.path.abspath(output_model_dir),
            output_prefix="classifier",
            predict_eval=True
        )
        metrics["validation"] = json_safe(all_metrics) if all_metrics else None

        # validate() saves under a dated subdirectory (.../cellClassifier_.../ksplit1)
        update_status(job_dir, step="Evaluating on held-out test set...",
                      progress_pct=85)
        ksplit_model_dir = None
        for subdir in os.listdir(output_model_dir):
            subdir_path = os.path.join(output_model_dir, subdir)
            if os.path.isdir(subdir_path) and "cellclassifier" in subdir.lower():
                ksplit_path = os.path.join(subdir_path, "ksplit1")
                if os.path.exists(ksplit_path):
                    ksplit_model_dir = ksplit_path
                    break

        if os.path.exists(test_data_path) and ksplit_model_dir \
                and os.path.exists(ksplit_model_dir):
            test_metrics = classifier.evaluate_saved_model(
                model_directory=os.path.abspath(ksplit_model_dir),
                id_class_dict_file=os.path.abspath(id_class_dict_path),
                test_data_file=os.path.abspath(test_data_path),
                output_directory=os.path.abspath(output_model_dir),
                output_prefix="test_eval"
            )
            metrics["test"] = json_safe(test_metrics) if test_metrics else None
        else:
            logger.warning("Test set evaluation skipped "
                           "(test data or ksplit model not found)")

        # Copy id_class_dict into the model directory (used by Prediction / ISP)
        if os.path.exists(id_class_dict_path):
            id_class_dict_dest = os.path.join(output_model_dir,
                                              "id_class_dict.pkl")
            shutil.copy(id_class_dict_path, id_class_dict_dest)

    result = {
        "task": "finetune",
        "output_model_dir": output_model_dir,
        "id_class_dict": id_class_dict_dest,
        "metrics": metrics,
        "params": {k: config.get(k) for k in
                   ["species_model", "classifier_type", "training_mode",
                    "label_column", "task_columns", "n_classes",
                    "num_epochs", "batch_size", "learning_rate",
                    "warmup_steps", "gradient_accumulation_steps",
                    "train_split", "freeze_layers", "forward_batch_size",
                    "balance_n_per_class", "output_model_name"]},
    }
    result_json = write_result(job_dir, result)

    step = "Complete: fine-tuned model saved"
    test = metrics.get("test") or {}
    if isinstance(test.get("acc"), (int, float)):
        step = (f"Complete: test acc={test['acc']:.3f}, "
                f"macro F1={test.get('macro_f1', float('nan')):.3f}")
    return {"step": step, "output_model_dir": output_model_dir,
            "id_class_dict": id_class_dict_dest, "result_json": result_json}


# ========================================
# For task="isp": pickle → TSV conversion (ported from the page-side logic)
# ========================================
def convert_isp_pickles_to_tsv(output_dir, tokenized_dataset_path,
                               species_model, genes, ensembl_to_symbol,
                               cell_type_col_candidates, logger):
    import pickle
    import glob
    import pandas as pd
    from datasets import load_from_disk

    token_dict_path = token_dict_path_for(species_model)
    with open(token_dict_path, 'rb') as f:
        gene_token_dict = pickle.load(f)
    token_to_gene = {v: k for k, v in gene_token_dict.items()}

    all_cell_ids = None
    all_cell_types = None
    try:
        tokenized_ds = load_from_disk(tokenized_dataset_path)

        # Tokens for the perturbed genes
        perturbed_tokens = {gene_token_dict[g] for g in genes
                            if g in gene_token_dict}

        # Resolve the cell_type column (column specified at prep time →
        # filter column → "cell_type")
        cell_type_column_name = None
        for col_name in (cell_type_col_candidates or []):
            if col_name and col_name in tokenized_ds.column_names:
                cell_type_column_name = col_name
                break

        # Restrict to "cells containing the perturbed gene", same logic as
        # the perturber
        if perturbed_tokens and 'input_ids' in tokenized_ds.column_names:
            filtered_indices = []
            for idx, input_ids in enumerate(tokenized_ds['input_ids']):
                if len(set(input_ids).intersection(perturbed_tokens)) >= 1:
                    filtered_indices.append(idx)
            if 'cell_id' in tokenized_ds.column_names:
                all_cell_ids = [tokenized_ds['cell_id'][i]
                                for i in filtered_indices]
            if cell_type_column_name:
                all_cell_types = [tokenized_ds[cell_type_column_name][i]
                                  for i in filtered_indices]
        else:
            # Fallback: all cells
            if 'cell_id' in tokenized_ds.column_names:
                all_cell_ids = list(tokenized_ds['cell_id'])
            if cell_type_column_name:
                all_cell_types = list(tokenized_ds[cell_type_column_name])
    except Exception as e:
        logger.warning("Could not load cell IDs: %s", e)

    tsv_files = []
    pickle_files = glob.glob(os.path.join(output_dir, "*.pickle"))
    for pkl_file in pickle_files:
        with open(pkl_file, 'rb') as f:
            data = pickle.load(f)

        rows = []
        for key, values in data.items():
            if isinstance(key, tuple) and len(key) >= 2:
                gene_tokens = key[0] if isinstance(key[0], tuple) else (key[0],)
                emb_type_raw = key[1]

                # Perturbed gene token(s) → Ensembl ID / symbol
                if len(gene_tokens) == 1:
                    perturbed_ensembl = token_to_gene.get(
                        gene_tokens[0], str(gene_tokens[0]))
                    perturbed_symbol = ensembl_to_symbol.get(
                        perturbed_ensembl, perturbed_ensembl)
                else:
                    perturbed_ensembl_list = [token_to_gene.get(t, str(t))
                                              for t in gene_tokens]
                    perturbed_symbol_list = [ensembl_to_symbol.get(e, e)
                                             for e in perturbed_ensembl_list]
                    perturbed_ensembl = ",".join(perturbed_ensembl_list)
                    perturbed_symbol = ",".join(perturbed_symbol_list)

                # If emb_type is a token ID, convert it to a gene name
                if isinstance(emb_type_raw, int):
                    affected_ensembl = token_to_gene.get(
                        emb_type_raw, str(emb_type_raw))
                    affected_symbol = ensembl_to_symbol.get(
                        affected_ensembl, affected_ensembl)
                else:
                    affected_ensembl = emb_type_raw  # keep "cell_emb" as-is
                    affected_symbol = emb_type_raw

                for cell_idx, val in enumerate(values):
                    cell_id = (all_cell_ids[cell_idx]
                               if all_cell_ids and cell_idx < len(all_cell_ids)
                               else f"cell_{cell_idx}")
                    cell_type = (all_cell_types[cell_idx]
                                 if all_cell_types and cell_idx < len(all_cell_types)
                                 else "unknown")

                    if isinstance(val, (list, tuple)):
                        # gene embeddings: multiple values per cell
                        for gene_idx, v in enumerate(val):
                            rows.append({
                                'perturbed_gene': perturbed_symbol,
                                'perturbed_ensembl': perturbed_ensembl,
                                'affected_gene': affected_symbol,
                                'affected_ensembl': affected_ensembl,
                                'cell_id': cell_id,
                                'cell_type': cell_type,
                                'cell_idx': cell_idx,
                                'gene_idx': gene_idx,
                                'cosine_similarity': v
                            })
                    else:
                        # cell embedding: one value per cell
                        rows.append({
                            'perturbed_gene': perturbed_symbol,
                            'perturbed_ensembl': perturbed_ensembl,
                            'affected_gene': affected_symbol,
                            'affected_ensembl': affected_ensembl,
                            'cell_id': cell_id,
                            'cell_type': cell_type,
                            'cell_idx': cell_idx,
                            'cosine_similarity': val
                        })

        if rows:
            df_results = pd.DataFrame(rows)
            df_cell = df_results[df_results['affected_gene'] == 'cell_emb']
            df_gene = df_results[df_results['affected_gene'] != 'cell_emb']
            if len(df_cell) > 0:
                cell_tsv = pkl_file.replace('.pickle', '_cell_effects.tsv')
                df_cell.to_csv(cell_tsv, sep='\t', index=False)
                tsv_files.append(cell_tsv)
            if len(df_gene) > 0:
                gene_tsv = pkl_file.replace('.pickle', '_gene_effects.tsv')
                df_gene.to_csv(gene_tsv, sep='\t', index=False)
                tsv_files.append(gene_tsv)

    return tsv_files


# ========================================
# task="isp"
# ========================================
def run_isp(job_dir, config, logger):
    species_model = config["species_model"]
    from geneformer import InSilicoPerturber, InSilicoPerturberStats

    tokenized_dataset_path = config["tokenized_dataset_path"]
    if not os.path.exists(tokenized_dataset_path):
        raise FileNotFoundError(
            f"Tokenized dataset not found: {tokenized_dataset_path}")
    model_path = config["model_path"]
    if not config.get("is_hf_model") and not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    output_dir = os.path.join(job_dir, "perturbation_output")
    os.makedirs(output_dir, exist_ok=True)

    genes = config["genes"]
    ensembl_to_symbol = config.get("ensembl_to_symbol") or {}
    max_ncells = config.get("max_ncells")
    filter_data = config.get("filter_data")

    update_status(job_dir,
                  step=f"Running perturbation ({len(genes)} genes)...",
                  progress_pct=15)

    if species_model == "mouse":
        # Mouse-Geneformer perturber ("cell" / "cell_and_gene")
        emb_mode = config.get("emb_mode", "cell")
        mouse_emb_mode = emb_mode if emb_mode in ["cell", "cell_and_gene"] else "cell"
        perturber = InSilicoPerturber(
            perturb_type=config["perturb_type"],
            perturb_rank_shift=config.get("perturb_rank_shift"),
            genes_to_perturb=genes,
            combos=0,
            anchor_gene=None,
            model_type=config["model_type"],
            num_classes=config["num_classes"],
            emb_mode=mouse_emb_mode,
            cell_emb_style="mean_pool",
            filter_data=filter_data,
            cell_states_to_model=None,
            max_ncells=max_ncells,
            cell_inds_to_perturb="all",
            emb_layer=-1,
            forward_batch_size=config["forward_batch_size"],
            nproc=config["nproc"],
        )
    else:
        # Human Geneformer perturber (V2, emb_mode="cls")
        perturber = InSilicoPerturber(
            perturb_type=config["perturb_type"],
            perturb_rank_shift=config.get("perturb_rank_shift"),
            genes_to_perturb=genes,
            combos=0,
            anchor_gene=None,
            model_type=config["model_type"],
            num_classes=config["num_classes"],
            emb_mode="cls",
            cell_emb_style="mean_pool",
            filter_data=filter_data,
            cell_states_to_model=None,
            max_ncells=max_ncells,
            cell_inds_to_perturb="all",
            emb_layer=-1,
            forward_batch_size=config["forward_batch_size"],
            nproc=config["nproc"],
            model_version="V2",
        )

    perturber.perturb_data(
        model_directory=model_path,
        input_data_file=tokenized_dataset_path,
        output_directory=output_dir,
        output_prefix="perturbation"
    )

    update_status(job_dir, step="Converting results to TSV...", progress_pct=70)
    tsv_files = convert_isp_pickles_to_tsv(
        output_dir, tokenized_dataset_path, species_model, genes,
        ensembl_to_symbol, config.get("cell_type_col_candidates"), logger)

    # Statistics (InSilicoPerturberStats): 1 gene = aggregate_data,
    # multiple genes = mixture_model (same mode selection as the page)
    update_status(job_dir,
                  step="Calculating statistics (InSilicoPerturberStats)...",
                  progress_pct=85)
    stats_output_dir = os.path.join(job_dir, "stats_output")
    os.makedirs(stats_output_dir, exist_ok=True)
    stats_mode = "aggregate_data" if len(genes) == 1 else "mixture_model"
    stats_csv = None
    stats_error = None
    try:
        ispstats = InSilicoPerturberStats(
            mode=stats_mode,
            genes_perturbed=genes,
            combos=0,
            anchor_gene=None,
            cell_states_to_model=None
        )
        ispstats.get_stats(output_dir, None, stats_output_dir,
                           "perturbation_stats")
        candidate = os.path.join(stats_output_dir, "perturbation_stats.csv")
        if os.path.isfile(candidate):
            stats_csv = candidate
    except Exception as e:
        # The perturbation results (TSV) are still valid, so only record
        # this as a stats failure
        stats_error = f"{type(e).__name__}: {e}"
        logger.warning("InSilicoPerturberStats failed: %s\n%s",
                       e, traceback.format_exc())

    result = {
        "task": "isp",
        "output_dir": output_dir,
        "tsv_files": tsv_files,
        "stats_csv": stats_csv,
        "stats_mode": stats_mode,
        "stats_error": stats_error,
        "genes": genes,
        "params": {k: config.get(k) for k in
                   ["species_model", "perturb_type", "perturb_rank_shift",
                    "model_type", "num_classes", "emb_mode", "filter_data",
                    "max_ncells", "forward_batch_size", "nproc"]},
    }
    result_json = write_result(job_dir, result)

    step = f"Complete: {len(genes)} genes perturbed"
    if stats_error:
        step += " (stats failed — see Details)"
    return {"step": step, "output_dir": output_dir, "stats_csv": stats_csv,
            "stats_error": stats_error, "result_json": result_json}


# ========================================
# task="state_transition"
# ========================================
def run_state_transition(job_dir, config, logger):
    import pickle
    import random
    import numpy as np
    import pandas as pd
    from scipy.stats import ranksums
    import statsmodels.stats.multitest as smt

    species_model = config["species_model"]
    if species_model == "mouse":
        # Mouse-Geneformer computes state embeddings internally (no EmbExtractor)
        from geneformer import InSilicoPerturber, InSilicoPerturberStats
    else:
        from geneformer import (EmbExtractor, InSilicoPerturber,
                                InSilicoPerturberStats)

    tokenized_dataset_path = config["tokenized_dataset_path"]
    if not os.path.exists(tokenized_dataset_path):
        raise FileNotFoundError(
            f"Tokenized dataset not found: {tokenized_dataset_path}")
    model_path = os.path.abspath(config["model_path"])
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    emb_output_dir = os.path.join(job_dir, "state_embeddings")
    perturb_output_dir = os.path.join(job_dir, "state_perturbation")
    stats_output_dir = os.path.join(job_dir, "state_transition_stats")
    for d in [emb_output_dir, perturb_output_dir, stats_output_dir]:
        os.makedirs(d, exist_ok=True)

    state_column = config["state_column"]
    start_state = config["start_state"]
    goal_state = config["goal_state"]
    alt_states = config.get("alt_states") or []
    state_num_classes = config["state_num_classes"]
    perturb_type = config["perturb_type"]
    forward_batch_size = config["forward_batch_size"]
    nproc = config["nproc"]
    max_ncells = config.get("max_ncells")
    gene_list = config["gene_list"]
    ensembl_to_symbol = config.get("ensembl_to_symbol") or {}

    cell_states_to_model = {
        "state_key": state_column,
        "start_state": start_state,
        "goal_state": goal_state,
        "alt_states": alt_states,
    }
    all_states = [start_state, goal_state] + alt_states
    filter_all_states = {state_column: all_states}

    # --- Step 1: state embeddings (human only; EmbExtractor runs inside the
    #     worker since state_embs_dict holds torch tensors that can't be
    #     passed between processes) ---
    state_embs_dict = None
    if species_model != "mouse":
        update_status(job_dir, step="Step 1/3: Extracting state embeddings...",
                      progress_pct=8)
        embex = EmbExtractor(
            model_type="CellClassifier",
            num_classes=state_num_classes,
            emb_mode="cls",  # V2 uses cls mode
            filter_data=filter_all_states,
            max_ncells=max_ncells,
            emb_layer=0,  # final layer (per tutorial convention)
            emb_label=None,
            forward_batch_size=forward_batch_size,
            nproc=nproc,
            summary_stat="exact_mean",
            model_version="V2",
        )
        state_embs_dict = embex.get_state_embs(
            cell_states_to_model=cell_states_to_model,
            model_directory=model_path,
            input_data_file=tokenized_dataset_path,
            output_directory=emb_output_dir,
            output_prefix="state_embs"
        )
        logger.info("Extracted state embeddings: %s",
                    list(state_embs_dict.keys()))

        # Move CUDA tensors to CPU for multiprocessing
        cuda_tensors = [k for k, v in state_embs_dict.items()
                        if hasattr(v, "device") and v.device.type == 'cuda']
        for k in cuda_tensors:
            state_embs_dict[k] = state_embs_dict[k].cpu()
        if cuda_tensors:
            logger.info("Moved %d embeddings from CUDA to CPU",
                        len(cuda_tensors))

    def make_perturber(genes_to_perturb):
        if species_model == "mouse":
            return InSilicoPerturber(
                perturb_type=perturb_type,
                perturb_rank_shift=None,  # always None for delete/overexpress
                genes_to_perturb=genes_to_perturb,
                combos=0,
                anchor_gene=None,
                model_type="CellClassifier",
                num_classes=state_num_classes,
                emb_mode="cell",
                cell_emb_style="mean_pool",
                filter_data=filter_all_states,
                cell_states_to_model=cell_states_to_model,
                max_ncells=max_ncells,
                cell_inds_to_perturb="all",
                emb_layer=0,
                forward_batch_size=forward_batch_size,
                nproc=nproc,
            )
        return InSilicoPerturber(
            perturb_type=perturb_type,
            perturb_rank_shift=None,  # always None for delete/overexpress
            genes_to_perturb=genes_to_perturb,
            combos=0,
            anchor_gene=None,
            model_type="CellClassifier",
            num_classes=state_num_classes,
            emb_mode="cls",
            cell_emb_style="mean_pool",
            filter_data=filter_all_states,
            cell_states_to_model=cell_states_to_model,
            state_embs_dict=state_embs_dict,
            max_ncells=max_ncells,
            cell_inds_to_perturb="all",
            emb_layer=0,
            forward_batch_size=forward_batch_size,
            nproc=nproc,
            model_version="V2",
        )

    stats_csv = os.path.join(stats_output_dir, "goal_state_shift.csv")
    n_genes_processed = None

    if gene_list == "all":
        # --- All-genes mode: use Geneformer's standard goal_state_shift stats ---
        update_status(job_dir,
                      step="Step 2/3: Running perturbation for all genes...",
                      progress_pct=20)
        perturber_state = make_perturber("all")
        perturber_state.perturb_data(
            model_directory=model_path,
            input_data_file=tokenized_dataset_path,
            output_directory=perturb_output_dir,
            output_prefix="state_perturbation"
        )

        update_status(job_dir, step="Step 3/3: Calculating statistics...",
                      progress_pct=85)
        ispstats_state = InSilicoPerturberStats(
            mode="goal_state_shift",
            genes_perturbed="all",
            combos=0,
            anchor_gene=None,
            cell_states_to_model=cell_states_to_model
        )
        ispstats_state.get_stats(perturb_output_dir, None, stats_output_dir,
                                 "goal_state_shift")
    else:
        # --- Perturb gene-by-gene → compute FDR from raw cosine similarity ---
        n_genes = len(gene_list)
        n_genes_processed = 0
        logger.info("Processing %d genes individually with FDR calculation",
                    n_genes)

        token_dict_path = token_dict_path_for(species_model)
        with open(token_dict_path, 'rb') as f:
            gene_token_dict = pickle.load(f)

        # Per-gene raw cosine similarity: {gene: {state: [values]}}
        gene_raw_data = {}

        for i, gene in enumerate(gene_list):
            update_status(
                job_dir,
                step=f"Step 2/3: Perturbing gene {i + 1}/{n_genes}: "
                     f"{ensembl_to_symbol.get(gene, gene)}",
                progress_pct=int(15 + 70 * i / n_genes))

            gene_token = gene_token_dict.get(gene)
            if gene_token is None:
                logger.warning("Gene %s not in token dictionary, skipping",
                               gene)
                continue

            gene_perturb_dir = os.path.join(perturb_output_dir, f"gene_{i}")
            os.makedirs(gene_perturb_dir, exist_ok=True)

            perturber_single = make_perturber([gene])
            perturber_single.perturb_data(
                model_directory=model_path,
                input_data_file=tokenized_dataset_path,
                output_directory=gene_perturb_dir,
                output_prefix=f"gene_{i}"
            )
            n_genes_processed += 1

            # Recover per-state cosine similarity from the raw pickle
            gene_raw_data[gene] = {}
            for pkl_file in os.listdir(gene_perturb_dir):
                if pkl_file.endswith("_raw.pickle"):
                    pkl_path = os.path.join(gene_perturb_dir, pkl_file)
                    with open(pkl_path, 'rb') as f:
                        cos_sims_dict = pickle.load(f)

                    # Detect format: mouse uses a tuple key, human uses a
                    # state-name key
                    first_key = next(iter(cos_sims_dict.keys()), None)
                    if first_key and isinstance(first_key, tuple):
                        # Mouse: {(genes, "cell_emb"): [(cos_state1, cos_state2, ...), ...]}
                        possible_states = [start_state, goal_state] + alt_states
                        for key, values in cos_sims_dict.items():
                            if isinstance(key, tuple) and len(key) == 2 \
                                    and key[1] == "cell_emb":
                                for val_tuple in values:
                                    if isinstance(val_tuple, tuple):
                                        for state_idx, state in enumerate(possible_states):
                                            if state_idx < len(val_tuple):
                                                gene_raw_data[gene].setdefault(
                                                    state, []).append(
                                                    val_tuple[state_idx])
                    else:
                        # Human: {state: {(token, "cell_emb"): [values]}}
                        for state in [goal_state] + alt_states:
                            if state in cos_sims_dict:
                                state_data = cos_sims_dict[state]
                                for key, values in state_data.items():
                                    if key[1] == "cell_emb" \
                                            and isinstance(values, list):
                                        gene_raw_data[gene].setdefault(
                                            state, []).extend(values)

        update_status(job_dir, step="Step 3/3: Calculating FDR...",
                      progress_pct=90)

        # FDR calculation matching Geneformer's approach
        # 1. Build the background distribution from all genes
        goal_random_megalist = []
        alt_random_dict = {alt: [] for alt in alt_states}
        for gene, state_data in gene_raw_data.items():
            if goal_state in state_data:
                goal_random_megalist.extend(state_data[goal_state])
            for alt in alt_states:
                if alt in state_data:
                    alt_random_dict[alt].extend(state_data[alt])

        # Downsample if too large (same as Geneformer)
        if len(goal_random_megalist) > 100_000:
            random.seed(42)
            goal_random_megalist = random.sample(goal_random_megalist,
                                                 k=100_000)
        for alt in alt_states:
            if len(alt_random_dict[alt]) > 100_000:
                random.seed(42)
                alt_random_dict[alt] = random.sample(alt_random_dict[alt],
                                                     k=100_000)

        # 2. Per-gene statistics
        results_list = []
        for gene, state_data in gene_raw_data.items():
            result = {
                'Ensembl_ID': gene,
                'Gene_name': ensembl_to_symbol.get(gene, gene),
            }
            if goal_state in state_data and state_data[goal_state]:
                gene_goal_values = state_data[goal_state]
                result['Shift_to_goal_end'] = np.mean(gene_goal_values)
                result['N_Detections'] = len(gene_goal_values)
                if goal_random_megalist:
                    result['Goal_end_vs_random_pval'] = ranksums(
                        goal_random_megalist, gene_goal_values).pvalue
                else:
                    result['Goal_end_vs_random_pval'] = 1.0
            else:
                result['Shift_to_goal_end'] = np.nan
                result['N_Detections'] = 0
                result['Goal_end_vs_random_pval'] = 1.0

            for alt in alt_states:
                if alt in state_data and state_data[alt]:
                    gene_alt_values = state_data[alt]
                    result[f'Shift_to_alt_end_{alt}'] = np.mean(gene_alt_values)
                    if alt_random_dict[alt]:
                        result[f'Alt_end_vs_random_pval_{alt}'] = ranksums(
                            alt_random_dict[alt], gene_alt_values).pvalue
                    else:
                        result[f'Alt_end_vs_random_pval_{alt}'] = 1.0
                else:
                    result[f'Shift_to_alt_end_{alt}'] = np.nan
                    result[f'Alt_end_vs_random_pval_{alt}'] = 1.0

            results_list.append(result)

        combined_df = pd.DataFrame(results_list)

        # 3. FDR (Benjamini-Hochberg)
        if 'Goal_end_vs_random_pval' in combined_df.columns:
            pvals = combined_df['Goal_end_vs_random_pval'].fillna(1.0).tolist()
            _, fdr_values, _, _ = smt.multipletests(pvals, method='fdr_bh')
            combined_df['Goal_end_FDR'] = fdr_values
            combined_df['Sig'] = (combined_df['Goal_end_FDR'] < 0.05).astype(int)

        for alt in alt_states:
            pval_col = f'Alt_end_vs_random_pval_{alt}'
            if pval_col in combined_df.columns:
                pvals = combined_df[pval_col].fillna(1.0).tolist()
                _, fdr_values, _, _ = smt.multipletests(pvals, method='fdr_bh')
                combined_df[f'Alt_end_FDR_{alt}'] = fdr_values

        # Sort by significance, then by shift
        sort_cols = (['Sig', 'Shift_to_goal_end', 'Goal_end_FDR']
                     if 'Sig' in combined_df.columns
                     else ['Shift_to_goal_end'])
        combined_df = combined_df.sort_values(
            by=sort_cols,
            ascending=[False, False, True] if len(sort_cols) == 3 else [False]
        )

        priority_cols = ['Ensembl_ID', 'Gene_name', 'Shift_to_goal_end',
                         'Goal_end_vs_random_pval', 'Goal_end_FDR', 'Sig',
                         'N_Detections']
        other_cols = [c for c in combined_df.columns if c not in priority_cols]
        new_order = [c for c in priority_cols
                     if c in combined_df.columns] + other_cols
        combined_df = combined_df[new_order]

        combined_df.to_csv(stats_csv, index=False)
        logger.info("FDR calculation complete for %d genes", len(combined_df))

    result = {
        "task": "state_transition",
        "stats_output_dir": stats_output_dir,
        "stats_csv": stats_csv if os.path.isfile(stats_csv) else None,
        "n_genes": ("all" if gene_list == "all" else len(gene_list)),
        "n_genes_processed": n_genes_processed,
        "params": {k: config.get(k) for k in
                   ["species_model", "state_column", "start_state",
                    "goal_state", "alt_states", "state_num_classes",
                    "perturb_type", "max_ncells", "forward_batch_size",
                    "nproc"]},
    }
    result_json = write_result(job_dir, result)

    n_disp = "all" if gene_list == "all" else str(len(gene_list))
    return {"step": (f"Complete: {start_state} → {goal_state} "
                     f"({n_disp} genes)"),
            "stats_output_dir": stats_output_dir,
            "stats_csv": result["stats_csv"],
            "result_json": result_json}


def main(job_dir):
    # Read config first, and set up the GPU before torch / geneformer are imported
    with open(os.path.join(job_dir, "config.json")) as f:
        config = json.load(f)

    # Match nvidia-smi GPU numbering (same setting as on the page side)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    gpu_id = config.get("gpu_id")
    if gpu_id is None or gpu_id == "":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # run on CPU
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    log_path = os.path.join(job_dir, "pipeline.log")
    logging.basicConfig(filename=log_path, level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("geneformer_worker")
    logger.info("Worker started: %s (task=%s, species=%s, gpu=%s)",
                job_dir, config.get("task"), config.get("species_model"),
                gpu_id)

    try:
        update_status(job_dir, status="processing", step="Initializing...",
                      started_at=now_iso(), progress_pct=2)

        # Make the species-appropriate vendored Geneformer importable
        setup_geneformer_import(config.get("species_model", "human"))

        task = config.get("task")
        if task == "finetune":
            extras = run_finetune(job_dir, config, logger)
        elif task == "isp":
            extras = run_isp(job_dir, config, logger)
        elif task == "state_transition":
            extras = run_state_transition(job_dir, config, logger)
        else:
            raise ValueError(f"Unknown task: {task!r} "
                             "(expected finetune / isp / state_transition)")

        update_status(job_dir, status="done", progress_pct=100,
                      finished_at=now_iso(), **extras)
        logger.info("Done: %s", extras.get("step"))

    except Exception as e:
        tb = traceback.format_exc()
        logger.error("Fatal error: %s", tb)
        update_status(job_dir, status="error", step="Error",
                      finished_at=now_iso(), error=f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 geneformer_worker.py /path/to/job_dir")
        sys.exit(1)
    main(sys.argv[1])
