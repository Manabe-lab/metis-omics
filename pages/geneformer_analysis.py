"""
Geneformer - In Silico Perturbation & Fine-tuning
Transformer-based foundation model for single-cell transcriptomics
"""

import streamlit as st
import scanpy as sc
import pandas as pd
import numpy as np
import os
import sys
import tempfile
import time

# Ensure GPU order matches nvidia-smi (must be set before importing torch)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import torch
import zipfile
import io
import hashlib
import pickle
from pathlib import Path
from helper_func import clear_old_directories, clear_old_files, check_species_index

st.set_page_config(page_title="Geneformer Analysis", page_icon="🧬", layout="wide")

# ========================================
# Caching functions
# ========================================

@st.cache_data(show_spinner=False)
def load_h5ad_cached(file_path: str, _file_hash: str):
    """Cache h5ad file loading"""
    return sc.read_h5ad(file_path)

@st.cache_resource(show_spinner=False)
def load_geneformer_model(model_path: str):
    """Cache Geneformer model loading"""
    from transformers import BertForMaskedLM
    return BertForMaskedLM.from_pretrained(model_path)

@st.cache_resource(show_spinner=False)
def get_gene_name_to_ensembl_dict(species="human"):
    """Load gene name to Ensembl ID dictionary for case-insensitive lookup.
    Cached to avoid repeated file loading.

    Args:
        species: "human" or "mouse"

    Returns:
        Tuple of (gene_name_dict, case_insensitive_dict)
    """
    import pickle

    if species == "mouse":
        # Mouse-Geneformer gene symbol to Ensembl ID dictionary
        mouse_dict_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                       "geneformer_models/mouse-Geneformer-L12-E20/mouse_dictionaries")
        gene_name_dict_path = os.path.join(mouse_dict_dir, "MLM-re_token_dictionary_v1_GeneSymbol_to_EnsemblID.pkl")
    else:
        # Human Geneformer dictionary (104M)
        geneformer_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                       "geneformer_models/Geneformer/geneformer")
        gene_name_dict_path = os.path.join(geneformer_dir, "gene_name_id_dict_gc104M.pkl")

    if os.path.exists(gene_name_dict_path):
        with open(gene_name_dict_path, 'rb') as f:
            gene_name_dict = pickle.load(f)
        # Create case-insensitive lookup (lowercase key -> original key)
        case_insensitive_dict = {k.lower(): v for k, v in gene_name_dict.items()}
        return gene_name_dict, case_insensitive_dict
    return {}, {}


def get_mouse_dictionary_paths():
    """Get paths to mouse-Geneformer dictionary files.

    Returns:
        Tuple of (token_dict_path, gene_median_path)
    """
    mouse_dict_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                   "geneformer_models/mouse-Geneformer-L12-E20/mouse_dictionaries")
    token_dict_path = os.path.join(mouse_dict_dir, "MLM-re_token_dictionary_v1.pkl")
    gene_median_path = os.path.join(mouse_dict_dir, "mouse_gene_median_dictionary.pkl")
    gene_symbol_path = os.path.join(mouse_dict_dir, "MLM-re_token_dictionary_v1_GeneSymbol_to_EnsemblID.pkl")
    return token_dict_path, gene_median_path, gene_symbol_path


def resolve_gene_names(gene_list, species="human"):
    """Convert gene names/symbols to Ensembl IDs (case-insensitive).

    Args:
        gene_list: List of gene names/symbols or Ensembl IDs
        species: "human" or "mouse"

    Returns:
        Tuple of (resolved Ensembl IDs, unresolved genes, symbol_to_ensembl dict, ensembl_to_symbol dict)
    """
    gene_name_dict, case_insensitive_dict = get_gene_name_to_ensembl_dict(species)

    resolved = []
    unresolved = []
    symbol_to_ensembl = {}  # Track symbol → Ensembl mapping
    ensembl_to_symbol = {}  # Reverse mapping

    # Build reverse dict from gene_name_dict
    for symbol, ensembl in gene_name_dict.items():
        if ensembl not in ensembl_to_symbol:
            ensembl_to_symbol[ensembl] = symbol

    for gene in gene_list:
        gene = gene.strip()
        if not gene:
            continue

        # Check if already Ensembl ID
        if gene.startswith("ENSG") or gene.startswith("ENSMUSG"):
            resolved.append(gene)
            symbol_to_ensembl[gene] = gene  # Ensembl → Ensembl
            continue

        # Try exact match first
        if gene in gene_name_dict:
            ensembl_id = gene_name_dict[gene]
            resolved.append(ensembl_id)
            symbol_to_ensembl[gene] = ensembl_id
            ensembl_to_symbol[ensembl_id] = gene
            continue

        # Try case-insensitive match
        gene_lower = gene.lower()
        if gene_lower in case_insensitive_dict:
            ensembl_id = case_insensitive_dict[gene_lower]
            resolved.append(ensembl_id)
            symbol_to_ensembl[gene] = ensembl_id
            ensembl_to_symbol[ensembl_id] = gene
            continue

        # Not found
        unresolved.append(gene)

    return resolved, unresolved, symbol_to_ensembl, ensembl_to_symbol


def get_file_hash(file_path: str) -> str:
    """Get MD5 hash of file for cache key"""
    if not os.path.exists(file_path):
        return ""
    with open(file_path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

def prepare_h5ad_for_geneformer(adata, species="human", cell_type_column=None):
    """Prepare h5ad data for Geneformer tokenization.

    Requirements:
    - var must have 'ensembl_id' column
    - obs must have 'n_counts' column
    - obs should have 'cell_type' column (optional but recommended)

    Args:
        adata: AnnData object
        species: "human" or "mouse"
        cell_type_column: Column name for cell type annotation (None for auto-detect)
    """
    import pickle

    # Add n_counts if missing
    if 'n_counts' not in adata.obs.columns:
        if hasattr(adata.X, 'toarray'):
            adata.obs['n_counts'] = np.array(adata.X.sum(axis=1)).flatten()
        else:
            adata.obs['n_counts'] = np.array(adata.X.sum(axis=1)).flatten()

    # Add ensembl_id if missing
    if 'ensembl_id' not in adata.var.columns:
        # Get species-specific gene name to Ensembl ID dictionary
        gene_name_dict, case_insensitive_dict = get_gene_name_to_ensembl_dict(species)

        if gene_name_dict:
            # Map gene names to Ensembl IDs
            ensembl_ids = []
            ensembl_prefix = "ENSMUSG" if species == "mouse" else "ENSG"
            for gene in adata.var_names:
                if gene in gene_name_dict:
                    ensembl_ids.append(gene_name_dict[gene])
                elif gene.lower() in case_insensitive_dict:
                    ensembl_ids.append(case_insensitive_dict[gene.lower()])
                elif gene.startswith("ENSG") or gene.startswith("ENSMUSG"):
                    ensembl_ids.append(gene)  # Already Ensembl ID
                else:
                    ensembl_ids.append("")  # Unknown

            adata.var['ensembl_id'] = ensembl_ids
        else:
            # If no mapping dict, assume gene names are already Ensembl IDs or will be handled
            adata.var['ensembl_id'] = adata.var_names.tolist()

    # Add cell_type column from specified column
    if cell_type_column and cell_type_column in adata.obs.columns:
        adata.obs['cell_type'] = adata.obs[cell_type_column].astype(str)
    elif 'cell_type' not in adata.obs.columns:
        # Fallback: use "unknown" if no column specified
        adata.obs['cell_type'] = "unknown"

    # Add cell_id from obs_names (cell barcodes)
    adata.obs['cell_id'] = adata.obs_names.astype(str)

    return adata


@st.cache_data(show_spinner=False)
def tokenize_data_cached(
    input_h5ad_path: str,
    _input_hash: str,
    output_dir: str,
    output_prefix: str,
    species: str = "human",
    nproc: int = 4,
    metadata_columns: list = None,
    model_input_size: int = 2048
) -> str:
    """Cache tokenization results

    Args:
        input_h5ad_path: Path to h5ad file
        _input_hash: Hash for cache key
        output_dir: Output directory for tokenized data
        output_prefix: Prefix for output files
        species: "human" or "mouse"
        nproc: Number of processes
        metadata_columns: List of metadata columns to preserve (e.g., ["cell_type", "disease"])
        model_input_size: Max input size for tokenizer (2048 or 4096, Human only)
    """
    import sys
    import shutil
    import importlib

    # Clear any cached geneformer module to ensure correct version is loaded
    # This is necessary because mouse and human Geneformer have different interfaces
    modules_to_remove = [key for key in sys.modules.keys() if key.startswith('geneformer')]
    for mod in modules_to_remove:
        del sys.modules[mod]

    # Use species-specific Geneformer package
    if species == "mouse":
        # Use Mouse-Geneformer
        mouse_geneformer_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                              "geneformer_models/mouse-Geneformer-L12-E20")
        # Remove human path if present, add mouse path at front
        human_geneformer_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                              "geneformer_models/Geneformer")
        if human_geneformer_path in sys.path:
            sys.path.remove(human_geneformer_path)
        if mouse_geneformer_path not in sys.path:
            sys.path.insert(0, mouse_geneformer_path)
        from geneformer import TranscriptomeTokenizer as MouseTokenizer
        TokenizerClass = MouseTokenizer
    else:
        # Use Human Geneformer
        geneformer_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                        "geneformer_models/Geneformer")
        # Remove mouse path if present, add human path at front
        mouse_geneformer_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                              "geneformer_models/mouse-Geneformer-L12-E20")
        if mouse_geneformer_path in sys.path:
            sys.path.remove(mouse_geneformer_path)
        if geneformer_path not in sys.path:
            sys.path.insert(0, geneformer_path)
        from geneformer import TranscriptomeTokenizer
        TokenizerClass = TranscriptomeTokenizer

    # Create input directory with h5ad
    input_data_dir = os.path.join(os.path.dirname(output_dir), "input_data_cache")
    os.makedirs(input_data_dir, exist_ok=True)

    # Load, prepare, and save h5ad
    adata = sc.read_h5ad(input_h5ad_path)
    adata = prepare_h5ad_for_geneformer(adata, species, None)  # No specific cell_type_column

    # Log gene name conversion stats
    if 'ensembl_id' in adata.var.columns:
        valid_ensembl = sum(1 for x in adata.var['ensembl_id'] if x and (x.startswith('ENSG') or x.startswith('ENSMUSG')))
        print(f"[Geneformer] Gene name conversion: {valid_ensembl}/{adata.n_vars} genes mapped to Ensembl IDs ({100*valid_ensembl/adata.n_vars:.1f}%)")
        if valid_ensembl == 0:
            raise ValueError(f"No genes could be mapped to Ensembl IDs for species '{species}'. "
                           f"Check if gene names are in the correct format.")

    dest_h5ad = os.path.join(input_data_dir, "data.h5ad")
    adata.write_h5ad(dest_h5ad)

    # Clean output directory
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # Build custom attribute dictionary from metadata_columns
    # Always include cell_id for tracking
    custom_attr_dict = {"cell_id": "cell_id"}
    if metadata_columns:
        for col in metadata_columns:
            if col in adata.obs.columns:
                custom_attr_dict[col] = col

    # Configure tokenizer based on species
    if species == "mouse":
        # Mouse-Geneformer tokenizer (doesn't accept model_input_size/special_token)
        tokenizer = TokenizerClass(
            custom_attr_name_dict=custom_attr_dict,
            nproc=nproc,
        )
    else:
        # Human Geneformer tokenizer
        # model_input_size: 2048 (memory-efficient) or 4096 (V2 tutorial default)
        tokenizer = TokenizerClass(
            custom_attr_name_dict=custom_attr_dict,
            nproc=nproc,
            model_input_size=model_input_size,
            special_token=True,
        )

    tokenizer.tokenize_data(
        input_data_dir,
        output_dir,
        output_prefix,
        file_format="h5ad"
    )

    # Handle different output naming conventions
    expected_path = os.path.join(output_dir, f"{output_prefix}.dataset")
    numbered_path = os.path.join(output_dir, f"{output_prefix}_0.dataset")

    # Mouse-Geneformer creates numbered files (e.g., geneformer_0.dataset)
    if not os.path.exists(expected_path) and os.path.exists(numbered_path):
        # Rename to expected format
        os.rename(numbered_path, expected_path)

    # Check if tokenized dataset exists
    if not os.path.exists(expected_path):
        # List what was created
        created_files = os.listdir(output_dir) if os.path.exists(output_dir) else []
        raise ValueError(f"Tokenization did not produce expected output. "
                        f"Expected: {expected_path}. "
                        f"Created files: {created_files}. "
                        f"This may indicate no genes matched the token dictionary.")

    # Filter out cells with empty or very short input_ids (< 10 tokens)
    from datasets import load_from_disk
    import shutil

    # Check if dataset has actual data files
    dataset_files = os.listdir(expected_path)
    arrow_files = [f for f in dataset_files if f.endswith('.arrow')]
    if not arrow_files:
        raise ValueError(f"Tokenized dataset is empty (no arrow files). "
                        f"Files found: {dataset_files}. "
                        f"This may indicate gene names don't match the token dictionary.")

    dataset = load_from_disk(expected_path)
    original_count = len(dataset)

    # Filter cells with at least 10 tokens (minimum for meaningful embedding)
    # Use single process to avoid multiprocessing issues
    dataset = dataset.filter(lambda x: len(x['input_ids']) >= 10)
    filtered_count = len(dataset)

    if filtered_count < original_count:
        print(f"Filtered {original_count - filtered_count} cells with < 10 tokens (kept {filtered_count}/{original_count})")

    if filtered_count == 0:
        raise ValueError("No cells remained after filtering. Check if gene names match the token dictionary.")

    # Save filtered dataset to temp path, then replace original
    if filtered_count < original_count:
        temp_filtered_path = expected_path + "_filtered"
        dataset.save_to_disk(temp_filtered_path)
        shutil.rmtree(expected_path)
        os.rename(temp_filtered_path, expected_path)

    # Return both path and filter info (to avoid caching issues with session_state)
    return expected_path, {
        'original': original_count,
        'filtered': filtered_count,
        'removed': original_count - filtered_count
    }

st.title("🧬 Geneformer Analysis")
st.markdown("""
[Geneformer](https://huggingface.co/ctheodoris/Geneformer) is a transformer-based foundation model
for single-cell transcriptomics (Theodoris et al., Nature 2023).
""")

# Model paths
# Note: NVIDIA's HF Hub model (nvidia/geneformer_V2_316M) has safetensors/transformers
# compatibility issues. Use the standard V2 models which have identical weights.
GENEFORMER_MODELS = {
    "human": {
        "V2-316M (default)": "geneformer_models/Geneformer-human/Geneformer-V2-316M",
        "V2-104M (lighter)": "geneformer_models/Geneformer-human/Geneformer-V2-104M",
    },
    "mouse": {
        "mouse-Geneformer-L12-E20": "geneformer_models/mouse-Geneformer-L12-E20",
    }
}

def resolve_model_path(model_rel_path: str, base_dir: str) -> str:
    """Resolve model path - handles both local paths and Hugging Face Hub models.

    Args:
        model_rel_path: Relative path or 'hf://org/model' for Hub models
        base_dir: Base directory for local models

    Returns:
        Resolved path (local) or Hub model ID
    """
    if model_rel_path.startswith("hf://"):
        # Hugging Face Hub model - return the model ID
        return model_rel_path[5:]  # Remove 'hf://' prefix
    else:
        # Local model
        return os.path.join(base_dir, model_rel_path)

# Check GPU availability and get list of compatible devices
@st.cache_resource(show_spinner=False)
def get_available_gpus():
    """Get list of available CUDA GPUs using nvidia-smi (avoids PyTorch CUDA initialization)"""
    import subprocess

    try:
        # Use nvidia-smi to get GPU info without initializing PyTorch CUDA
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,name,memory.total', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode != 0:
            return [], "nvidia-smi failed"

        gpu_list = []
        for line in result.stdout.strip().split('\n'):
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 3:
                idx = int(parts[0])
                name = parts[1]
                mem_mb = float(parts[2])
                mem_gb = mem_mb / 1024
                gpu_info = f"GPU {idx}: {name} ({mem_gb:.1f}GB)"
                gpu_list.append((idx, gpu_info))

        if not gpu_list:
            return [], "No CUDA GPUs found"

        return gpu_list, None

    except FileNotFoundError:
        return [], "nvidia-smi not found (CUDA not installed?)"
    except Exception as e:
        return [], f"GPU detection error: {e}"


@st.cache_data(show_spinner=False, ttl=5)
def list_finetuned_models(finetuned_dir: str, _mtime_check: float = None):
    """List available fine-tuned models in directory (cached with short TTL)"""
    if not os.path.exists(finetuned_dir):
        return []
    return [d for d in os.listdir(finetuned_dir)
            if os.path.isdir(os.path.join(finetuned_dir, d))]


@st.cache_data(show_spinner=False)
def get_column_unique_values(values_tuple: tuple) -> list:
    """Get sorted unique values from a column (cached via tuple conversion)"""
    return sorted(set(values_tuple))


@st.cache_data(show_spinner=False)
def get_column_value_counts(values_tuple: tuple) -> pd.Series:
    """Get value counts from a column (cached via tuple conversion)"""
    return pd.Series(values_tuple).value_counts()


def extract_model_zip_cached(uploaded_file, extract_dir: str, session_key: str) -> str:
    """
    Extract ZIP file only if it's new (based on file name).
    Returns the model path or None if not found.
    """
    # Check if we've already extracted this file (by name - fast check)
    name_key = f"{session_key}_name"
    path_key = f"{session_key}_path"

    if (st.session_state.get(name_key) == uploaded_file.name and
        st.session_state.get(path_key) and
        os.path.exists(st.session_state[path_key])):
        # Already extracted, return cached path
        return st.session_state[path_key]

    # New file - extract
    if os.path.exists(extract_dir):
        import shutil
        shutil.rmtree(extract_dir)
    os.makedirs(extract_dir, exist_ok=True)

    with zipfile.ZipFile(io.BytesIO(uploaded_file.getvalue()), 'r') as zf:
        zf.extractall(extract_dir)

    # Find model directory
    model_path = None
    if os.path.exists(os.path.join(extract_dir, "config.json")):
        model_path = extract_dir
    else:
        subdirs = [d for d in os.listdir(extract_dir)
                  if os.path.isdir(os.path.join(extract_dir, d))]
        for subdir in subdirs:
            subdir_path = os.path.join(extract_dir, subdir)
            if os.path.exists(os.path.join(subdir_path, "config.json")):
                model_path = subdir_path
                break
            # Also check ksplit subdirectories
            ksplit_path = os.path.join(subdir_path, "ksplit1")
            if os.path.exists(ksplit_path) and os.path.exists(os.path.join(ksplit_path, "config.json")):
                model_path = ksplit_path
                break

    # Cache the result
    st.session_state[name_key] = uploaded_file.name
    st.session_state[path_key] = model_path

    return model_path


available_gpus, gpu_error = get_available_gpus()

# GPU selection UI
if gpu_error:
    st.warning(f"🖥️ {gpu_error}")
    device = "cpu"
    CUDA_DEVICE_ID = None
    use_multi_gpu = False
elif len(available_gpus) == 1:
    # Single GPU - use it automatically
    CUDA_DEVICE_ID, gpu_info = available_gpus[0]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(CUDA_DEVICE_ID)
    device = "cuda"
    use_multi_gpu = False
    st.info(f"🖥️ {gpu_info}")
else:
    # Multiple GPUs available - select single GPU only
    gpu_options = {info: str(idx) for idx, info in available_gpus}

    selected_gpu = st.selectbox(
        "🖥️ Select GPU",
        options=list(gpu_options.keys()),
        index=0,
        key="geneformer_gpu_select"
    )

    selected_ids = gpu_options[selected_gpu]
    os.environ["CUDA_VISIBLE_DEVICES"] = selected_ids
    device = "cuda"
    st.info(f"🖥️ Using {selected_gpu}")

# Initialize session state
if "geneformer_temp_dir" not in st.session_state:
    geneformer_temp_dir = os.path.join("temp", f"geneformer_{round(time.time())}")
    os.makedirs("temp", exist_ok=True)
    clear_old_directories("temp")
    clear_old_files("temp")
    os.makedirs(geneformer_temp_dir, exist_ok=True)
    st.session_state.geneformer_temp_dir = geneformer_temp_dir
else:
    geneformer_temp_dir = st.session_state.geneformer_temp_dir

# Initialize other session states
for key in ["geneformer_complete", "geneformer_finetune_complete"]:
    if key not in st.session_state:
        st.session_state[key] = False

# Initialize fine-tuning related session states
if "geneformer_finetune_classifier_type" not in st.session_state:
    st.session_state.geneformer_finetune_classifier_type = "cell"

# Initialize data preparation session states
if "geneformer_data_prepared" not in st.session_state:
    st.session_state.geneformer_data_prepared = False

# ========================================
# Main tabs
# ========================================
tab0, tab1, tab2, tab3, tab4 = st.tabs(["⚙️ Data Preparation", "🎯 Fine-tuning", "📊 Prediction", "🔬 In Silico Perturbation", "🔄 State Transition"])

# ========================================
# TAB 0: Data Preparation
# ========================================
with tab0:
    st.header("Data Preparation")
    st.markdown("""
    Upload your h5ad file and tokenize it for Geneformer analysis.
    The tokenized data will be shared across all analysis tabs.
    """)

    # File upload
    uploaded_h5ad_prep = st.file_uploader(
        "Upload h5ad file",
        type=['h5ad'],
        key="geneformer_h5ad_prep",
        help="AnnData h5ad file with single-cell RNA-seq data"
    )

    if uploaded_h5ad_prep is not None:
        st.success("✓ File uploaded")

        # Load and preview data
        if ("geneformer_adata_prep" not in st.session_state or
            st.session_state.get("geneformer_uploaded_file_prep") != uploaded_h5ad_prep.name):

            with st.spinner("Reading file..."):
                temp_h5ad_path = os.path.join(geneformer_temp_dir, "input_prep.h5ad")
                with open(temp_h5ad_path, "wb") as f:
                    f.write(uploaded_h5ad_prep.read())

                # Use cached loading
                file_hash = get_file_hash(temp_h5ad_path)
                adata = load_h5ad_cached(temp_h5ad_path, file_hash)
                gene_list = adata.var_names.tolist()
                detected_species_idx = check_species_index(gene_list)
                ensembl_count = sum(1 for g in gene_list if g.startswith("ENSG") or g.startswith("ENSMUSG"))
                has_ensembl = ensembl_count > len(gene_list) * 0.5

                st.session_state.geneformer_adata_prep = adata
                st.session_state.geneformer_uploaded_file_prep = uploaded_h5ad_prep.name
                st.session_state.geneformer_h5ad_path_prep = temp_h5ad_path
                st.session_state.geneformer_prep_species_idx = detected_species_idx
                st.session_state.geneformer_prep_has_ensembl = has_ensembl
                st.session_state.geneformer_prep_ensembl_ratio = ensembl_count / len(gene_list) if gene_list else 0
                # Reset prepared state when new file is uploaded
                st.session_state.geneformer_data_prepared = False

        adata = st.session_state.geneformer_adata_prep
        detected_species_idx = st.session_state.geneformer_prep_species_idx
        has_ensembl = st.session_state.geneformer_prep_has_ensembl

        # Cache for Data Preparation tab column data (avoids hashing large tuples)
        if "geneformer_prep_col_cache" not in st.session_state:
            st.session_state.geneformer_prep_col_cache = {}
        prep_cache = st.session_state.geneformer_prep_col_cache

        def get_prep_cached_unique_values(col_name, data=None):
            """Get unique values for a column, cached in session state"""
            data_obj = data if data is not None else adata
            key = f"unique_{col_name}_{id(data_obj)}"
            if key not in prep_cache:
                values = data_obj.obs[col_name].astype(str).unique()
                prep_cache[key] = sorted(values.tolist())
            return prep_cache[key]

        def get_prep_cached_value_counts(col_name, data=None):
            """Get value counts for a column, cached in session state"""
            data_obj = data if data is not None else adata
            key = f"counts_{col_name}_{id(data_obj)}"
            if key not in prep_cache:
                prep_cache[key] = data_obj.obs[col_name].astype(str).value_counts()
            return prep_cache[key]

        # Display data info
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Cells", adata.n_obs)
        with col2:
            st.metric("Genes", adata.n_vars)
        with col3:
            detected = "Human" if detected_species_idx == 1 else "Mouse"
            st.metric("Detected Species", detected)
        with col4:
            ensembl_status = "✓ Ensembl" if has_ensembl else "⚠️ Symbol"
            st.metric("Gene ID", ensembl_status)

        if not has_ensembl:
            st.warning("Ensembl IDs are recommended. Symbol to Ensembl conversion may be needed.")

        # Show available columns
        st.subheader("Available metadata columns")
        obs_cols = list(adata.obs.columns)

        if len(obs_cols) > 0:
            col_info = []
            for col in obs_cols:
                n_unique = adata.obs[col].nunique()
                col_info.append({"Column": col, "Unique values": n_unique, "Type": str(adata.obs[col].dtype)})
            st.dataframe(pd.DataFrame(col_info), hide_index=True)

        st.divider()

        # ========================================
        # Data Layer Selection for Raw Counts
        # ========================================
        st.subheader("📊 Raw Counts Layer Selection")
        st.markdown("""
        **Geneformer uses raw counts.** Do not use normalized data.

        If `.X` contains normalized data, select a layer that contains raw counts.
        """)

        # Show current .X info
        with st.expander("📋 Current data info", expanded=True):
            col1, col2 = st.columns(2)

            with col1:
                # .X stats
                if hasattr(adata.X, 'toarray'):
                    X_sample = adata.X[:100, :100].toarray()
                else:
                    X_sample = adata.X[:100, :100]

                x_max = float(X_sample.max())
                x_min = float(X_sample.min())
                x_mean = float(X_sample.mean())
                x_has_decimals = np.any((X_sample > 0) & (X_sample != X_sample.astype(int)))

                st.markdown("**adata.X (current):**")
                st.text(f"  Max: {x_max:.2f}, Min: {x_min:.2f}, Mean: {x_mean:.2f}")
                st.text(f"  Has decimals: {x_has_decimals}")

                if x_max < 50 or x_has_decimals:
                    st.warning(".X may be normalized/log-transformed")
                else:
                    st.success(".X likely contains raw counts")

            with col2:
                # Available layers
                st.markdown("**Available layers:**")
                if adata.layers:
                    for layer_name in adata.layers.keys():
                        layer_shape = adata.layers[layer_name].shape
                        layer_type = type(adata.layers[layer_name]).__name__
                        st.text(f"  • {layer_name} ({layer_type})")
                else:
                    st.text("  • No layers")

                if hasattr(adata, 'raw') and adata.raw is not None:
                    st.text(f"  • raw.X available")

        # Create layer selection options
        layer_options = ["adata.X (use as-is)"]
        if hasattr(adata, 'raw') and adata.raw is not None:
            layer_options.append("adata.raw.X")
        if adata.layers:
            for layer_name in adata.layers.keys():
                layer_options.append(f"adata.layers['{layer_name}']")

        selected_raw_layer = st.selectbox(
            "Select raw counts source:",
            options=layer_options,
            index=0,
            key="geneformer_raw_layer_selection",
            help="Select the layer containing raw counts for Geneformer tokenization"
        )

        # Show warning if normalized data might be selected
        if selected_raw_layer == "adata.X (use as-is)" and (x_max < 50 or x_has_decimals):
            st.warning("""
            **Warning:** The current .X may contain normalized data.
            Geneformer requires **raw counts**.
            If `adata.layers['counts']` or `adata.raw.X` is available, please select that instead.
            """)

        # Store selection in session state
        st.session_state.geneformer_selected_raw_layer = selected_raw_layer

        st.divider()

        # ========================================
        # Step 1: Optional Subsetting
        # ========================================
        st.subheader("Step 1: Data Subsetting (Optional)")
        st.markdown("""
        You can extract only the necessary subset from large datasets.
        If you skip subsetting, the entire dataset will be used for tokenization.
        """)

        do_subset = st.checkbox(
            "Subset data before tokenization",
            value=False,
            key="geneformer_do_subset",
            help="Filter data by specific column values"
        )

        # Track the working adata (original or subsetted)
        adata_working = adata

        if do_subset:
            subset_col = st.selectbox(
                "Subset by column",
                options=obs_cols,
                index=0,
                key="geneformer_subset_col",
                help="Filter data by values in this column"
            )

            if subset_col:
                # Use cached function for unique values
                available_values = get_prep_cached_unique_values(subset_col)
                selected_values = st.multiselect(
                    f"Select values to keep (from {subset_col})",
                    options=available_values,
                    default=available_values[:3] if len(available_values) >= 3 else available_values,
                    key="geneformer_subset_values",
                    help="Use only cells with selected values"
                )

                if selected_values:
                    # Create subsetted adata
                    mask = adata.obs[subset_col].astype(str).isin(selected_values)
                    adata_working = adata[mask].copy()
                    st.info(f"Subsetted: {adata_working.n_obs} / {adata.n_obs} cells ({len(selected_values)} values from {subset_col})")
                else:
                    st.warning("Please select at least one value")
                    adata_working = adata

        st.divider()

        # ========================================
        # Step 2: Tokenization Settings (Form)
        # ========================================
        st.subheader("Step 2: Tokenization Settings")

        # Get columns from working adata (needed for form defaults)
        obs_cols_working = list(adata_working.obs.columns)

        with st.form("geneformer_tokenization_form"):
            col1, col2, col3 = st.columns(3)
            with col1:
                species_prep = st.selectbox(
                    "Species",
                    ["mouse", "human"],
                    index=0 if detected_species_idx == 0 else 1,
                    key="geneformer_species_prep",
                    help="Select species for tokenization"
                )

            with col2:
                # Model input size option (Human only, Mouse uses fixed size)
                model_input_size_prep = st.selectbox(
                    "Model input size",
                    [2048, 4096],
                    index=0,  # Default to 2048 (memory-efficient)
                    key="geneformer_model_input_size_prep",
                    help="2048: Memory-efficient (16GB GPU recommended), 4096: V2 tutorial setting (requires more memory)"
                )

            with col3:
                nproc_prep = st.number_input(
                    "Number of processes",
                    min_value=1,
                    max_value=16,
                    value=4,
                    key="geneformer_nproc_prep"
                )

            # Cell type column (required, used for Fine-tuning/ISP/State Transition)
            cell_type_col_prep = st.selectbox(
                "Cell type column (required)",
                options=obs_cols_working,
                index=0,
                key="geneformer_cell_type_col_prep",
                help="Main column used for Fine-tuning, ISP, and State Transition"
            )

            # Additional metadata columns (optional)
            other_cols = [c for c in obs_cols_working if c != obs_cols_working[0]]
            additional_metadata_cols = st.multiselect(
                "Additional metadata columns (optional)",
                options=other_cols,
                default=[],
                key="geneformer_additional_metadata_cols",
                help="Additional metadata columns to preserve (can be used in State Transition)"
            )

            submit_tokenize = st.form_submit_button("🚀 Tokenize Data", type="primary")

        if submit_tokenize:
            # Combine cell type column and additional columns
            metadata_cols_to_save = [cell_type_col_prep] + [c for c in additional_metadata_cols if c != cell_type_col_prep]

            # Always clear tokenization cache to ensure fresh results
            tokenize_data_cached.clear()

            with st.spinner("Tokenizing..."):
                try:
                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    status_text.text("Preparing data...")
                    progress_bar.progress(10)

                    # Prepare directories
                    tokenized_dir_prep = os.path.join(geneformer_temp_dir, "tokenized_shared")
                    os.makedirs(tokenized_dir_prep, exist_ok=True)

                    # Get selected raw layer
                    selected_raw_layer = st.session_state.get("geneformer_selected_raw_layer", "adata.X (use as-is)")

                    # Copy selected layer to .X if needed
                    if selected_raw_layer != "adata.X (use as-is)":
                        status_text.text(f"Copying {selected_raw_layer} to .X...")
                        if selected_raw_layer == "adata.raw.X":
                            adata_working.X = adata_working.raw.X.copy()
                            st.info(f"✓ Copied adata.raw.X to .X")
                        elif "adata.layers['" in selected_raw_layer:
                            layer_name = selected_raw_layer.split("'")[1]
                            adata_working.X = adata_working.layers[layer_name].copy()
                            st.info(f"✓ Copied adata.layers['{layer_name}'] to .X")

                    # Always save working adata to temp file (with correct .X)
                    status_text.text("Saving prepared data...")
                    prepared_h5ad_path = os.path.join(geneformer_temp_dir, "input_prepared.h5ad")
                    adata_working.write_h5ad(prepared_h5ad_path)
                    input_path_for_tokenize = prepared_h5ad_path

                    # Get input hash
                    input_hash_prep = get_file_hash(input_path_for_tokenize)

                    status_text.text("Tokenizing...")
                    progress_bar.progress(30)

                    # Tokenize with selected metadata columns
                    tokenized_path, filter_info = tokenize_data_cached(
                        input_h5ad_path=input_path_for_tokenize,
                        _input_hash=input_hash_prep,
                        output_dir=tokenized_dir_prep,
                        output_prefix="geneformer",
                        species=species_prep,
                        nproc=nproc_prep,
                        metadata_columns=metadata_cols_to_save,
                        model_input_size=model_input_size_prep if species_prep == "human" else 2048
                    )

                    progress_bar.progress(100)
                    status_text.text("Complete!")

                    # Store in session state
                    st.session_state.geneformer_tokenized_path = tokenized_path
                    st.session_state.geneformer_prep_species = species_prep
                    st.session_state.geneformer_prep_model_input_size = model_input_size_prep if species_prep == "human" else 2048
                    st.session_state.geneformer_prep_metadata_cols = metadata_cols_to_save
                    st.session_state.geneformer_prep_cell_type_col = cell_type_col_prep  # Cell type column name
                    st.session_state.geneformer_prep_nproc = nproc_prep
                    st.session_state.geneformer_data_prepared = True
                    st.session_state.geneformer_prep_filter_info = filter_info
                    st.session_state.geneformer_adata_working = adata_working  # Store working adata

                    # Pre-compute unique values for all metadata columns (avoid computing on tab switch)
                    precomputed_unique_values = {}
                    for col in metadata_cols_to_save:
                        values = adata_working.obs[col].astype(str).unique()
                        precomputed_unique_values[col] = sorted(values.tolist())
                    st.session_state.geneformer_prep_unique_values = precomputed_unique_values
                    st.session_state.geneformer_state_col_cache = {}  # Clear column cache for State Transition tab

                    # Display results
                    if filter_info['removed'] > 0:
                        st.warning(f"⚠️ Filtered {filter_info['removed']} cells with < 10 tokens. Remaining: {filter_info['filtered']}/{filter_info['original']} cells")
                    else:
                        st.success(f"✅ All {filter_info['original']} cells have ≥ 10 tokens")

                    st.success("✅ Data prepared! You can now use the other tabs for analysis.")
                    st.rerun()

                except Exception as e:
                    st.error(f"Error during tokenization: {e}")
                    import traceback
                    st.code(traceback.format_exc())

        # Show current status
        if st.session_state.geneformer_data_prepared:
            st.divider()
            st.success("✅ Data is prepared and ready for analysis")
            st.write(f"**Species:** {st.session_state.geneformer_prep_species}")
            st.write(f"**Metadata columns:** {', '.join(st.session_state.geneformer_prep_metadata_cols)}")
            if 'geneformer_adata_working' in st.session_state:
                st.write(f"**Cells:** {st.session_state.geneformer_adata_working.n_obs}")

            # Next steps guidance
            st.divider()
            st.subheader("📋 Next Steps")
            st.markdown("""
            **Recommended workflow (Tutorial approach):**

            1. **Fine-tuning** tab
               - Train classifiers using saved metadata columns
               - Single-task: 1 column (e.g., disease)
               - Multi-task: Multiple columns (e.g., cell_type + disease)

            2. **In Silico Perturbation** or **State Transition**
               - State-specific perturbation analysis using fine-tuned model
               - Identify genes that promote specific state transitions

            **Note:** In Silico Perturbation is recommended with a fine-tuned model (see Tutorial)
            """)
    else:
        st.info("👆 Upload an h5ad file to begin")

# ========================================
# TAB 3: In Silico Perturbation
# ========================================
with tab3:
    st.header("In Silico Perturbation")
    st.markdown("""
    Simulation of gene knockout/overexpression.

    **Recommended:** Use a fine-tuned model for state-specific perturbation analysis (Tutorial approach).
    Identify genes that promote transition to specific states (e.g., DCM to NF).
    """)

    # Data source selection
    data_source_isp = st.radio(
        "Data source:",
        ["Use prepared data", "Upload new data"],
        horizontal=True,
        key="isp_data_source",
        help="Use prepared data from Data Preparation tab or upload new data"
    )

    data_ready_isp = False
    adata_isp = None
    species_isp = None
    tokenized_path_isp = None
    detected_species_idx_isp = 0
    has_ensembl_isp = True

    if data_source_isp == "Use prepared data":
        if st.session_state.geneformer_data_prepared:
            adata_isp = st.session_state.geneformer_adata_working
            species_isp = st.session_state.geneformer_prep_species
            tokenized_path_isp = st.session_state.geneformer_tokenized_path
            detected_species_idx_isp = 0 if species_isp == "mouse" else 1
            has_ensembl_isp = st.session_state.get('geneformer_prep_has_ensembl', True)
            data_ready_isp = True

            # Set for compatibility with code that uses geneformer_adata_perturb
            st.session_state.geneformer_adata_perturb = adata_isp

            st.success(f"✓ Using prepared data ({adata_isp.n_obs} cells)")

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Cells", adata_isp.n_obs)
            with col2:
                st.metric("Genes", adata_isp.n_vars)
            with col3:
                st.metric("Species", species_isp.capitalize())
            with col4:
                ensembl_status = "✓ Ensembl" if has_ensembl_isp else "⚠️ Symbol"
                st.metric("Gene ID", ensembl_status)

            # Store info for compatibility with existing code
            info = {
                'n_cells': adata_isp.n_obs,
                'n_genes': adata_isp.n_vars,
                'obs_columns': list(adata_isp.obs.columns),
                'detected_species_idx': detected_species_idx_isp,
                'has_ensembl': has_ensembl_isp
            }
        else:
            st.warning("⚠️ No prepared data. Please prepare data in the Data Preparation tab first.")
    else:
        # File upload for perturbation
        uploaded_h5ad_perturb = st.file_uploader(
            "Upload h5ad file",
            type=['h5ad'],
            key="geneformer_h5ad_perturb",
            help="AnnData h5ad file with single-cell RNA-seq data"
        )

        if uploaded_h5ad_perturb is not None:
            st.success("✓ File uploaded")

            # Load and preview data
            if ("geneformer_adata_info" not in st.session_state or
                st.session_state.get("geneformer_uploaded_file_perturb") != uploaded_h5ad_perturb.name):

                with st.spinner("Reading file (cached if unchanged)..."):
                    temp_h5ad_path = os.path.join(geneformer_temp_dir, "input_perturb.h5ad")
                    with open(temp_h5ad_path, "wb") as f:
                        f.write(uploaded_h5ad_perturb.read())

                    # Use cached loading
                    file_hash = get_file_hash(temp_h5ad_path)
                    adata = load_h5ad_cached(temp_h5ad_path, file_hash)
                    gene_list = adata.var_names.tolist()
                    detected_species_idx = check_species_index(gene_list)
                    ensembl_count = sum(1 for g in gene_list if g.startswith("ENSG") or g.startswith("ENSMUSG"))
                    has_ensembl = ensembl_count > len(gene_list) * 0.5

                    st.session_state.geneformer_adata_info = {
                        'n_cells': adata.n_obs,
                        'n_genes': adata.n_vars,
                        'obs_columns': list(adata.obs.columns),
                        'gene_sample': gene_list[:10],
                        'detected_species_idx': detected_species_idx,
                        'has_ensembl': has_ensembl,
                        'ensembl_ratio': ensembl_count / len(gene_list)
                    }
                    st.session_state.geneformer_uploaded_file_perturb = uploaded_h5ad_perturb.name
                    st.session_state.geneformer_h5ad_path_perturb = temp_h5ad_path
                    st.session_state.geneformer_adata_perturb = adata

            info = st.session_state.geneformer_adata_info
            adata_isp = st.session_state.geneformer_adata_perturb
            data_ready_isp = True
            tokenized_path_isp = None  # Will tokenize on submit

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Cells", info['n_cells'])
            with col2:
                st.metric("Genes", info['n_genes'])
            with col3:
                detected = "Human" if info['detected_species_idx'] == 1 else "Mouse"
                st.metric("Species", detected)
            with col4:
                ensembl_status = "✓ Ensembl" if info['has_ensembl'] else "⚠️ Symbol"
                st.metric("Gene ID", ensembl_status)

            if not info['has_ensembl']:
                st.warning("Ensembl IDs are recommended. Symbol to Ensembl conversion may be needed.")

    # Perturbation settings (only if data is ready)
    if data_ready_isp:
        # Use pre-computed unique values from Data Preparation when available
        precomputed_unique_values_isp = st.session_state.get('geneformer_prep_unique_values', {})

        def get_isp_unique_values(col_name):
            """Get unique values for a column - use pre-computed if available"""
            if col_name in precomputed_unique_values_isp:
                return precomputed_unique_values_isp[col_name]
            # Fallback for new uploads or edge cases
            values = adata_isp.obs[col_name].astype(str).unique()
            return sorted(values.tolist())

        # Cell type column and filter (outside form for dynamic updates)
        st.subheader("Cell Type Filter")
        col1, col2 = st.columns(2)
        with col1:
            if tokenized_path_isp is not None:
                # Using prepared data - select from preserved metadata columns
                metadata_cols_isp = st.session_state.geneformer_prep_metadata_cols
                # Default to the cell type column specified during Data Preparation
                prep_cell_type_col = st.session_state.get('geneformer_prep_cell_type_col', None)
                default_idx = 0
                if prep_cell_type_col and prep_cell_type_col in metadata_cols_isp:
                    default_idx = metadata_cols_isp.index(prep_cell_type_col)
                cell_type_col = st.selectbox(
                    "Filter column",
                    options=metadata_cols_isp,
                    index=default_idx,
                    help="Select column for filtering",
                    key="isp_cell_type_col_prep"
                )
            else:
                # New upload - can select cell type column
                cell_type_col = st.selectbox(
                    "Cell type column",
                    options=info['obs_columns'],
                    index=0,
                    help="Select column for cell type annotation",
                    key="isp_cell_type_col"
                )

        # Get unique cell types from selected column (use pre-computed if available)
        unique_cell_types = get_isp_unique_values(cell_type_col)

        with col2:
            filter_cell_types = st.multiselect(
                "Filter by cell types",
                options=unique_cell_types,
                default=[],  # Empty = all
                help="Select specific cell types to analyze (empty = all)"
            )

        if filter_cell_types:
            st.info(f"Analyzing {len(filter_cell_types)} cell type(s): {', '.join(filter_cell_types[:5])}{'...' if len(filter_cell_types) > 5 else ''}")
        else:
            st.info(f"Analyzing all {len(unique_cell_types)} cell types")

        # Model selection (outside form for dynamic updates)
        st.subheader("Model Selection")
        col1, col2 = st.columns(2)
        with col1:
            use_finetuned = st.checkbox("Use fine-tuned model", value=False,
                                        help="Use a previously fine-tuned model instead of pre-trained")

        # Initialize variables
        finetuned_model_choice = None
        custom_model_path = ""
        uploaded_model_path = None
        finetuned_dir = os.path.join(geneformer_temp_dir, "finetuned_models")

        if use_finetuned:
            # Model source selection
            finetuned_source = st.radio(
                "Fine-tuned model source:",
                ["From this session", "Upload ZIP file", "Enter path"],
                horizontal=True,
                key="finetuned_source_perturb"
            )

            if finetuned_source == "From this session":
                # Look for fine-tuned models in the temp directory (cached)
                mtime = os.path.getmtime(finetuned_dir) if os.path.exists(finetuned_dir) else 0
                finetuned_models = list_finetuned_models(finetuned_dir, mtime)

                if finetuned_models:
                    finetuned_model_choice = st.selectbox(
                        "Fine-tuned model",
                        options=finetuned_models,
                        help="Select a fine-tuned model"
                    )
                else:
                    st.warning("No fine-tuned models found. Please fine-tune a model first.")
                    finetuned_model_choice = None

            elif finetuned_source == "Upload ZIP file":
                uploaded_model_zip = st.file_uploader(
                    "Upload fine-tuned model (ZIP)",
                    type=['zip'],
                    key="geneformer_perturb_model_upload",
                    help="Upload a ZIP file containing the fine-tuned model"
                )

                if uploaded_model_zip:
                    extract_dir = os.path.join(geneformer_temp_dir, "uploaded_finetuned_model")
                    uploaded_model_path = extract_model_zip_cached(
                        uploaded_model_zip,
                        extract_dir,
                        "geneformer_perturb_model"
                    )

                    if uploaded_model_path:
                        st.success(f"✓ Model uploaded and extracted")
                    else:
                        st.error("Could not find model files (config.json) in the uploaded ZIP")

            else:  # Enter path
                custom_model_path = st.text_input(
                    "Enter model path",
                    value="",
                    help="Full path to a fine-tuned model directory"
                )

            # Select label column to determine num_classes
            adata_perturb = st.session_state.geneformer_adata_perturb
            obs_columns = list(adata_perturb.obs.columns)

            if finetuned_source == "From this session" and st.session_state.get("geneformer_finetune_complete"):
                # Use stored values from fine-tuning
                finetuned_num_classes = st.session_state.get("geneformer_finetune_n_classes", 2)
                finetuned_label_col = st.session_state.get("geneformer_finetune_label_col", "")
                st.info(f"Using fine-tuning settings: {finetuned_num_classes} classes (label: {finetuned_label_col})")
            else:
                # Ask user to select label column
                finetuned_label_col = st.selectbox(
                    "Label column used for fine-tuning",
                    options=obs_columns,
                    help="Select the column that was used as labels during fine-tuning"
                )
                if finetuned_label_col:
                    finetuned_num_classes = adata_perturb.obs[finetuned_label_col].nunique()
                    st.info(f"Detected {finetuned_num_classes} classes from '{finetuned_label_col}'")
                else:
                    finetuned_num_classes = 2
        else:
            finetuned_num_classes = 0

        # Configuration form
        with st.form("geneformer_perturb_form"):
            col1, col2 = st.columns(2)

            with col1:
                species = st.radio(
                    "Species:",
                    ('mouse', 'human'),
                    index=info['detected_species_idx'],
                    horizontal=True
                )

            with col2:
                available_models = list(GENEFORMER_MODELS[species].keys())
                model_choice = st.selectbox("Pre-trained model", options=available_models, index=0,
                                           help="Used if fine-tuned model not selected")

            col1, col2 = st.columns(2)
            with col1:
                perturb_type = st.selectbox(
                    "Perturbation type",
                    options=["delete", "overexpress"],
                    help="delete: knockout, overexpress: overexpression"
                )
            with col2:
                if perturb_type == "overexpress":
                    perturb_rank_shift = st.number_input("Rank shift", -5000, 0, -500)
                else:
                    perturb_rank_shift = None
                    st.write("")  # Placeholder

            # Extra metadata columns
            extra_metadata = st.multiselect(
                "Additional metadata columns",
                options=info['obs_columns'],
                default=[],
                help="Additional columns to include (e.g., disease, treatment, condition)"
            )

            genes_to_perturb = st.text_area(
                "Genes to perturb (newline / comma / tab separated)",
                placeholder="TP53\nCDKN2A\nMYC",
                help="Ensembl IDs or gene symbols (case-insensitive)"
            )

            with st.expander("Advanced options", expanded=True):
                col1, col2 = st.columns(2)
                with col1:
                    emb_mode = st.selectbox(
                        "Embedding mode",
                        ["cell", "cell_and_gene"],
                        help="'cell': cell embedding only, 'cell_and_gene': includes per-gene embedding effects (like Fig.5 in paper)"
                    )
                    forward_batch_size = st.number_input("Batch size", 1, 256, 8)
                with col2:
                    max_ncells = st.number_input("Max cells (0=all)", 0, 100000, 0)
                    nproc = st.number_input("Num processes", 1, 32, 4)

            submit_perturb = st.form_submit_button("🔬 Run Perturbation", type="primary")

        if submit_perturb:
            if not genes_to_perturb.strip():
                st.error("Please specify genes to perturb")
            else:
                # Parse input genes (support newline, comma, and tab separators)
                gene_list_raw = [g.strip() for g in genes_to_perturb.replace(',', '\n').replace('\t', '\n').split('\n') if g.strip()]

                # Resolve to Ensembl IDs (case-insensitive)
                gene_list_input, unresolved, symbol_to_ensembl, ensembl_to_symbol = resolve_gene_names(gene_list_raw, species)

                if unresolved:
                    st.warning(f"⚠️ Could not resolve: {', '.join(unresolved[:10])}{'...' if len(unresolved) > 10 else ''}")

                if not gene_list_input:
                    st.error("No valid genes found. Please check gene names.")
                    st.stop()

                st.write(f"**Resolved genes ({len(gene_list_input)}):** {', '.join(gene_list_input[:3])}{'...' if len(gene_list_input) > 3 else ''}")

                with st.spinner("Running perturbation analysis..."):
                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    try:
                        import sys

                        # Use species-specific Geneformer package
                        if species == "mouse":
                            mouse_geneformer_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                                  "geneformer_models/mouse-Geneformer-L12-E20")
                            if mouse_geneformer_path not in sys.path:
                                sys.path.insert(0, mouse_geneformer_path)
                            from geneformer import InSilicoPerturber as MousePerturber
                            InSilicoPerturber = MousePerturber
                        else:
                            geneformer_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                            "geneformer_models/Geneformer")
                            if geneformer_path not in sys.path:
                                sys.path.insert(0, geneformer_path)
                            from geneformer import InSilicoPerturber

                        status_text.text("Preparing data...")
                        progress_bar.progress(10)

                        # Determine model path (fine-tuned or pre-trained)
                        is_hf_model = False  # Will be set to True for Hugging Face Hub models
                        if use_finetuned and uploaded_model_path and os.path.exists(uploaded_model_path):
                            model_path = uploaded_model_path
                            st.info(f"Using uploaded fine-tuned model")
                        elif use_finetuned and custom_model_path and os.path.exists(custom_model_path):
                            model_path = custom_model_path
                            st.info(f"Using custom fine-tuned model: {model_path}")
                        elif use_finetuned and finetuned_model_choice:
                            model_path = os.path.join(finetuned_dir, finetuned_model_choice)
                            st.info(f"Using fine-tuned model: {finetuned_model_choice}")
                        else:
                            model_rel_path = GENEFORMER_MODELS[species][model_choice]
                            base_dir = os.path.dirname(os.path.dirname(__file__))
                            model_path = resolve_model_path(model_rel_path, base_dir)
                            is_hf_model = model_rel_path.startswith("hf://")

                        # Check model exists (skip for Hugging Face Hub models)
                        if not use_finetuned and not is_hf_model and not os.path.exists(model_path):
                            st.error(f"Model not found: {model_path}")
                            st.stop()

                        if is_hf_model:
                            st.info(f"🤗 Using Hugging Face Hub model: {model_path}")

                        # For fine-tuned models, find the actual model subdirectory with config.json
                        # Geneformer creates timestamped directories like "260118_geneformer_cellClassifier_classifier/ksplit1"
                        if use_finetuned:
                            original_model_path = model_path
                            # Check if config.json exists at current path
                            if not os.path.exists(os.path.join(model_path, "config.json")):
                                # Search for ksplit directories or cellclassifier subdirectories
                                for subdir in os.listdir(model_path):
                                    subdir_path = os.path.join(model_path, subdir)
                                    if os.path.isdir(subdir_path):
                                        if "ksplit" in subdir.lower():
                                            # Found ksplit directory directly
                                            if os.path.exists(os.path.join(subdir_path, "config.json")):
                                                model_path = subdir_path
                                                break
                                        elif "cellclassifier" in subdir.lower() or "classifier" in subdir.lower():
                                            # Check for ksplit subdirectories inside
                                            for ksplit in os.listdir(subdir_path):
                                                ksplit_path = os.path.join(subdir_path, ksplit)
                                                if os.path.isdir(ksplit_path) and "ksplit" in ksplit.lower():
                                                    if os.path.exists(os.path.join(ksplit_path, "config.json")):
                                                        model_path = ksplit_path
                                                        break
                                            if model_path != original_model_path:
                                                break
                            if model_path != original_model_path:
                                st.info(f"Found model at: {os.path.basename(os.path.dirname(model_path))}/{os.path.basename(model_path)}")

                        # Prepare output directory
                        output_dir = os.path.join(geneformer_temp_dir, "perturbation_output")
                        os.makedirs(output_dir, exist_ok=True)

                        # Use shared tokenized data or tokenize new data
                        if tokenized_path_isp is not None:
                            # Use shared tokenized data from Data Preparation
                            status_text.text("Using prepared tokenized data...")
                            progress_bar.progress(30)
                            tokenized_dataset_path = tokenized_path_isp
                            filter_info = st.session_state.geneformer_prep_filter_info
                            st.info(f"ℹ️ Using tokenized data: {filter_info['filtered']} cells")
                        else:
                            # Tokenize new data
                            tokenized_dir = os.path.join(geneformer_temp_dir, "tokenized_perturb")
                            input_data_dir = os.path.join(geneformer_temp_dir, "input_perturb_data")
                            for d in [tokenized_dir, input_data_dir]:
                                os.makedirs(d, exist_ok=True)

                            adata = st.session_state.geneformer_adata_perturb.copy()
                            if max_ncells > 0 and adata.n_obs > max_ncells:
                                sc.pp.subsample(adata, n_obs=max_ncells)

                            input_h5ad = os.path.join(input_data_dir, "data.h5ad")
                            adata.write_h5ad(input_h5ad)

                            status_text.text("Tokenizing (cached if unchanged)...")
                            progress_bar.progress(30)

                            input_hash = get_file_hash(input_h5ad)

                            # Build metadata columns list (cell_type + extra columns)
                            metadata_cols_isp = []
                            if cell_type_col:
                                metadata_cols_isp.append(cell_type_col)
                            if extra_metadata:
                                for col in extra_metadata:
                                    if col not in metadata_cols_isp:
                                        metadata_cols_isp.append(col)
                            # Always include cell_type for tracking (if different from filter column)
                            if 'cell_type' in adata.obs.columns and 'cell_type' not in metadata_cols_isp:
                                metadata_cols_isp.append('cell_type')

                            # Use cached tokenization
                            tokenized_dataset_path, filter_info = tokenize_data_cached(
                                input_h5ad_path=input_h5ad,
                                _input_hash=input_hash,
                                output_dir=tokenized_dir,
                                output_prefix="geneformer",
                                species=species,
                                nproc=nproc,
                                metadata_columns=metadata_cols_isp if metadata_cols_isp else None,
                                model_input_size=2048  # Default for ISP
                            )

                            # Display filter info
                            if filter_info['removed'] > 0:
                                st.warning(f"⚠️ Filtered {filter_info['removed']} cells with < 10 tokens. Remaining: {filter_info['filtered']}/{filter_info['original']} cells")
                            else:
                                st.info(f"✓ All {filter_info['original']} cells have ≥ 10 tokens")

                        status_text.text("Running perturbation...")
                        progress_bar.progress(50)

                        # Create perturber based on species
                        # Build filter_data from selected cell types
                        if filter_cell_types:
                            perturb_filter_data = {"cell_type": filter_cell_types}
                        else:
                            perturb_filter_data = None

                        # Determine model_type and num_classes based on whether using fine-tuned model
                        if use_finetuned:
                            perturb_model_type = "CellClassifier"
                            perturb_num_classes = finetuned_num_classes
                            st.info(f"Using CellClassifier model with {perturb_num_classes} classes")
                        else:
                            perturb_model_type = "Pretrained"
                            perturb_num_classes = 0

                        if species == "mouse":
                            # Mouse-Geneformer perturber supports "cell" and "cell_and_gene" modes
                            mouse_emb_mode = emb_mode if emb_mode in ["cell", "cell_and_gene"] else "cell"
                            perturber = InSilicoPerturber(
                                perturb_type=perturb_type,
                                perturb_rank_shift=perturb_rank_shift,
                                genes_to_perturb=gene_list_input,
                                combos=0,
                                anchor_gene=None,
                                model_type=perturb_model_type,
                                num_classes=perturb_num_classes,
                                emb_mode=mouse_emb_mode,
                                cell_emb_style="mean_pool",
                                filter_data=perturb_filter_data,
                                cell_states_to_model=None,
                                max_ncells=max_ncells if max_ncells > 0 else None,
                                cell_inds_to_perturb="all",
                                emb_layer=-1,
                                forward_batch_size=forward_batch_size,
                                nproc=nproc,
                            )
                        else:
                            # Human Geneformer perturber (V2)
                            perturber = InSilicoPerturber(
                                perturb_type=perturb_type,
                                perturb_rank_shift=perturb_rank_shift,
                                genes_to_perturb=gene_list_input,
                                combos=0,
                                anchor_gene=None,
                                model_type=perturb_model_type,
                                num_classes=perturb_num_classes,
                                emb_mode="cls",  # V2 uses cls mode
                                cell_emb_style="mean_pool",
                                filter_data=perturb_filter_data,
                                cell_states_to_model=None,
                                max_ncells=max_ncells if max_ncells > 0 else None,
                                cell_inds_to_perturb="all",
                                emb_layer=-1,
                                forward_batch_size=forward_batch_size,
                                nproc=nproc,
                                model_version="V2",
                            )

                        perturber.perturb_data(
                            model_directory=model_path,
                            input_data_file=tokenized_dataset_path,
                            output_directory=output_dir,
                            output_prefix="perturbation"
                        )

                        progress_bar.progress(90)
                        status_text.text("Converting results to TSV...")

                        # Convert pickle results to TSV
                        import pickle
                        import glob
                        from datasets import load_from_disk

                        # Load tokenized dataset to get cell_id mapping
                        # Note: perturber filters for cells that contain the perturbed gene
                        try:
                            tokenized_ds = load_from_disk(tokenized_dataset_path)

                            # Get gene tokens that were perturbed
                            perturbed_tokens = set()
                            if species == "mouse":
                                mouse_dict_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                              "geneformer_models/mouse-Geneformer-L12-E20/mouse_dictionaries")
                                token_dict_path = os.path.join(mouse_dict_dir, "MLM-re_token_dictionary_v1.pkl")
                            else:
                                # Human Geneformer V2 (104M dictionaries)
                                human_dict_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                              "geneformer_models/Geneformer/geneformer")
                                token_dict_path = os.path.join(human_dict_dir, "token_dictionary_gc104M.pkl")

                            with open(token_dict_path, 'rb') as f:
                                gene_token_dict = pickle.load(f)
                            # Create reverse dict: token ID → gene name
                            token_to_gene = {v: k for k, v in gene_token_dict.items()}
                            for gene in gene_list_input:
                                if gene in gene_token_dict:
                                    perturbed_tokens.add(gene_token_dict[gene])

                            # Debug info (collapsed by default)
                            with st.expander("🔍 Debug info", expanded=False):
                                st.write(f"**Tokenized dataset columns:** {tokenized_ds.column_names}")
                                prep_cell_type_col_debug = st.session_state.get('geneformer_prep_cell_type_col', None)
                                st.write(f"**Cell type column (from prep):** {prep_cell_type_col_debug}")
                                st.write(f"**Token dict path:** {token_dict_path}")
                                st.write(f"**Token dict size:** {len(gene_token_dict)}")

                            # Filter cells that contain the perturbed gene (matching perturber logic)
                            if perturbed_tokens and 'input_ids' in tokenized_ds.column_names:
                                filtered_indices = []
                                for idx, input_ids in enumerate(tokenized_ds['input_ids']):
                                    if len(set(input_ids).intersection(perturbed_tokens)) >= 1:
                                        filtered_indices.append(idx)

                                if 'cell_id' in tokenized_ds.column_names:
                                    all_cell_ids = [tokenized_ds['cell_id'][i] for i in filtered_indices]
                                else:
                                    all_cell_ids = None

                                # Try to get cell type from: session state, cell_type_col, or common names
                                prep_cell_type_col = st.session_state.get('geneformer_prep_cell_type_col', None)
                                cell_type_column_name = None
                                for col_name in [prep_cell_type_col, cell_type_col, 'cell_type']:
                                    if col_name and col_name in tokenized_ds.column_names:
                                        cell_type_column_name = col_name
                                        break

                                if cell_type_column_name:
                                    all_cell_types = [tokenized_ds[cell_type_column_name][i] for i in filtered_indices]
                                else:
                                    all_cell_types = None
                            else:
                                # Fallback: use all cells
                                all_cell_ids = tokenized_ds['cell_id'] if 'cell_id' in tokenized_ds.column_names else None

                                # Try to get cell type from: session state, cell_type_col, or common names
                                prep_cell_type_col = st.session_state.get('geneformer_prep_cell_type_col', None)
                                cell_type_column_name = None
                                for col_name in [prep_cell_type_col, cell_type_col, 'cell_type']:
                                    if col_name and col_name in tokenized_ds.column_names:
                                        cell_type_column_name = col_name
                                        break
                                all_cell_types = list(tokenized_ds[cell_type_column_name]) if cell_type_column_name else None
                        except Exception as e:
                            st.warning(f"Could not load cell IDs: {e}")
                            all_cell_ids = None
                            all_cell_types = None
                            token_to_gene = {}

                        pickle_files = glob.glob(os.path.join(output_dir, "*.pickle"))
                        for pkl_file in pickle_files:
                            with open(pkl_file, 'rb') as f:
                                data = pickle.load(f)

                            # Convert to DataFrame
                            rows = []
                            for key, values in data.items():
                                if isinstance(key, tuple) and len(key) >= 2:
                                    gene_tokens = key[0] if isinstance(key[0], tuple) else (key[0],)
                                    emb_type_raw = key[1]

                                    # Convert perturbed gene token(s) to Ensembl ID and symbol
                                    if len(gene_tokens) == 1:
                                        perturbed_ensembl = token_to_gene.get(gene_tokens[0], str(gene_tokens[0]))
                                        perturbed_symbol = ensembl_to_symbol.get(perturbed_ensembl, perturbed_ensembl)
                                    else:
                                        # Multiple genes: convert each
                                        perturbed_ensembl_list = [token_to_gene.get(t, str(t)) for t in gene_tokens]
                                        perturbed_symbol_list = [ensembl_to_symbol.get(e, e) for e in perturbed_ensembl_list]
                                        perturbed_ensembl = ",".join(perturbed_ensembl_list)
                                        perturbed_symbol = ",".join(perturbed_symbol_list)

                                    # Convert emb_type: if it's a token ID, convert to gene name
                                    if isinstance(emb_type_raw, int):
                                        affected_ensembl = token_to_gene.get(emb_type_raw, str(emb_type_raw))
                                        affected_symbol = ensembl_to_symbol.get(affected_ensembl, affected_ensembl)
                                    else:
                                        affected_ensembl = emb_type_raw  # "cell_emb" stays as is
                                        affected_symbol = emb_type_raw

                                    for cell_idx, val in enumerate(values):
                                        # Get cell_id if available
                                        cell_id = all_cell_ids[cell_idx] if all_cell_ids and cell_idx < len(all_cell_ids) else f"cell_{cell_idx}"
                                        cell_type = all_cell_types[cell_idx] if all_cell_types and cell_idx < len(all_cell_types) else "unknown"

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
                                            # cell embedding: single value per cell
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

                                # Separate cell_emb and gene_emb results
                                df_cell = df_results[df_results['affected_gene'] == 'cell_emb']
                                df_gene = df_results[df_results['affected_gene'] != 'cell_emb']

                                # Save cell embedding effects
                                if len(df_cell) > 0:
                                    cell_tsv = pkl_file.replace('.pickle', '_cell_effects.tsv')
                                    df_cell.to_csv(cell_tsv, sep='\t', index=False)

                                # Save gene embedding effects
                                if len(df_gene) > 0:
                                    gene_tsv = pkl_file.replace('.pickle', '_gene_effects.tsv')
                                    df_gene.to_csv(gene_tsv, sep='\t', index=False)

                        progress_bar.progress(100)
                        status_text.text("Complete!")

                        st.session_state.geneformer_output_dir = output_dir
                        st.session_state.geneformer_complete = True
                        st.session_state.geneformer_perturbed_genes = gene_list_input

                        st.success(f"✅ Perturbation completed! Genes: {len(gene_list_input)}, Cells: {adata.n_obs}")

                    except Exception as e:
                        st.error(f"Error: {str(e)}")
                        # Check for multiprocessing error and suggest fix
                        error_msg = str(e).lower()
                        if "subprocess" in error_msg or "multiprocessing" in error_msg or "died during map" in error_msg:
                            st.warning("**Hint:** A multiprocessing error occurred. Please set **Num processes to 1** in Advanced options and try again.")
                        st.exception(e)

        # Results
        if st.session_state.geneformer_complete:
            st.subheader("Results")
            output_dir = st.session_state.geneformer_output_dir
            result_files = os.listdir(output_dir)

            for f in result_files:
                fpath = os.path.join(output_dir, f)
                st.write(f"- {f} ({os.path.getsize(fpath)/1024:.1f} KB)")

            # Statistics processing with InSilicoPerturberStats
            st.subheader("Statistics Processing")

            # Get perturbed genes from session state
            perturbed_genes = st.session_state.get("geneformer_perturbed_genes", [])
            num_genes = len(perturbed_genes)

            if num_genes == 1:
                st.markdown(f"""
                Single gene perturbation ({perturbed_genes[0]}): Using **aggregate_data** mode.
                This aggregates perturbation effects across all cells.
                """)
                stats_mode = "aggregate_data"
                stats_genes = [perturbed_genes[0]]  # Single gene as list (required by Geneformer)
            else:
                st.markdown(f"""
                Multiple gene perturbations ({num_genes} genes): Using **mixture_model** mode.
                This identifies genes with significant impact on cell embeddings.
                """)
                stats_mode = "mixture_model"
                stats_genes = perturbed_genes  # Pass the list of genes

            if st.button("📊 Generate Statistics"):
                with st.spinner("Processing statistics..."):
                    try:
                        # Import stats class
                        if species == "mouse":
                            mouse_geneformer_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                                  "geneformer_models/mouse-Geneformer-L12-E20")
                            if mouse_geneformer_path not in sys.path:
                                sys.path.insert(0, mouse_geneformer_path)
                            from geneformer import InSilicoPerturberStats
                        else:
                            geneformer_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                            "geneformer_models/Geneformer")
                            if geneformer_path not in sys.path:
                                sys.path.insert(0, geneformer_path)
                            from geneformer import InSilicoPerturberStats

                        # Create stats processor with appropriate mode
                        ispstats = InSilicoPerturberStats(
                            mode=stats_mode,
                            genes_perturbed=stats_genes,
                            combos=0,
                            anchor_gene=None,
                            cell_states_to_model=None
                        )

                        # Generate stats
                        stats_output_dir = os.path.join(os.path.dirname(output_dir), "stats_output")
                        os.makedirs(stats_output_dir, exist_ok=True)

                        ispstats.get_stats(
                            output_dir,
                            None,
                            stats_output_dir,
                            "perturbation_stats"
                        )

                        # Read and display results
                        stats_file = os.path.join(stats_output_dir, "perturbation_stats.csv")
                        if os.path.exists(stats_file):
                            stats_df = pd.read_csv(stats_file)
                            st.success(f"✅ Statistics generated: {len(stats_df)} genes")
                            st.dataframe(stats_df.head(50))

                            # Download button for stats
                            st.download_button(
                                "⬇️ Download Statistics (CSV)",
                                stats_df.to_csv(index=False),
                                "perturbation_stats.csv",
                                "text/csv"
                            )

                    except Exception as e:
                        st.error(f"Error generating statistics: {str(e)}")
                        st.exception(e)

            st.divider()

            # Download all results
            zip_buffer = io.BytesIO()
            with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
                for f in result_files:
                    zf.write(os.path.join(output_dir, f), f)

            st.download_button(
                "⬇️ Download all results (ZIP)",
                zip_buffer.getvalue(),
                "geneformer_perturbation.zip",
                "application/zip",
                type="primary"
            )

    else:
        st.info("👆 Upload an h5ad file to begin perturbation analysis")

# ========================================
# TAB 1: Fine-tuning
# ========================================
with tab1:
    st.header("Fine-tuning")
    st.markdown("""
    Fine-tune Geneformer using labeled data.
    Can be applied to tasks such as cell type classification and disease state prediction.
    """)

    # Check if data is prepared
    if not st.session_state.geneformer_data_prepared:
        st.warning("⚠️ Please prepare your data in the **Data Preparation** tab first.")
        st.info("Go to the 'Data Preparation' tab to upload and tokenize your h5ad file.")
    else:
        # Use shared data from Data Preparation
        adata_ft = st.session_state.geneformer_adata_working
        species_ft_shared = st.session_state.geneformer_prep_species
        tokenized_path_shared = st.session_state.geneformer_tokenized_path
        metadata_cols_shared = st.session_state.geneformer_prep_metadata_cols

        # Use pre-computed unique values from Data Preparation (no computation on tab switch)
        precomputed_unique_values_ft = st.session_state.get('geneformer_prep_unique_values', {})

        def get_ft_unique_values(col_name):
            """Get pre-computed unique values for a column (no computation needed)"""
            if col_name in precomputed_unique_values_ft:
                return precomputed_unique_values_ft[col_name]
            # Fallback for edge cases
            values = adata_ft.obs[col_name].astype(str).unique()
            return sorted(values.tolist())

        def get_ft_cached_value_counts(col_name):
            """Get value counts for a column"""
            return adata_ft.obs[col_name].astype(str).value_counts()

        st.success(f"✓ Using prepared data ({adata_ft.n_obs} cells)")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Cells", adata_ft.n_obs)
        with col2:
            st.metric("Genes", adata_ft.n_vars)
        with col3:
            st.metric("Species", species_ft_shared.capitalize())

        # Show preserved metadata columns
        st.subheader("Preserved Metadata Columns")
        st.info(f"Available columns: **{', '.join(metadata_cols_shared)}**")

        # Show column info
        col_info = []
        for col in metadata_cols_shared:
            if col in adata_ft.obs.columns:
                n_unique = adata_ft.obs[col].nunique()
                col_info.append({"Column": col, "Unique values": n_unique})
        st.dataframe(pd.DataFrame(col_info), hide_index=True)

        # Classification settings
        st.subheader("Classification Settings")

        col1, col2 = st.columns(2)
        with col1:
            classifier_type = st.selectbox(
                "Classifier type",
                ["cell", "gene"],
                help="'cell': cell state classification, 'gene': gene classification"
            )

        with col2:
            if classifier_type == "cell":
                # Training mode selection
                training_mode = st.radio(
                    "Training mode",
                    ["Single-task", "Multi-task"],
                    horizontal=True,
                    help="Single-task: classify by 1 column, Multi-task: simultaneous learning from multiple columns"
                )
            else:
                training_mode = "Single-task"

        # Multi-task is only available for Human Geneformer
        if classifier_type == "cell" and training_mode == "Multi-task":
            if species_ft_shared == "mouse":
                st.warning("⚠️ Multi-task classification is only available for Human Geneformer. Switching to Single-task.")
                training_mode = "Single-task"

        # Task column selection based on training mode
        if classifier_type == "cell":
            if training_mode == "Single-task":
                # Single-task: select one column
                label_column = st.selectbox(
                    "Classification column (state_key)",
                    options=metadata_cols_shared,
                    index=0,
                    key="ft_label_column",
                    help="Column to use for classification (Tutorial: disease, etc.)"
                )
                task_columns = [label_column]
                n_classes = adata_ft.obs[label_column].nunique()

                # Show class distribution (cached in session state)
                st.subheader("📊 Class Distribution")
                class_counts = get_ft_cached_value_counts(label_column)
                total_cells = class_counts.sum()

                # Display as table
                dist_df = pd.DataFrame({
                    'Class': class_counts.index,
                    'Cells': class_counts.values,
                    'Percentage': [f"{100*c/total_cells:.1f}%" for c in class_counts.values]
                })
                st.dataframe(dist_df, hide_index=True, use_container_width=True)

                # Check for imbalance
                max_count = class_counts.max()
                min_count = class_counts.min()
                imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')

                col_metrics = st.columns(3)
                with col_metrics[0]:
                    st.metric("Classes", n_classes)
                with col_metrics[1]:
                    st.metric("Total cells", total_cells)
                with col_metrics[2]:
                    st.metric("Imbalance ratio", f"{imbalance_ratio:.1f}:1")

                # Warning and balancing option based on imbalance ratio
                balance_data = False
                if imbalance_ratio > 5:
                    st.error(f"""
**Severe class imbalance** (ratio {imbalance_ratio:.1f}:1)

Fine-tuning without correction will likely result in a model that only predicts the majority class.
                    """)
                    balance_data = st.checkbox(
                        f"Balance classes (downsample each class to {min_count} cells)",
                        value=True,
                        key="ft_balance_data"
                    )
                elif imbalance_ratio > 2:
                    st.warning(f"""
**Moderate class imbalance** (ratio {imbalance_ratio:.1f}:1)

Fine-tuning is possible, but results may be biased.
                    """)
                    balance_data = st.checkbox(
                        f"Balance classes (downsample each class to {min_count} cells)",
                        value=False,
                        key="ft_balance_data"
                    )

                # Show balanced distribution preview
                if balance_data:
                    st.success(f"After balancing: {min_count} cells per class x {n_classes} classes = **{min_count * n_classes} cells**")

                    # Store balancing info in session state
                    st.session_state.geneformer_ft_balance = True
                    st.session_state.geneformer_ft_balance_n = min_count
                    st.session_state.geneformer_ft_balance_col = label_column
                else:
                    st.session_state.geneformer_ft_balance = False
            else:
                # Multi-task: select multiple columns
                st.markdown("**Task columns (select multiple)**")
                task_columns = st.multiselect(
                    "Select columns for multi-task learning",
                    options=metadata_cols_shared,
                    default=metadata_cols_shared[:2] if len(metadata_cols_shared) >= 2 else metadata_cols_shared,
                    key="ft_task_columns",
                    help="Each column is trained as an independent classification task"
                )
                if task_columns:
                    # Show class distribution for each task (cached)
                    st.subheader("📊 Class Distribution (per task)")
                    has_imbalance = False
                    for col in task_columns:
                        with st.expander(f"**{col}**", expanded=True):
                            class_counts = get_ft_cached_value_counts(col)
                            total_cells = class_counts.sum()
                            n_classes_col = len(class_counts)

                            dist_df = pd.DataFrame({
                                'Class': class_counts.index,
                                'Cells': class_counts.values,
                                'Percentage': [f"{100*c/total_cells:.1f}%" for c in class_counts.values]
                            })
                            st.dataframe(dist_df, hide_index=True, use_container_width=True)

                            max_count = class_counts.max()
                            min_count = class_counts.min()
                            imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')

                            col_m1, col_m2 = st.columns(2)
                            with col_m1:
                                st.metric("Classes", n_classes_col)
                            with col_m2:
                                st.metric("Imbalance ratio", f"{imbalance_ratio:.1f}:1")

                            if imbalance_ratio > 2:
                                has_imbalance = True

                    if has_imbalance:
                        st.warning("Class imbalance detected in some tasks. Results may be biased.")

                    label_column = task_columns[0]  # Primary for compatibility
                    n_classes = adata_ft.obs[label_column].nunique()
                else:
                    st.warning("Please select at least one task column")
                    label_column = None
                    task_columns = []
                    n_classes = 0
        else:
            label_column = None
            task_columns = []
            n_classes = 0
            training_mode = "Single-task"
            st.info("Gene classification is defined by gene lists")

        # Filtering (optional, following Geneformer tutorial)
        if classifier_type == "cell":
            st.subheader("Filtering (Optional)")
            st.markdown("""
            Filter by specific column values (Tutorial: filter_data).
            Example: Classify disease state using only cardiomyocytes.
            """)

            # Filter column selection (exclude label column)
            filter_col_options = [c for c in metadata_cols_shared if c != label_column]

            if filter_col_options:
                use_filter_ft = st.checkbox(
                    "Apply filter_data",
                    value=False,
                    key="ft_use_filter",
                    help="Filter by specific column values"
                )

                if use_filter_ft:
                    filter_column_ft = st.selectbox(
                        "Filter by column",
                        options=filter_col_options,
                        index=0,
                        key="ft_filter_column"
                    )
                    # Use cached function for unique values
                    filter_values_available = get_ft_cached_unique_values(filter_column_ft)
                    filter_values_ft = st.multiselect(
                        f"Select values to include (from {filter_column_ft})",
                        options=filter_values_available,
                        default=filter_values_available[:2] if len(filter_values_available) >= 2 else filter_values_available,
                        key="ft_filter_values"
                    )
                    if filter_values_ft:
                        filtered_mask = adata_ft.obs[filter_column_ft].astype(str).isin(filter_values_ft)
                        filtered_cells = adata_ft.obs[filtered_mask]
                        st.info(f"Filtered: {len(filtered_cells)} cells ({len(filter_values_ft)} values from {filter_column_ft})")
                        with st.expander("Label distribution in filtered cells"):
                            # Cache filtered label distribution with specific key
                            filter_key = f"filtered_counts_{filter_column_ft}_{label_column}_{tuple(sorted(filter_values_ft))}"
                            if filter_key not in ft_cache:
                                ft_cache[filter_key] = filtered_cells[label_column].astype(str).value_counts()
                            st.dataframe(ft_cache[filter_key])
                else:
                    filter_column_ft = None
                    filter_values_ft = None
            else:
                use_filter_ft = False
                filter_column_ft = None
                filter_values_ft = None
                st.info("No columns available for filtering (only classification columns were preserved)")

            # Show overall label distribution if no filter (cached)
            if not use_filter_ft or not filter_values_ft:
                with st.expander("Label distribution (all cells)"):
                    st.dataframe(get_ft_cached_value_counts(label_column).head(20))

        # Gene classifier settings (if gene type selected)
        if classifier_type == "gene":
            # Gene classifier doesn't use filtering
            use_filter_ft = False
            filter_column_ft = None
            filter_values_ft = None

            st.subheader("Gene Classification Settings")
            st.markdown("""
            Gene classification requires gene lists for each class.
            Example: TF genes vs non-TF genes.
            """)
            gene_class_input = st.text_area(
                "Gene classes (JSON format)",
                value='{"class_A": ["ENSMUSG00000001", "ENSMUSG00000002"], "class_B": ["ENSMUSG00000003"]}',
                help="Format: {class_name: [gene_list]}"
            )

        # Fine-tuning configuration form (outside the gene classifier block)
        st.divider()
        with st.form("geneformer_finetune_form"):
            # Use species from Data Preparation
            species_ft = species_ft_shared
            st.info(f"Species: **{species_ft.capitalize()}** (from Data Preparation)")

            available_models_ft = list(GENEFORMER_MODELS[species_ft].keys())
            model_choice_ft = st.selectbox("Base model", options=available_models_ft, index=0)

            # Training parameters
            st.subheader("Training parameters")

            # Calculate recommended epochs based on cell count and species
            filter_info_ft = st.session_state.get('geneformer_prep_filter_info', {})
            n_cells_ft = filter_info_ft.get('filtered', 500)  # Default to 500 if not available

            # Species affects epochs: Mouse needs more fine-tuning than Human
            # Human Geneformer is pre-trained on larger corpus (Genecorpus-30M), fine-tunes efficiently
            # Mouse Geneformer requires approximately 2x more epochs
            is_mouse = (species_ft == "mouse")
            species_multiplier = 2.0 if is_mouse else 1.0

            # Base epoch recommendation by cell count
            if n_cells_ft < 200:
                base_epochs = 10
                epochs_note = "small (~200 cells)"
            elif n_cells_ft < 500:
                base_epochs = 7
                epochs_note = "small (200-500 cells)"
            elif n_cells_ft < 1000:
                base_epochs = 5
                epochs_note = "medium (500-1000 cells)"
            elif n_cells_ft < 2000:
                base_epochs = 4
                epochs_note = "medium (1000-2000 cells)"
            elif n_cells_ft < 5000:
                base_epochs = 3
                epochs_note = "large (2000-5000 cells)"
            else:
                base_epochs = 3
                epochs_note = "large (5000+ cells)"

            # Apply species multiplier
            recommended_epochs = max(3, int(base_epochs * species_multiplier))

            # Epochs guidance based on data size and species
            if is_mouse:
                st.info(f"**{n_cells_ft:,} cells** (Mouse) - Recommended Epochs: **{recommended_epochs}** ({epochs_note}, Mouse requires more epochs)")
            else:
                st.info(f"**{n_cells_ft:,} cells** (Human) - Recommended Epochs: **{recommended_epochs}** ({epochs_note})")

            col1, col2, col3 = st.columns(3)
            with col1:
                num_epochs = st.number_input(
                    "Epochs",
                    min_value=1,
                    max_value=100,
                    value=recommended_epochs,
                    help=f"Number of training epochs. Recommended value based on data size ({n_cells_ft} cells): {recommended_epochs}"
                )
                learning_rate = st.select_slider(
                    "Learning rate",
                    options=[1e-6, 5e-6, 1e-5, 5e-5, 1e-4, 5e-4],
                    value=5e-5,
                    help="Learning rate. 5e-5 is usually good. Lower to 1e-5 if training is unstable"
                )

            with col2:
                # Set default batch size based on model_input_size
                # 2048: batch=4, 4096: batch=1 (safer for 16GB GPU)
                model_input_size_current = st.session_state.get('geneformer_prep_model_input_size', 2048)
                default_batch_idx = 0 if model_input_size_current == 4096 else 2  # 1 for 4096, 4 for 2048
                batch_size = st.selectbox(
                    "Batch size",
                    [1, 2, 4, 8, 16, 32, 64],
                    index=default_batch_idx,
                    help="Can be lowered to 1 for low memory. Increase gradient accumulation to maintain effective batch size"
                )
                warmup_steps = st.number_input("Warmup steps", 0, 1000, 100)

            with col3:
                train_split = st.slider("Train split", 0.5, 0.9, 0.8, 0.05)
                freeze_layers = st.number_input("Freeze layers", 0, 12, 0, help="Number of layers to freeze")

            # Memory optimization options (default settings for 16GB GPU)
            st.subheader("Memory Optimization")

            with st.expander("How to handle Out of Memory (OOM) errors", expanded=False):
                st.markdown("""
**If a CUDA Out of Memory error occurs:**

1. **Lower batch size**: 4 -> 2
2. **Lower gradient accumulation**: 3 -> 1
3. **Lower eval batch size**: 8 -> 4 -> 2
4. **Select Model input size = 2048 in Data Preparation** (more memory-efficient than 4096)

**Important**: If you lower Batch size x Accumulation = effective batch size, you need to **increase Epochs**.

| Effective batch size | Recommended Epochs multiplier |
|---------------------|-------------------------------|
| 12 (recommended)    | 1.0x (as is)                  |
| 6                   | 1.5-2.0x                      |
| 2-4                 | 2.0-3.0x                      |

Example: effective batch size=2, originally 10 epochs -> increase to 20-30 epochs
                """)

            mem_col1, mem_col2 = st.columns(2)
            with mem_col1:
                # Set default accumulation based on model_input_size
                # 2048: accum=3 (4×3=12), 4096: accum=12 (1×12=12)
                default_accum = 12 if model_input_size_current == 4096 else 3
                gradient_accumulation_steps = st.number_input(
                    "Gradient accumulation steps",
                    min_value=1, max_value=32, value=default_accum,
                    help="Accumulate gradients over multiple steps before updating. batch_size x accumulation = effective batch size"
                )
            with mem_col2:
                forward_batch_size_ft = st.number_input(
                    "Eval batch size",
                    min_value=1, max_value=200, value=8,  # Default to 8 (memory-safe)
                    help="Batch size for evaluation. Reduce (to 4 or 2) if OOM error occurs"
                )

            # Show effective batch size and epoch recommendation
            effective_batch_size = batch_size * gradient_accumulation_steps
            if effective_batch_size == 12:
                st.success(f"Effective batch size: {batch_size} x {gradient_accumulation_steps} = **{effective_batch_size}** (tutorial recommended)")
            elif effective_batch_size >= 6:
                st.info(f"Effective batch size: {batch_size} x {gradient_accumulation_steps} = **{effective_batch_size}** (recommend 1.5-2x more Epochs)")
            else:
                st.warning(f"Effective batch size: {batch_size} x {gradient_accumulation_steps} = **{effective_batch_size}** (small value: recommend 2-3x more Epochs)")

            # Output settings
            st.subheader("Output")
            output_model_name = st.text_input(
                "Fine-tuned model name",
                value="geneformer_finetuned",
                help="Name for the saved fine-tuned model"
            )

            submit_finetune = st.form_submit_button("🎯 Start Fine-tuning", type="primary")

        if submit_finetune:
                # Validation based on classifier type
                if classifier_type == "cell" and not label_column:
                    st.error("Please select a label column for cell classification")
                    st.stop()
                elif classifier_type == "gene":
                    try:
                        import json
                        gene_class_dict = json.loads(gene_class_input)
                        n_classes = len(gene_class_dict)
                    except json.JSONDecodeError:
                        st.error("Invalid JSON format for gene classes")
                        st.stop()
                else:
                    n_classes = adata.obs[label_column].nunique()
                    gene_class_dict = None

                st.write(f"**Training {classifier_type} classifier for {n_classes} classes**")

                with st.spinner("Fine-tuning Geneformer..."):
                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    try:
                        import sys

                        # Use species-specific Geneformer package
                        if species_ft == "mouse":
                            mouse_geneformer_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                                  "geneformer_models/mouse-Geneformer-L12-E20")
                            if mouse_geneformer_path not in sys.path:
                                sys.path.insert(0, mouse_geneformer_path)
                            from geneformer import Classifier
                        else:
                            geneformer_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                            "geneformer_models/Geneformer")
                            if geneformer_path not in sys.path:
                                sys.path.insert(0, geneformer_path)
                            from geneformer import Classifier

                        status_text.text("Preparing data...")
                        progress_bar.progress(10)

                        model_rel_path = GENEFORMER_MODELS[species_ft][model_choice_ft]
                        base_dir = os.path.dirname(os.path.dirname(__file__))
                        model_path = resolve_model_path(model_rel_path, base_dir)
                        is_hf_model = model_rel_path.startswith("hf://")

                        if is_hf_model:
                            st.info(f"🤗 Using Hugging Face Hub model: {model_path}")

                        # Prepare directories (use shared tokenized data)
                        prepared_data_dir = os.path.join(geneformer_temp_dir, "prepared_data")
                        output_model_dir = os.path.join(geneformer_temp_dir, "finetuned_models", output_model_name)
                        for d in [prepared_data_dir, output_model_dir]:
                            os.makedirs(d, exist_ok=True)

                        # Use shared tokenized data from Data Preparation
                        tokenized_dataset_path = tokenized_path_shared
                        filter_info = st.session_state.geneformer_prep_filter_info

                        status_text.text("Using prepared tokenized data...")
                        progress_bar.progress(20)

                        # Display filter info from Data Preparation
                        if filter_info['removed'] > 0:
                            st.info(f"ℹ️ Using tokenized data: {filter_info['filtered']}/{filter_info['original']} cells (filtered in Data Preparation)")
                        else:
                            st.info(f"ℹ️ Using tokenized data: {filter_info['original']} cells")

                        status_text.text("Preparing training data...")
                        progress_bar.progress(30)

                        # Set up filter_data (optional, following Geneformer tutorial)
                        if classifier_type == "cell" and use_filter_ft and filter_column_ft and filter_values_ft:
                            filter_data_dict = {filter_column_ft: filter_values_ft}
                            st.info(f"Filtering by {filter_column_ft}: {filter_values_ft}")
                        else:
                            filter_data_dict = None

                        # Branch based on training mode
                        if training_mode == "Multi-task" and classifier_type == "cell":
                            # ===== Multi-task Classification (MTLClassifier) =====
                            st.info(f"🔄 Multi-task training on: {', '.join(task_columns)}")

                            # Import MTLClassifier
                            from geneformer import MTLClassifier

                            # Prepare data splits manually for MTLClassifier
                            from datasets import load_from_disk
                            from sklearn.model_selection import train_test_split

                            status_text.text("Loading and splitting data for multi-task...")
                            progress_bar.progress(35)

                            # Load tokenized dataset
                            dataset = load_from_disk(tokenized_dataset_path)

                            # Apply filter if specified
                            if filter_data_dict:
                                for col, values in filter_data_dict.items():
                                    if col in dataset.column_names:
                                        dataset = dataset.filter(lambda x: x[col] in values)

                            # Apply class balancing if enabled
                            if st.session_state.get('geneformer_ft_balance', False):
                                balance_col = st.session_state.get('geneformer_ft_balance_col', label_column)
                                balance_n = st.session_state.get('geneformer_ft_balance_n', 0)
                                if balance_col and balance_n > 0 and balance_col in dataset.column_names:
                                    status_text.text(f"Balancing classes (each {balance_n} cells)...")

                                    # Get indices for each class and downsample
                                    balanced_indices = []
                                    for class_val in set(dataset[balance_col]):
                                        class_indices = [i for i, v in enumerate(dataset[balance_col]) if v == class_val]
                                        if len(class_indices) > balance_n:
                                            np.random.seed(42)
                                            class_indices = np.random.choice(class_indices, balance_n, replace=False).tolist()
                                        balanced_indices.extend(class_indices)

                                    np.random.seed(42)
                                    np.random.shuffle(balanced_indices)
                                    dataset = dataset.select(balanced_indices)
                                    st.success(f"✓ Balanced dataset: {len(dataset)} cells")

                            # Split into train/val/test
                            indices = list(range(len(dataset)))
                            train_idx, temp_idx = train_test_split(indices, train_size=train_split, random_state=42)
                            val_idx, test_idx = train_test_split(temp_idx, train_size=0.5, random_state=42)

                            train_dataset = dataset.select(train_idx)
                            val_dataset = dataset.select(val_idx)
                            test_dataset = dataset.select(test_idx)

                            # Save splits
                            mtl_data_dir = os.path.join(prepared_data_dir, "mtl_splits")
                            os.makedirs(mtl_data_dir, exist_ok=True)
                            train_path = os.path.join(mtl_data_dir, "train.dataset")
                            val_path = os.path.join(mtl_data_dir, "val.dataset")
                            test_path = os.path.join(mtl_data_dir, "test.dataset")

                            train_dataset.save_to_disk(train_path)
                            val_dataset.save_to_disk(val_path)
                            test_dataset.save_to_disk(test_path)

                            st.write(f"Data split: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")

                            status_text.text("Initializing Multi-task Classifier...")
                            progress_bar.progress(40)

                            # Initialize MTLClassifier
                            mtl_results_dir = os.path.join(output_model_dir, "mtl_results")
                            os.makedirs(mtl_results_dir, exist_ok=True)

                            # For Hub models, pass model ID directly; for local, use absolute path
                            pretrained_path_mtl = model_path if is_hf_model else os.path.abspath(model_path)
                            mc = MTLClassifier(
                                task_columns=task_columns,
                                study_name=output_model_name,
                                pretrained_path=pretrained_path_mtl,
                                train_path=train_path,
                                val_path=val_path,
                                test_path=test_path,
                                model_save_path=output_model_dir,
                                results_dir=mtl_results_dir,
                                trials_result_path=os.path.join(mtl_results_dir, "trials.txt"),
                                tensorboard_log_dir=os.path.join(mtl_results_dir, "tb_logs"),
                                batch_size=batch_size,
                                epochs=num_epochs,
                                n_trials=3,  # Reduced for faster training
                                use_manual_hyperparameters=True,
                                manual_hyperparameters={
                                    "learning_rate": learning_rate,
                                    "max_layers_to_freeze": freeze_layers,
                                    "task_weights": [1.0] * len(task_columns),
                                },
                            )

                            status_text.text("Training Multi-task Classifier (this may take a while)...")
                            progress_bar.progress(50)

                            # Run training
                            mc.run_optuna_study()

                            status_text.text("Evaluating on test set...")
                            progress_bar.progress(80)

                            # Evaluate
                            mc.load_and_evaluate_test_model()

                            # Save model
                            mc.save_model_without_heads()

                            progress_bar.progress(90)
                            all_metrics = {"multi_task": True, "task_columns": task_columns}

                        else:
                            # ===== Single-task Classification (Classifier) =====
                            # Create state dictionary based on classifier type
                            # state_key is the classification column selected by user
                            if classifier_type == "cell":
                                cell_state_dict = {
                                    "state_key": label_column,
                                    "states": "all"
                                }
                                gene_class_dict = None
                            else:
                                # Gene classifier - cell_state_dict is not used
                                cell_state_dict = None

                            # Training arguments (dict, not TrainingArguments object)
                            # The Classifier class creates TrainingArguments internally
                            training_args = {
                                "num_train_epochs": num_epochs,
                                "per_device_train_batch_size": batch_size,
                                "per_device_eval_batch_size": batch_size,
                                "learning_rate": learning_rate,
                                "warmup_steps": warmup_steps,
                                "gradient_accumulation_steps": gradient_accumulation_steps,
                                # Save best model based on eval_macro_f1
                                "load_best_model_at_end": True,
                                "metric_for_best_model": "eval_macro_f1",
                                "greater_is_better": True,
                                "evaluation_strategy": "epoch",
                                "logging_strategy": "epoch",
                            }

                            # Build classifier kwargs
                            classifier_kwargs = {
                                "training_args": training_args,
                                "freeze_layers": freeze_layers,
                                "num_crossval_splits": 1,
                                "split_sizes": {"train": train_split, "valid": (1-train_split)/2, "test": (1-train_split)/2},
                                "forward_batch_size": forward_batch_size_ft,  # Batch size for evaluation
                            }
                            if filter_data_dict:
                                classifier_kwargs["filter_data"] = filter_data_dict

                            # Apply class balancing if enabled (use max_ncells_per_class)
                            if st.session_state.get('geneformer_ft_balance', False):
                                balance_n = st.session_state.get('geneformer_ft_balance_n', 0)
                                if balance_n > 0:
                                    classifier_kwargs["max_ncells_per_class"] = balance_n
                                    st.info(f"✓ Class balancing enabled: max {balance_n} cells per class")

                            # Initialize classifier with appropriate parameters
                            if classifier_type == "cell":
                                classifier = Classifier(
                                    classifier="cell",
                                    cell_state_dict=cell_state_dict,
                                    **classifier_kwargs
                                )
                            else:
                                # Gene classifier
                                classifier = Classifier(
                                    classifier="gene",
                                    gene_class_dict=gene_class_dict,
                                    **classifier_kwargs
                                )

                            status_text.text("Preparing dataset splits...")
                            progress_bar.progress(40)

                            # Prepare data
                            classifier.prepare_data(
                                input_data_file=tokenized_dataset_path,
                                output_directory=prepared_data_dir,
                                output_prefix="classifier"
                            )

                            status_text.text("Training classifier...")
                            progress_bar.progress(50)

                            # Use validate() method as per Geneformer tutorial
                            # prepare_data creates: {prefix}_labeled_train.dataset, {prefix}_labeled_test.dataset, {prefix}_id_class_dict.pkl
                            train_data_path = os.path.join(prepared_data_dir, "classifier_labeled_train.dataset")
                            test_data_path = os.path.join(prepared_data_dir, "classifier_labeled_test.dataset")
                            id_class_dict_path = os.path.join(prepared_data_dir, "classifier_id_class_dict.pkl")

                            # Determine which file to use for training
                            if os.path.exists(train_data_path):
                                prepared_input_file = train_data_path
                            else:
                                prepared_input_file = os.path.join(prepared_data_dir, "classifier_labeled.dataset")

                            # Train and validate using validate() method
                            # Use absolute paths for local files, but keep Hub model IDs as-is
                            model_dir_for_validate = model_path if is_hf_model else os.path.abspath(model_path)
                            all_metrics = classifier.validate(
                                model_directory=model_dir_for_validate,
                                prepared_input_data_file=os.path.abspath(prepared_input_file),
                                id_class_dict_file=os.path.abspath(id_class_dict_path),
                                output_directory=os.path.abspath(output_model_dir),
                                output_prefix="classifier",
                                predict_eval=True
                            )

                            # Display validation metrics
                            st.subheader("Training/Validation Metrics")
                            if all_metrics:
                                if isinstance(all_metrics, dict):
                                    # Helper function to extract numeric value from metrics (may be list or scalar)
                                    def get_metric_value(metrics_dict, *keys):
                                        for key in keys:
                                            val = metrics_dict.get(key)
                                            if val is not None:
                                                if isinstance(val, (list, np.ndarray)):
                                                    return float(np.mean(val)) if len(val) > 0 else None
                                                elif isinstance(val, (int, float, np.floating)):
                                                    return float(val)
                                        return None

                                    col1, col2, col3 = st.columns(3)
                                    with col1:
                                        acc = get_metric_value(all_metrics, 'acc', 'accuracy')
                                        if acc is not None:
                                            st.metric("Accuracy", f"{acc:.4f}")
                                    with col2:
                                        f1 = get_metric_value(all_metrics, 'macro_f1', 'f1')
                                        if f1 is not None:
                                            st.metric("Macro F1", f"{f1:.4f}")
                                    with col3:
                                        wf1 = get_metric_value(all_metrics, 'weighted_f1')
                                        if wf1 is not None:
                                            st.metric("Weighted F1", f"{wf1:.4f}")
                                    # Show all metrics for debugging
                                    with st.expander("All metrics"):
                                        # Convert non-serializable types for JSON display
                                        display_metrics = {}
                                        for k, v in all_metrics.items():
                                            if callable(v):
                                                continue
                                            elif isinstance(v, np.ndarray):
                                                display_metrics[k] = v.tolist()
                                            elif isinstance(v, (list, dict, str, int, float, bool, type(None))):
                                                display_metrics[k] = v
                                            else:
                                                display_metrics[k] = str(v)
                                        st.json(display_metrics)
                                else:
                                    st.write(f"Metrics: {all_metrics}")

                            progress_bar.progress(90)
                            status_text.text("Evaluating on test set...")

                            # Evaluate on held-out test set
                            # validate saves model in dated subdirectory like: 260118_geneformer_cellClassifier_classifier/ksplit1
                            ksplit_model_dir = None
                            for subdir in os.listdir(output_model_dir):
                                subdir_path = os.path.join(output_model_dir, subdir)
                                if os.path.isdir(subdir_path) and "cellclassifier" in subdir.lower():
                                    ksplit_path = os.path.join(subdir_path, "ksplit1")
                                    if os.path.exists(ksplit_path):
                                        ksplit_model_dir = ksplit_path
                                        break

                            if os.path.exists(test_data_path) and ksplit_model_dir and os.path.exists(ksplit_model_dir):
                                # Use absolute path for model directory
                                ksplit_model_dir_abs = os.path.abspath(ksplit_model_dir)
                                test_metrics = classifier.evaluate_saved_model(
                                    model_directory=ksplit_model_dir_abs,
                                    id_class_dict_file=os.path.abspath(id_class_dict_path),
                                    test_data_file=os.path.abspath(test_data_path),
                                    output_directory=os.path.abspath(output_model_dir),
                                    output_prefix="test_eval"
                                )
                                st.subheader("Test Set Metrics")
                                test_acc = test_metrics.get('acc', 0)
                                test_f1 = test_metrics.get('macro_f1', 0)
                                col1, col2 = st.columns(2)
                                with col1:
                                    st.metric("Accuracy", f"{test_acc:.4f}")
                                with col2:
                                    st.metric("Macro F1", f"{test_f1:.4f}")

                                # Interpretation guide
                                with st.expander("Metrics Interpretation Guide", expanded=True):
                                    st.markdown("""
### Accuracy
Proportion of correct predictions out of all predictions. Easily biased toward the majority class.

| Score    | Rating           |
|----------|------------------|
| 0.9+     | Excellent        |
| 0.7-0.9  | Good             |
| 0.5-0.7  | Room for improvement |
| Below 0.5| Equivalent to random (for 2-class) |

---

### Macro F1
**Simple average** of F1 scores across all classes. Sensitive to class imbalance.

**What is F1 score?**
- **Precision**: Among "predicted as A", the fraction that was actually A
- **Recall**: Among actual A, the fraction correctly predicted as A
- **F1 = 2 x (Precision x Recall) / (Precision + Recall)**: Harmonic mean of both

**Macro F1 example (2 classes: DTX, PBS):**
```
F1(DTX) = 0.30, F1(PBS) = 0.80
Macro F1 = (0.30 + 0.80) / 2 = 0.55
```

| Score    | Rating                         |
|----------|--------------------------------|
| 0.8+     | Excellent (good across all classes) |
| 0.6-0.8  | Good                           |
| 0.4-0.6  | Weak prediction for some classes |
| Below 0.4| Problems predicting certain classes |

---

### Why check both metrics?

| Pattern          | Accuracy | Macro F1 | Interpretation                  |
|-----------------|----------|----------|---------------------------------|
| Ideal           | High     | High     | Good prediction across all classes |
| Class imbalance | High     | Low      | Only majority class predicted well |
| Underfitting    | Low      | Low      | Model has not learned            |

**Example: Class imbalance problem**
```
Data: DTX 70 cells, PBS 230 cells

If all predicted as PBS:
  Accuracy = 230/300 = 0.77   <- looks high!
  F1(DTX) = 0                 <- DTX not predicted at all
  F1(PBS) = 0.87
  Macro F1 = 0.43             <- detects the problem!
```
                                    """)

                                    # Diagnosis based on metrics with specific parameter recommendations
                                    st.markdown("---")
                                    st.markdown("**Diagnosis:**")

                                    # Get current training settings for recommendations
                                    current_epochs = num_epochs
                                    current_lr = learning_rate

                                    # Detailed diagnosis based on accuracy thresholds
                                    if test_acc < 0.5:
                                        # Worse than random - serious issue
                                        st.error(f"""
**Serious training failure** (Accuracy {test_acc:.1%} < 50%)

For a 2-class problem, accuracy below 50% is worse than random prediction.
The model may be learning in the wrong direction.

**Recommended parameter adjustments:**
""")
                                        # Create recommendation table
                                        rec_epochs = max(10, current_epochs * 3)
                                        st.markdown(f"""
| Parameter | Current | Recommended | Reason |
|-----------|---------|-------------|--------|
| **Epochs** | {current_epochs} | **{rec_epochs}** | Significantly insufficient training |
| Learning rate | {current_lr:.0e} | **1e-5** | More careful learning |
| Class balance | - | **Enable** | Address imbalance |

**Step-by-step approach:**
1. First increase Epochs to **{min(10, rec_epochs)}** and re-run
2. If no improvement, increase to **{rec_epochs}**
3. If still no improvement, lower learning rate to **1e-5**
4. Check class distribution and enable balancing
""")
                                    elif test_acc >= 0.7 and test_f1 < 0.5:
                                        st.warning(f"""
**Class imbalance problem** (Accuracy {test_acc:.1%}, F1 {test_f1:.2f})

When accuracy is high but Macro F1 is low, the model is only predicting the majority class.

**Recommended parameter adjustments:**
""")
                                        rec_epochs = max(10, current_epochs + 5)
                                        st.markdown(f"""
| Parameter | Current | Recommended | Reason |
|-----------|---------|-------------|--------|
| **Class balance** | - | **Required** | Imbalance is the main cause |
| Epochs | {current_epochs} | **{rec_epochs}** | Strengthen minority class learning |
| Learning rate | {current_lr:.0e} | {current_lr:.0e} | No change needed |

**Approach:**
1. **Enable class balancing and re-run** (most important)
2. If insufficient improvement, increase Epochs to {rec_epochs}
""")
                                    elif test_acc < 0.6 and test_f1 < 0.5:
                                        st.warning(f"""
**Underfitting** (Accuracy {test_acc:.1%}, F1 {test_f1:.2f})

The model has not sufficiently learned the differences between classes.

**Recommended parameter adjustments:**
""")
                                        rec_epochs = max(15, current_epochs * 2)
                                        st.markdown(f"""
| Parameter | Current | Recommended | Reason |
|-----------|---------|-------------|--------|
| **Epochs** | {current_epochs} | **{rec_epochs}** | Insufficient training |
| Learning rate | {current_lr:.0e} | {current_lr:.0e} | Keep for now |
| Class balance | - | Recommended | Effective in combination |

**Step-by-step approach:**
1. Increase Epochs to **{current_epochs + 5}** and re-run
2. If accuracy below 60%, increase to **{rec_epochs}**
3. If still below 70%, adjust learning rate to **1e-5**
""")
                                    elif test_acc >= 0.6 and test_f1 >= 0.5 and (test_acc < 0.8 or test_f1 < 0.7):
                                        st.info(f"""
**Room for improvement** (Accuracy {test_acc:.1%}, F1 {test_f1:.2f})

The model is learning but is not yet optimal.

**Recommended parameter adjustments:**
""")
                                        rec_epochs = current_epochs + 5
                                        st.markdown(f"""
| Parameter | Current | Recommended | Expected Effect |
|-----------|---------|-------------|-----------------|
| Epochs | {current_epochs} | **{rec_epochs}** | +5-10% improvement |
| Learning rate | {current_lr:.0e} | {current_lr:.0e} | Keep |

**Fine-tuning options:**
- Increasing epochs to **{rec_epochs}** may improve performance
- For 80%+ accuracy, try **{rec_epochs + 5}** epochs
""")
                                    elif test_acc >= 0.8 and test_f1 >= 0.7:
                                        st.success(f"""
**Good model performance** (Accuracy {test_acc:.1%}, F1 {test_f1:.2f})

Both metrics are high with appropriate predictions across all classes.
This model can be used for Prediction and In Silico Perturbation.

**Current settings:** Epochs={current_epochs}, LR={current_lr:.0e}
""")
                            else:
                                st.warning("Test set evaluation skipped (test data or model not found)")

                        progress_bar.progress(100)
                        status_text.text("Fine-tuning complete!")

                        # Copy id_class_dict to model directory for later use
                        import shutil
                        dest_id_class_dict = os.path.join(output_model_dir, "id_class_dict.pkl")
                        shutil.copy(id_class_dict_path, dest_id_class_dict)

                        st.session_state.geneformer_finetuned_model_dir = output_model_dir
                        st.session_state.geneformer_finetune_complete = True
                        st.session_state.geneformer_finetune_n_classes = n_classes
                        st.session_state.geneformer_finetune_label_col = label_column
                        st.session_state.geneformer_finetune_classifier_type = classifier_type
                        st.session_state.geneformer_finetune_id_class_dict_path = dest_id_class_dict

                        st.success(f"✅ Fine-tuning completed! Model saved to: {output_model_name}")

                    except Exception as e:
                        error_msg = str(e)
                        st.error(f"Error during fine-tuning: {error_msg}")

                        # Provide specific guidance for OOM errors
                        if "OutOfMemoryError" in error_msg or "CUDA out of memory" in error_msg:
                            st.warning("""
### CUDA Out of Memory - Troubleshooting

GPU memory is insufficient. Try the following solutions:

**1. Reduce Batch size / Gradient accumulation**
- Batch size: {batch_size} -> 2
- Gradient accumulation: 1

**2. Reduce Eval batch size**
- 8 -> 4 -> 2

**3. Select Model input size = 2048 in Data Preparation**
- Saves significantly more memory than 4096

**4. Reduce data volume**
- Limit the number of cells per class with Class balancing

**Important: If you reduce Batch size x Accumulation, increase Epochs**
- If effective batch size is reduced from 12 to 2: increase Epochs 2-3x
- Example: 10 epochs -> 20-30 epochs
                            """.format(batch_size=batch_size))

                        # Check for multiprocessing error and suggest fix
                        error_msg_lower = error_msg.lower()
                        if "subprocess" in error_msg_lower or "multiprocessing" in error_msg_lower or "died during map" in error_msg_lower:
                            st.warning("**Hint:** A multiprocessing error occurred. Set **Num processes to 1** and retry.")

                        st.exception(e)

        # Fine-tuning results
        if st.session_state.geneformer_finetune_complete:
            st.subheader("Fine-tuning Results")

            output_model_dir = st.session_state.geneformer_finetuned_model_dir

            # List output files (use cached values if available)
            if os.path.exists(output_model_dir):
                # Cache file info to avoid recalculating on every render
                cache_key = "geneformer_finetune_file_info"
                cached_dir_key = "geneformer_finetune_cached_dir"

                if (st.session_state.get(cached_dir_key) != output_model_dir or
                    cache_key not in st.session_state):
                    # Calculate and cache
                    result_files = os.listdir(output_model_dir)
                    total_size = 0
                    file_count = 0
                    for root, dirs, files in os.walk(output_model_dir):
                        for f in files:
                            fpath = os.path.join(root, f)
                            total_size += os.path.getsize(fpath)
                            file_count += 1
                    st.session_state[cache_key] = {
                        'result_files': result_files,
                        'total_size': total_size,
                        'file_count': file_count
                    }
                    st.session_state[cached_dir_key] = output_model_dir

                # Use cached values
                file_info = st.session_state[cache_key]
                result_files = file_info['result_files']
                total_size = file_info['total_size']
                file_count = file_info['file_count']

                st.write("**Output files:**")
                for f in result_files[:10]:
                    st.write(f"- {f}")
                if len(result_files) > 10:
                    st.write(f"... and {len(result_files) - 10} more files")

                st.caption(f"Total: {file_count} files, {total_size / (1024*1024):.1f} MB")

                # Display epoch-by-epoch results from trainer_state.json
                trainer_state_path = os.path.join(output_model_dir, "trainer_state.json")
                if os.path.exists(trainer_state_path):
                    import json
                    with open(trainer_state_path, 'r') as f:
                        trainer_state = json.load(f)

                    # Extract eval metrics per epoch
                    log_history = trainer_state.get('log_history', [])
                    eval_results = [entry for entry in log_history if 'eval_loss' in entry]

                    if eval_results:
                        st.subheader("📊 Training Progress (per Epoch)")

                        # Create DataFrame for display
                        epoch_data = []
                        for entry in eval_results:
                            epoch_data.append({
                                'Epoch': int(entry.get('epoch', 0)),
                                'Eval Loss': round(entry.get('eval_loss', 0), 4),
                                'Accuracy': f"{entry.get('eval_accuracy', 0)*100:.1f}%",
                                'Macro F1': round(entry.get('eval_macro_f1', 0), 4),
                            })

                        df_epochs = pd.DataFrame(epoch_data)

                        # Find best epoch
                        best_idx = df_epochs['Macro F1'].idxmax()
                        best_epoch = df_epochs.loc[best_idx, 'Epoch']
                        best_f1 = df_epochs.loc[best_idx, 'Macro F1']

                        st.dataframe(df_epochs, use_container_width=True, hide_index=True)
                        st.success(f"✅ **Best Model (Epoch {best_epoch})**: Macro F1 = {best_f1}")

                        # Check for overfitting
                        if len(eval_results) > 1:
                            last_f1 = df_epochs.iloc[-1]['Macro F1']
                            if last_f1 < best_f1:
                                st.info(f"Overfitting detected: Epoch {best_epoch} was the best. The best model has been saved due to load_best_model_at_end=True.")

                # Download model - use expander to avoid running on every render
                with st.expander("📥 Download Model", expanded=False):
                    # Cache ZIP data to avoid recreation on every render
                    zip_cache_key = "geneformer_finetune_zip_data"
                    zip_cache_dir_key = "geneformer_finetune_zip_dir"

                    # Check if we need to create/recreate ZIP
                    if (st.session_state.get(zip_cache_dir_key) != output_model_dir or
                        zip_cache_key not in st.session_state):

                        def should_include_file(filepath, filename):
                            """Filter files for inference-only ZIP"""
                            if 'checkpoint-' in filepath or 'checkpoint/' in filepath:
                                return False
                            if '/runs/' in filepath or filepath.startswith('runs/'):
                                return False
                            exclude_files = {
                                'training_args.bin', 'trainer_state.json',
                                'optimizer.pt', 'optimizer.safetensors',
                                'scheduler.pt', 'rng_state.pth',
                            }
                            if filename in exclude_files:
                                return False
                            if filename.endswith('.log'):
                                return False
                            return True

                        # Collect files to include
                        files_to_zip = []
                        for root, dirs, files in os.walk(output_model_dir):
                            dirs[:] = [d for d in dirs if not d.startswith('checkpoint-') and d != 'runs']
                            for f in files:
                                fpath = os.path.join(root, f)
                                arcname = os.path.relpath(fpath, output_model_dir)
                                if should_include_file(arcname, f):
                                    files_to_zip.append((fpath, arcname))

                        filtered_size = sum(os.path.getsize(fpath) for fpath, _ in files_to_zip)

                        # Create ZIP (in-memory for reasonable sizes)
                        with st.spinner("Creating ZIP file..."):
                            zip_buffer = io.BytesIO()
                            with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
                                for fpath, arcname in files_to_zip:
                                    zf.write(fpath, arcname)
                            zip_data = zip_buffer.getvalue()

                        # Cache the result
                        st.session_state[zip_cache_key] = {
                            'data': zip_data,
                            'file_count': len(files_to_zip),
                            'filtered_size': filtered_size
                        }
                        st.session_state[zip_cache_dir_key] = output_model_dir

                    # Use cached ZIP data
                    zip_info = st.session_state[zip_cache_key]
                    st.caption(f"📦 Inference files: {zip_info['file_count']} files ({zip_info['filtered_size'] / (1024*1024):.1f} MB)")
                    st.caption(f"ZIP size: {len(zip_info['data']) / (1024*1024):.1f} MB")

                    st.download_button(
                        "⬇️ Download fine-tuned model (ZIP)",
                        zip_info['data'],
                        "geneformer_finetuned_model.zip",
                        "application/zip",
                        type="primary",
                        key="download_finetuned_model"
                    )


# ========================================
# TAB 2: Prediction
# ========================================
with tab2:
    st.header("Prediction with Fine-tuned Model")
    st.markdown("""
    Classify data using a fine-tuned model.

    - **Same data**: Evaluate and verify the model (uses data prepared in Data Preparation)
    - **New data**: Classify unknown samples (upload a new h5ad file)
    """)

    # Check for fine-tuned model
    finetuned_models_dir = os.path.join(geneformer_temp_dir, "finetuned_models")

    # Option to upload external model or use session model
    model_source = st.radio(
        "Model source:",
        ["Use fine-tuned model from this session", "Upload fine-tuned model"],
        horizontal=True,
        key="pred_model_source"
    )

    model_ready = False

    # Variables to track model settings
    classifier_type_pred = "cell"
    label_col_pred = None
    id_class_dict_path_pred = None

    if model_source == "Use fine-tuned model from this session":
        if st.session_state.geneformer_finetune_complete:
            st.success(f"✓ Fine-tuned model available: {st.session_state.geneformer_finetuned_model_dir}")
            model_ready = True
            prediction_model_dir = st.session_state.geneformer_finetuned_model_dir
            n_classes_pred = st.session_state.geneformer_finetune_n_classes
            classifier_type_pred = st.session_state.get("geneformer_finetune_classifier_type", "cell")
            label_col_pred = st.session_state.get("geneformer_finetune_label_col")
            id_class_dict_path_pred = st.session_state.get("geneformer_finetune_id_class_dict_path")

            # Also check for id_class_dict.pkl in model directory
            if id_class_dict_path_pred is None or not os.path.exists(id_class_dict_path_pred):
                id_class_dict_in_model = os.path.join(prediction_model_dir, "id_class_dict.pkl")
                if os.path.exists(id_class_dict_in_model):
                    id_class_dict_path_pred = id_class_dict_in_model
        else:
            st.warning("No fine-tuned model in this session. Please fine-tune a model first or upload one.")
    else:
        uploaded_model = st.file_uploader(
            "Upload fine-tuned model (ZIP)",
            type=['zip'],
            key="geneformer_model_upload"
        )

        if uploaded_model:
            extract_dir = os.path.join(geneformer_temp_dir, "uploaded_model")
            prediction_model_dir = extract_model_zip_cached(
                uploaded_model,
                extract_dir,
                "geneformer_pred_model"
            )

            if prediction_model_dir:
                st.success("✓ Model uploaded and extracted")
                model_ready = True

                # Check for id_class_dict.pkl in uploaded model
                id_class_dict_in_model = os.path.join(prediction_model_dir, "id_class_dict.pkl")
                if os.path.exists(id_class_dict_in_model):
                    id_class_dict_path_pred = id_class_dict_in_model
                    st.info("✓ Found id_class_dict.pkl in uploaded model")

                # Ask user for model configuration
                n_classes_pred = st.number_input("Number of classes", 2, 100, 2, help="Must match the fine-tuned model")
                classifier_type_pred = st.radio("Classifier type:", ["cell", "gene"], horizontal=True, key="pred_classifier_type")
            else:
                st.error("Could not find model files in the uploaded ZIP")

    if model_ready:
        st.subheader("Data for prediction")

        # Data source selection
        data_source_pred = st.radio(
            "Data source:",
            ["Use prepared data", "Upload new data"],
            horizontal=True,
            key="pred_data_source",
            help="Use prepared data from Data Preparation tab or upload new data"
        )

        data_ready_pred = False
        adata_pred = None
        species_pred = None
        tokenized_path_pred = None

        if data_source_pred == "Use prepared data":
            if st.session_state.geneformer_data_prepared:
                adata_pred = st.session_state.geneformer_adata_working
                species_pred = st.session_state.geneformer_prep_species
                tokenized_path_pred = st.session_state.geneformer_tokenized_path
                data_ready_pred = True
                st.success(f"✓ Using prepared data ({adata_pred.n_obs} cells)")
            else:
                st.warning("⚠️ No prepared data. Please prepare data in the Data Preparation tab first.")
        else:
            uploaded_h5ad_predict = st.file_uploader(
                "Upload h5ad file for prediction",
                type=['h5ad'],
                key="geneformer_h5ad_predict"
            )

            if uploaded_h5ad_predict:
                # Only process if file changed (same pattern as ISP tab)
                if ("geneformer_adata_predict" not in st.session_state or
                    st.session_state.get("geneformer_uploaded_file_predict") != uploaded_h5ad_predict.name):

                    with st.spinner("Reading file..."):
                        temp_h5ad_path = os.path.join(geneformer_temp_dir, "input_predict.h5ad")
                        with open(temp_h5ad_path, "wb") as f:
                            f.write(uploaded_h5ad_predict.read())

                        # Use cached loading
                        file_hash = get_file_hash(temp_h5ad_path)
                        adata_pred = load_h5ad_cached(temp_h5ad_path, file_hash)
                        gene_list = adata_pred.var_names.tolist()
                        detected_species_idx = check_species_index(gene_list)
                        species_pred = "mouse" if detected_species_idx == 0 else "human"

                        st.session_state.geneformer_adata_predict = adata_pred
                        st.session_state.geneformer_uploaded_file_predict = uploaded_h5ad_predict.name
                        st.session_state.geneformer_species_predict = species_pred
                        st.session_state.geneformer_h5ad_path_predict = temp_h5ad_path

                adata_pred = st.session_state.geneformer_adata_predict
                species_pred = st.session_state.geneformer_species_predict
                st.success(f"✓ Loaded {adata_pred.n_obs} cells")
                data_ready_pred = True
                tokenized_path_pred = None  # Will tokenize on submit

        if data_ready_pred:
            with st.form("geneformer_predict_form"):
                if tokenized_path_pred is None:
                    # Need species selection for new data
                    species_pred = st.radio(
                        "Species:",
                        ('mouse', 'human'),
                        index=0 if species_pred == "mouse" else 1,
                        horizontal=True
                    )
                else:
                    st.info(f"Species: **{species_pred.capitalize()}** (from Data Preparation)")

                submit_predict = st.form_submit_button("📊 Run Prediction", type="primary")

            if submit_predict:
                with st.spinner("Running prediction..."):
                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    try:
                        # Use species-specific Geneformer package
                        import sys
                        if species_pred == "mouse":
                            mouse_geneformer_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                                  "geneformer_models/mouse-Geneformer-L12-E20")
                            if mouse_geneformer_path not in sys.path:
                                sys.path.insert(0, mouse_geneformer_path)
                        else:
                            geneformer_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                            "geneformer_models/Geneformer")
                            if geneformer_path not in sys.path:
                                sys.path.insert(0, geneformer_path)

                        from geneformer import Classifier

                        # Prepare output directory
                        output_dir = os.path.join(geneformer_temp_dir, "prediction_output")
                        os.makedirs(output_dir, exist_ok=True)

                        # Use shared tokenized data or tokenize new data
                        if tokenized_path_pred is not None:
                            # Use shared tokenized data from Data Preparation
                            status_text.text("Using prepared tokenized data...")
                            progress_bar.progress(20)
                            tokenized_dataset_path = tokenized_path_pred
                            filter_info = st.session_state.geneformer_prep_filter_info
                            st.info(f"ℹ️ Using tokenized data: {filter_info['filtered']} cells")
                        else:
                            # Tokenize new data
                            status_text.text("Tokenizing new data...")
                            progress_bar.progress(20)

                            tokenized_dir = os.path.join(geneformer_temp_dir, "tokenized_predict")
                            input_data_dir = os.path.join(geneformer_temp_dir, "input_predict_data")
                            for d in [tokenized_dir, input_data_dir]:
                                os.makedirs(d, exist_ok=True)

                            input_h5ad = os.path.join(input_data_dir, "data.h5ad")
                            adata_pred.write_h5ad(input_h5ad)

                            input_hash = get_file_hash(input_h5ad)

                            # Build metadata columns (include cell_type if available)
                            metadata_cols_pred = []
                            if 'cell_type' in adata_pred.obs.columns:
                                metadata_cols_pred.append('cell_type')

                            # Use cached tokenization
                            tokenized_dataset_path, filter_info = tokenize_data_cached(
                                input_h5ad_path=input_h5ad,
                                _input_hash=input_hash,
                                output_dir=tokenized_dir,
                                output_prefix="geneformer",
                                species=species_pred,
                                nproc=4,
                                metadata_columns=metadata_cols_pred if metadata_cols_pred else None,
                                model_input_size=2048  # Default for Prediction
                            )

                            # Display filter info
                            if filter_info['removed'] > 0:
                                st.warning(f"⚠️ Filtered {filter_info['removed']} cells with < 10 tokens. Remaining: {filter_info['filtered']}/{filter_info['original']} cells")
                            else:
                                st.info(f"✓ All {filter_info['original']} cells have ≥ 10 tokens")

                        status_text.text("Running prediction...")
                        progress_bar.progress(50)

                        # Check if id_class_dict is available - search multiple locations
                        if id_class_dict_path_pred is None or not os.path.exists(id_class_dict_path_pred):
                            # Search in common locations
                            search_paths = [
                                os.path.join(prediction_model_dir, "id_class_dict.pkl"),
                                os.path.join(geneformer_temp_dir, "prepared_data", "classifier_id_class_dict.pkl"),
                                os.path.join(prediction_model_dir, "classifier_id_class_dict.pkl"),
                            ]
                            # Also search recursively in model directory
                            for root, dirs, files in os.walk(prediction_model_dir):
                                for f in files:
                                    if "id_class_dict" in f and f.endswith(".pkl"):
                                        search_paths.append(os.path.join(root, f))

                            for path in search_paths:
                                if os.path.exists(path):
                                    id_class_dict_path_pred = path
                                    st.info(f"✓ Found id_class_dict at: {path}")
                                    break

                        if id_class_dict_path_pred is None or not os.path.exists(id_class_dict_path_pred):
                            st.error("❌ id_class_dict.pkl not found. This file is required for prediction/evaluation.")
                            st.info("Please fine-tune a model first, or ensure the uploaded model contains id_class_dict.pkl")
                            raise ValueError("id_class_dict.pkl not found")

                        # Determine cell_state_dict for the classifier
                        # Use the label column from fine-tuning if available
                        cell_state_dict_pred = None
                        if classifier_type_pred == "cell" and label_col_pred:
                            cell_state_dict_pred = {"state_key": label_col_pred, "states": "all"}

                        # Initialize classifier with proper parameters
                        classifier = Classifier(
                            classifier=classifier_type_pred,
                            cell_state_dict=cell_state_dict_pred,
                            nproc=4,
                            forward_batch_size=100
                        )

                        # Prepare prediction data (adds 'label' column required by evaluate_saved_model)
                        status_text.text("Preparing data for prediction...")
                        progress_bar.progress(60)

                        prepared_pred_dir = os.path.join(output_dir, "prepared_prediction")
                        os.makedirs(prepared_pred_dir, exist_ok=True)

                        classifier.prepare_data(
                            input_data_file=os.path.abspath(tokenized_dataset_path),
                            output_directory=os.path.abspath(prepared_pred_dir),
                            output_prefix="pred"
                        )

                        # Find the prepared labeled dataset
                        prepared_test_file = os.path.join(prepared_pred_dir, "pred_labeled.dataset")
                        if not os.path.exists(prepared_test_file):
                            # Try alternative names
                            for f in os.listdir(prepared_pred_dir):
                                if f.endswith("_labeled.dataset") or f.endswith("_labeled_test.dataset"):
                                    prepared_test_file = os.path.join(prepared_pred_dir, f)
                                    break

                        # Find the model subdirectory (Geneformer creates a timestamped directory)
                        model_subdir = prediction_model_dir
                        # Look for ksplit directories or the main model
                        for subdir in os.listdir(prediction_model_dir):
                            subdir_path = os.path.join(prediction_model_dir, subdir)
                            if os.path.isdir(subdir_path) and "ksplit" in subdir.lower():
                                model_subdir = subdir_path
                                break
                            elif os.path.isdir(subdir_path) and "cellclassifier" in subdir.lower():
                                # Check for ksplit subdirectories inside
                                for ksplit in os.listdir(subdir_path):
                                    ksplit_path = os.path.join(subdir_path, ksplit)
                                    if os.path.isdir(ksplit_path) and "ksplit" in ksplit.lower():
                                        model_subdir = ksplit_path
                                        break
                                break

                        status_text.text("Running evaluation...")
                        progress_bar.progress(80)

                        # Evaluate/predict using prepared data
                        test_metrics = classifier.evaluate_saved_model(
                            model_directory=os.path.abspath(model_subdir),
                            id_class_dict_file=os.path.abspath(id_class_dict_path_pred),
                            test_data_file=os.path.abspath(prepared_test_file),
                            output_directory=os.path.abspath(output_dir),
                            output_prefix="predictions"
                        )

                        progress_bar.progress(95)
                        status_text.text("Converting results to TSV...")

                        # Convert pickle files to TSV for easier reading
                        import pickle
                        for root, dirs, files in os.walk(output_dir):
                            for f in files:
                                if f.endswith('.pkl') and 'predictions' in f.lower():
                                    pkl_path = os.path.join(root, f)
                                    try:
                                        with open(pkl_path, 'rb') as pf:
                                            pred_data = pickle.load(pf)

                                        # Load id_class_dict for label mapping
                                        with open(id_class_dict_path_pred, 'rb') as idf:
                                            id_class_dict = pickle.load(idf)

                                        # Create DataFrame from predictions
                                        if isinstance(pred_data, dict):
                                            df_data = {}

                                            # Get predictions
                                            if 'pred_ids' in pred_data:
                                                df_data['predicted_id'] = pred_data['pred_ids']
                                                df_data['predicted_label'] = [id_class_dict.get(i, f"class_{i}") for i in pred_data['pred_ids']]

                                            if 'label_ids' in pred_data:
                                                df_data['true_id'] = pred_data['label_ids']
                                                df_data['true_label'] = [id_class_dict.get(i, f"class_{i}") for i in pred_data['label_ids']]

                                            # Get probabilities/logits
                                            if 'predictions' in pred_data:
                                                logits = np.array(pred_data['predictions'])
                                                # Convert to probabilities using softmax
                                                from scipy.special import softmax
                                                probs = softmax(logits, axis=1)
                                                for i, class_label in id_class_dict.items():
                                                    if i < probs.shape[1]:
                                                        df_data[f'prob_{class_label}'] = probs[:, i]

                                            if df_data:
                                                pred_df = pd.DataFrame(df_data)
                                                tsv_path = pkl_path.replace('.pkl', '.tsv')
                                                pred_df.to_csv(tsv_path, sep='\t', index=False)
                                                st.info(f"✓ Saved TSV: {os.path.basename(tsv_path)}")

                                    except Exception as e:
                                        st.warning(f"Could not convert {f} to TSV: {str(e)}")

                        progress_bar.progress(100)
                        status_text.text("Prediction complete!")

                        st.success("✅ Prediction completed!")

                        # Display metrics if available
                        if test_metrics:
                            st.subheader("Evaluation Metrics")
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                if 'acc' in test_metrics:
                                    st.metric("Accuracy", f"{test_metrics['acc']:.4f}")
                            with col2:
                                if 'macro_f1' in test_metrics:
                                    st.metric("Macro F1", f"{test_metrics['macro_f1']:.4f}")
                            with col3:
                                if 'weighted_f1' in test_metrics:
                                    st.metric("Weighted F1", f"{test_metrics['weighted_f1']:.4f}")

                        # Show results
                        st.subheader("Output Files")
                        result_files = []
                        for root, dirs, files in os.walk(output_dir):
                            for f in files:
                                rel_path = os.path.relpath(os.path.join(root, f), output_dir)
                                result_files.append(rel_path)
                        for f in result_files:
                            st.write(f"- {f}")

                        # Download
                        zip_buffer = io.BytesIO()
                        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
                            for f in result_files:
                                zf.write(os.path.join(output_dir, f), f)

                        st.download_button(
                            "⬇️ Download predictions (ZIP)",
                            zip_buffer.getvalue(),
                            "geneformer_predictions.zip",
                            "application/zip",
                            type="primary"
                        )

                    except Exception as e:
                        st.error(f"Error: {str(e)}")
                        st.exception(e)

    else:
        st.info("Please provide a fine-tuned model to make predictions")

# ========================================
# TAB 4: State Transition Analysis
# ========================================
with tab4:
    st.header("State Transition Analysis")
    st.markdown("""
    **Goal-state directed perturbation analysis**

    Identifies genes that promote transition from a specific cell state (start_state) to a target state (goal_state).
    Uses a fine-tuned model to perform directional perturbation analysis of cell states.
    """)

    # Variables initialization
    data_ready_state = False
    adata_state = None
    species_state = None
    tokenized_path_state = None
    metadata_cols_state = []
    state_model_path = None

    # Check if data is prepared
    if st.session_state.geneformer_data_prepared:
        adata_state = st.session_state.geneformer_adata_working
        species_state = st.session_state.geneformer_prep_species
        tokenized_path_state = st.session_state.geneformer_tokenized_path
        metadata_cols_state = st.session_state.geneformer_prep_metadata_cols
        data_ready_state = True

        st.success(f"✓ Using prepared data ({adata_state.n_obs} cells)")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Cells", adata_state.n_obs)
        with col2:
            st.metric("Genes", adata_state.n_vars)
        with col3:
            st.metric("Species", species_state.capitalize())
    else:
        st.warning("⚠️ Please prepare your data in the **Data Preparation** tab first.")

    # Settings (only if data is ready)
    if data_ready_state:
        # Use pre-computed unique values from Data Preparation
        precomputed_unique_values_state = st.session_state.get('geneformer_prep_unique_values', {})

        def get_state_unique_values(col_name):
            """Get unique values for a column - use pre-computed if available"""
            if col_name in precomputed_unique_values_state:
                return precomputed_unique_values_state[col_name]
            values = adata_state.obs[col_name].astype(str).unique()
            return sorted(values.tolist())

        # State column selection (outside form - determines available states)
        st.subheader("State Selection")
        col1, col2 = st.columns(2)
        with col1:
            state_column = st.selectbox(
                "State column",
                options=metadata_cols_state,
                index=0,
                key="state_column_select",
                help="Column to use for state transition analysis"
            )

        unique_states = get_state_unique_values(state_column)

        with col2:
            st.caption(f"**{len(unique_states)}** unique states in '{state_column}'")

        # Model selection (required)
        st.subheader("Fine-tuned Model (Required)")
        finetuned_dir_state = os.path.join(geneformer_temp_dir, "finetuned_models")

        model_source_state = st.radio(
            "Model source:",
            ["From this session", "Upload ZIP file", "Enter path"],
            horizontal=True,
            key="state_model_source"
        )

        if model_source_state == "From this session":
            mtime = os.path.getmtime(finetuned_dir_state) if os.path.exists(finetuned_dir_state) else 0
            finetuned_models_state = list_finetuned_models(finetuned_dir_state, mtime)

            if finetuned_models_state:
                selected_model_state = st.selectbox(
                    "Fine-tuned model",
                    options=finetuned_models_state,
                    key="state_model_select"
                )
                state_model_path = os.path.join(finetuned_dir_state, selected_model_state)
            else:
                st.warning("No fine-tuned models found. Please fine-tune a model first.")

        elif model_source_state == "Upload ZIP file":
            uploaded_model_state = st.file_uploader(
                "Upload fine-tuned model (ZIP)",
                type=['zip'],
                key="geneformer_state_model_upload"
            )
            if uploaded_model_state:
                extract_dir_state = os.path.join(geneformer_temp_dir, "uploaded_state_model")
                state_model_path = extract_model_zip_cached(
                    uploaded_model_state,
                    extract_dir_state,
                    "geneformer_state_model"
                )
                if state_model_path:
                    st.success("✓ Model uploaded")

        else:  # Enter path
            state_model_path = st.text_input(
                "Model path",
                value="",
                key="state_model_path_input"
            )
            if state_model_path and not os.path.exists(state_model_path):
                st.warning(f"Path not found: {state_model_path}")
                state_model_path = None

        # State Transition Settings (no form - immediate updates)
        st.markdown("#### State Transition Settings")
        col1, col2, col3 = st.columns(3)
        with col1:
            start_state = st.selectbox(
                "Start state",
                options=unique_states,
                index=0,
                key="state_start_select",
                help="Starting cell state"
            )
        with col2:
            goal_state = st.selectbox(
                "Goal state",
                options=unique_states,
                index=min(1, len(unique_states) - 1),
                key="state_goal_select",
                help="Target cell state"
            )
        with col3:
            alt_states = st.multiselect(
                "Alternative states",
                options=unique_states,
                default=[],
                key="state_alt_select",
                help="Alternative states for comparison (start/goal will be filtered)"
            )

        st.markdown("---")

        # Gene Selection (outside form for dynamic updates)
        st.markdown("#### Gene Selection")

        gene_selection_mode = st.radio(
            "Gene selection mode",
            options=["manual", "hvg_tf", "all"],
            format_func=lambda x: {
                "manual": "Manual input (specify genes) - FDR calculated",
                "hvg_tf": "HVG ∩ TF (Highly Variable Genes × Transcription Factors) - Recommended, FDR calculated",
                "all": "All genes (very slow)"
            }[x],
            index=1,  # Default to HVG+TF
            key="state_gene_mode",
            help="HVG intersect TF: Reduces computation time by focusing on TFs while analyzing biologically important genes"
        )

        # Mode-specific options
        if gene_selection_mode == "manual":
            genes_to_perturb_state = st.text_area(
                "Genes to perturb",
                placeholder="TP53\nCDKN2A\nMYC",
                help="Enter one gene per line",
                key="state_manual_genes"
            )
            n_top_hvg = 2000  # Default, not used
            additional_genes_state = ""

        elif gene_selection_mode == "hvg_tf":
            col_hvg1, col_hvg2 = st.columns(2)
            with col_hvg1:
                n_top_hvg = st.number_input("Top N HVGs", 500, 5000, 2000, key="state_n_hvg",
                                             help="Select top N highly variable genes")
            with col_hvg2:
                st.info("TF list: SCENIC database")

            additional_genes_state = st.text_area(
                "Additional genes to include (optional)",
                placeholder="STAT3\nNFKB1\nJUN",
                help="Genes to add to the HVG intersect TF list (non-TF genes are also OK). One gene per line.",
                key="state_additional_genes"
            )
            genes_to_perturb_state = ""  # Not used in this mode

        else:  # all mode
            st.warning("All genes mode: This will take a very long time")
            genes_to_perturb_state = ""
            n_top_hvg = 2000
            additional_genes_state = ""

        st.markdown("---")

        # Form 2: Run options
        with st.form("geneformer_state_run_form"):
            st.markdown("#### Perturbation Options")

            col1, col2 = st.columns(2)
            with col1:
                perturb_type_state = st.selectbox(
                    "Perturbation type",
                    options=["delete", "overexpress"],
                    help="delete: knockout, overexpress: overexpression"
                )
            with col2:
                available_models_state = list(GENEFORMER_MODELS[species_state].keys())
                pretrained_model_state = st.selectbox(
                    "Pre-trained base model",
                    options=available_models_state,
                    index=0
                )

            with st.expander("Advanced options"):
                col1, col2 = st.columns(2)
                with col1:
                    forward_batch_size_state = st.number_input("Batch size", 1, 256, 8, key="state_batch_size")
                    max_ncells_state = st.number_input("Max cells total (0=all)", 0, 50000, 2000, key="state_max_cells")
                with col2:
                    nproc_state = st.number_input("Num processes", 1, 32, 4, key="state_nproc")

            submit_state = st.form_submit_button("🔄 Run State Transition Analysis", type="primary")

        if submit_state:
            if not state_model_path or not os.path.exists(state_model_path):
                st.error("Please provide a valid fine-tuned model")
            elif start_state == goal_state:
                st.error("Start state and Goal state must be different")
            else:
                # Find the actual model directory with config.json
                # Geneformer creates nested directories like: model_dir/YYMMDD_geneformer_cellClassifier_classifier/ksplit1/
                original_state_model_path = state_model_path
                if not os.path.exists(os.path.join(state_model_path, "config.json")):
                    # Search for ksplit directories or cellclassifier subdirectories
                    for subdir in os.listdir(state_model_path):
                        subdir_path = os.path.join(state_model_path, subdir)
                        if os.path.isdir(subdir_path):
                            if "ksplit" in subdir.lower():
                                # Found ksplit directory directly
                                if os.path.exists(os.path.join(subdir_path, "config.json")):
                                    state_model_path = subdir_path
                                    break
                            elif "cellclassifier" in subdir.lower() or "classifier" in subdir.lower():
                                # Check for ksplit subdirectories inside
                                for ksplit in os.listdir(subdir_path):
                                    ksplit_path = os.path.join(subdir_path, ksplit)
                                    if os.path.isdir(ksplit_path) and "ksplit" in ksplit.lower():
                                        if os.path.exists(os.path.join(ksplit_path, "config.json")):
                                            state_model_path = ksplit_path
                                            break
                                if state_model_path != original_state_model_path:
                                    break

                if state_model_path != original_state_model_path:
                    st.info(f"Found model in: {os.path.basename(os.path.dirname(state_model_path))}/{os.path.basename(state_model_path)}")

                if not os.path.exists(os.path.join(state_model_path, "config.json")):
                    st.error(f"Could not find config.json in model directory: {state_model_path}")
                    st.stop()

                # Check if fine-tuning was done in this session and warn if columns don't match
                state_num_classes = len(unique_states)
                if model_source_state == "From this session" and st.session_state.get("geneformer_finetune_complete"):
                    finetune_label_col = st.session_state.get("geneformer_finetune_label_col", "")
                    finetune_n_classes = st.session_state.get("geneformer_finetune_n_classes", 0)
                    if finetune_label_col and finetune_label_col != state_column:
                        st.warning(f"⚠️ State column '{state_column}' differs from fine-tuning label '{finetune_label_col}'. "
                                  f"For best results, use the same column.")
                    elif finetune_n_classes != state_num_classes:
                        st.warning(f"⚠️ Number of states ({state_num_classes}) differs from fine-tuning classes ({finetune_n_classes}).")

                # Filter out start_state and goal_state from alt_states if accidentally selected
                alt_states_filtered = [s for s in alt_states if s != start_state and s != goal_state]
                if len(alt_states_filtered) < len(alt_states):
                    st.info(f"ℹ️ Removed start/goal states from alternative states")
                alt_states = alt_states_filtered

                # Warning for no alt_states but continue anyway
                if not alt_states:
                    st.info("ℹ️ No alternative states selected. Analysis will compare start → goal only.")

                # Process genes based on selection mode
                if gene_selection_mode == "manual":
                    # Manual input mode
                    if genes_to_perturb_state.strip():
                        gene_list_raw_state = [g.strip() for g in genes_to_perturb_state.replace(',', '\n').replace('\t', '\n').split('\n') if g.strip()]
                        gene_list_state, unresolved_state, symbol_to_ensembl_state, ensembl_to_symbol_state = resolve_gene_names(gene_list_raw_state, species_state)

                        if unresolved_state:
                            st.warning(f"⚠️ Could not resolve: {', '.join(unresolved_state[:10])}")

                        if not gene_list_state:
                            st.error("No valid genes found")
                            st.stop()

                        # Filter genes by token dictionary and tokenized dataset
                        st.info("🔍 Filtering genes by tokenized data...")

                        # Load token dictionary
                        if species_state == "mouse":
                            token_dict_path_filter = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                            "geneformer_models/mouse-Geneformer-L12-E20/mouse_dictionaries/MLM-re_token_dictionary_v1.pkl")
                        else:
                            token_dict_path_filter = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                            "geneformer_models/Geneformer/geneformer/token_dictionary_gc104M.pkl")

                        with open(token_dict_path_filter, 'rb') as f:
                            gene_token_dict_filter = pickle.load(f)

                        # Filter by token dictionary
                        genes_in_token_dict = [g for g in gene_list_state if g in gene_token_dict_filter]
                        removed_token = len(gene_list_state) - len(genes_in_token_dict)
                        if removed_token > 0:
                            st.write(f"  - Removed {removed_token} genes not in token dictionary")

                        # Load tokenized dataset and get all tokens present
                        # Filter by selected states (start_state, goal_state, alt_states)
                        from datasets import load_from_disk
                        tokenized_dataset_filter = load_from_disk(tokenized_path_state)

                        # Filter dataset by START STATE ONLY (Geneformer filters to start_state in apply_additional_filters)
                        # This matches Geneformer's filter_data_by_start_state behavior
                        st.write(f"  - Filtering cells by start_state: {start_state}")

                        def is_start_state(example):
                            return example.get(state_column) == start_state

                        tokenized_dataset_filtered = tokenized_dataset_filter.filter(is_start_state)
                        st.write(f"  - Cells in start_state: {len(tokenized_dataset_filtered)} / {len(tokenized_dataset_filter)}")

                        if len(tokenized_dataset_filtered) == 0:
                            st.error(f"No cells found with start_state: {start_state}")
                            st.error(f"Available states in column '{state_column}': check Data Preparation")
                            st.stop()

                        # Collect all unique tokens in the state-filtered dataset
                        all_tokens_in_data = set()
                        for example in tokenized_dataset_filtered:
                            all_tokens_in_data.update(example['input_ids'])

                        # Filter genes that exist in start_state cells
                        genes_in_data = [g for g in genes_in_token_dict if gene_token_dict_filter.get(g) in all_tokens_in_data]
                        removed_data = len(genes_in_token_dict) - len(genes_in_data)
                        if removed_data > 0:
                            st.write(f"  - Removed {removed_data} genes not expressed in start_state cells")

                        gene_list_state = genes_in_data

                        if not gene_list_state:
                            st.error("No genes remaining after filtering. Check if genes are expressed in the data.")
                            st.stop()

                        st.success(f"✅ {len(gene_list_state)} genes valid for perturbation")
                    else:
                        st.error("Manual mode requires gene input")
                        st.stop()

                elif gene_selection_mode == "hvg_tf":
                    # HVG ∩ TF mode
                    st.info("🧬 Computing HVG ∩ TF gene list...")

                    # Load TF list
                    tf_file = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                           f"db/SCENIC/allTFs_{'mm' if species_state == 'mouse' else 'hg38'}.txt")
                    with open(tf_file, 'r') as f:
                        tf_list = [line.strip() for line in f if line.strip()]
                    st.write(f"  - TF list: {len(tf_list)} genes")

                    # Get HVGs from tokenized data's source adata
                    adata_hvg = st.session_state.get("geneformer_adata_working")
                    if adata_hvg is None:
                        st.error("Tokenized data from Data Preparation not found")
                        st.stop()

                    # Compute HVGs if not already done
                    if 'highly_variable' not in adata_hvg.var.columns:
                        sc.pp.highly_variable_genes(adata_hvg, n_top_genes=n_top_hvg, flavor='seurat_v3')
                    hvg_genes = adata_hvg.var_names[adata_hvg.var['highly_variable']].tolist()
                    st.write(f"  - HVGs: {len(hvg_genes)} genes")

                    # Intersection
                    tf_set = set([g.upper() for g in tf_list])  # Normalize case
                    hvg_tf_genes = [g for g in hvg_genes if g.upper() in tf_set]
                    st.write(f"  - **HVG ∩ TF: {len(hvg_tf_genes)} genes**")

                    # Add additional genes if specified
                    if additional_genes_state and additional_genes_state.strip():
                        additional_list = [g.strip() for g in additional_genes_state.strip().split('\n') if g.strip()]
                        if additional_list:
                            # Add genes that are not already in hvg_tf_genes
                            existing_upper = set(g.upper() for g in hvg_tf_genes)
                            new_genes = [g for g in additional_list if g.upper() not in existing_upper]
                            hvg_tf_genes.extend(new_genes)
                            st.write(f"  - **Added {len(new_genes)} additional genes** (total: {len(hvg_tf_genes)})")
                            if new_genes:
                                st.write(f"    Added: {', '.join(new_genes[:10])}{'...' if len(new_genes) > 10 else ''}")

                    if not hvg_tf_genes:
                        st.error("No HVG ∩ TF genes found. Try increasing N HVGs or adding genes manually.")
                        st.stop()

                    # Resolve to Ensembl IDs
                    gene_list_state, unresolved_state, symbol_to_ensembl_state, ensembl_to_symbol_state = resolve_gene_names(hvg_tf_genes, species_state)

                    if unresolved_state:
                        st.warning(f"⚠️ Could not resolve {len(unresolved_state)} genes")

                    st.write(f"  - Resolved to Ensembl: {len(gene_list_state)} genes")

                    # Filter genes by token dictionary and tokenized dataset
                    st.write("  - Filtering by tokenized data...")

                    # Load token dictionary
                    if species_state == "mouse":
                        token_dict_path_filter = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                        "geneformer_models/mouse-Geneformer-L12-E20/mouse_dictionaries/MLM-re_token_dictionary_v1.pkl")
                    else:
                        token_dict_path_filter = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                        "geneformer_models/Geneformer/geneformer/token_dictionary_gc104M.pkl")

                    with open(token_dict_path_filter, 'rb') as f:
                        gene_token_dict_filter = pickle.load(f)

                    # Filter by token dictionary
                    genes_in_token_dict = [g for g in gene_list_state if g in gene_token_dict_filter]
                    removed_token = len(gene_list_state) - len(genes_in_token_dict)
                    if removed_token > 0:
                        st.write(f"    - Removed {removed_token} genes not in token dictionary")

                    # Load tokenized dataset and filter by START STATE ONLY
                    # Geneformer's apply_additional_filters uses filter_data_by_start_state
                    # which only keeps start_state cells, then checks if genes exist there
                    from datasets import load_from_disk
                    tokenized_dataset_filter = load_from_disk(tokenized_path_state)

                    st.write(f"    - Filtering cells by start_state: {start_state}")

                    def is_start_state(example):
                        return example.get(state_column) == start_state

                    tokenized_dataset_filtered = tokenized_dataset_filter.filter(is_start_state)
                    st.write(f"    - Cells in start_state: {len(tokenized_dataset_filtered)} / {len(tokenized_dataset_filter)}")

                    if len(tokenized_dataset_filtered) == 0:
                        st.error(f"No cells found with start_state: {start_state}")
                        st.stop()

                    # Collect all unique tokens in the start_state cells
                    all_tokens_in_data = set()
                    for example in tokenized_dataset_filtered:
                        all_tokens_in_data.update(example['input_ids'])

                    # Filter genes that exist in start_state cells
                    genes_in_data = [g for g in genes_in_token_dict if gene_token_dict_filter.get(g) in all_tokens_in_data]
                    removed_data = len(genes_in_token_dict) - len(genes_in_data)
                    if removed_data > 0:
                        st.write(f"    - Removed {removed_data} genes not expressed in start_state cells")

                    gene_list_state = genes_in_data

                    if not gene_list_state:
                        st.error("No genes remaining after filtering. No HVG∩TF genes expressed in start_state cells.")
                        st.stop()

                    st.success(f"✅ Using {len(gene_list_state)} genes for perturbation (HVG∩TF + additional)")

                else:  # "all" mode
                    gene_list_state = "all"
                    symbol_to_ensembl_state = {}
                    ensembl_to_symbol_state = {}
                    st.info("ℹ️ All genes mode: Testing all genes in dataset (this may take a long time)")

                with st.spinner("Running State Transition Analysis..."):
                        progress_bar = st.progress(0)
                        status_text = st.empty()

                        try:
                            import sys

                            # Use species-specific Geneformer package
                            if species_state == "mouse":
                                mouse_geneformer_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                                      "geneformer_models/mouse-Geneformer-L12-E20")
                                if mouse_geneformer_path not in sys.path:
                                    sys.path.insert(0, mouse_geneformer_path)
                                # Mouse-Geneformer doesn't have EmbExtractor - state embeddings computed internally
                                from geneformer import InSilicoPerturber, InSilicoPerturberStats
                            else:
                                geneformer_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                                "geneformer_models/Geneformer")
                                if geneformer_path not in sys.path:
                                    sys.path.insert(0, geneformer_path)
                                # Human Geneformer requires EmbExtractor for state embeddings
                                from geneformer import EmbExtractor, InSilicoPerturber, InSilicoPerturberStats

                            status_text.text("Preparing data...")
                            progress_bar.progress(5)

                            # Prepare directories
                            emb_output_dir = os.path.join(geneformer_temp_dir, "state_embeddings")
                            perturb_output_dir = os.path.join(geneformer_temp_dir, "state_perturbation")
                            stats_output_dir = os.path.join(geneformer_temp_dir, "state_transition_stats")

                            for d in [emb_output_dir, perturb_output_dir, stats_output_dir]:
                                os.makedirs(d, exist_ok=True)

                            # Use shared tokenized data from Data Preparation
                            tokenized_dataset_path_state = tokenized_path_state
                            filter_info_state = st.session_state.geneformer_prep_filter_info

                            status_text.text("Using prepared tokenized data...")
                            progress_bar.progress(10)

                            st.info(f"ℹ️ Using tokenized data: {filter_info_state['filtered']} cells")

                            # Build cell_states_to_model dictionary
                            # state_key is the state column selected by user
                            cell_states_to_model = {
                                "state_key": state_column,
                                "start_state": start_state,
                                "goal_state": goal_state,
                                "alt_states": alt_states
                            }

                            # Build filter for all states (for EmbExtractor)
                            all_states = [start_state, goal_state] + alt_states
                            filter_all_states = {state_column: all_states}

                            # Species-specific handling for state embeddings
                            if species_state == "mouse":
                                # Mouse-Geneformer computes state embeddings internally
                                status_text.text("Step 1/3: Preparing perturbation (state embeddings computed internally)...")
                                progress_bar.progress(20)

                                # Create perturber - mouse-Geneformer doesn't need state_embs_dict
                                perturber_state = InSilicoPerturber(
                                    perturb_type=perturb_type_state,
                                    perturb_rank_shift=None,  # Always None for delete/overexpress modes
                                    genes_to_perturb=gene_list_state,
                                    combos=0,
                                    anchor_gene=None,
                                    model_type="CellClassifier",
                                    num_classes=state_num_classes,
                                    emb_mode="cell",
                                    cell_emb_style="mean_pool",
                                    filter_data=filter_all_states,  # Filter by all states
                                    cell_states_to_model=cell_states_to_model,
                                    max_ncells=max_ncells_state if max_ncells_state > 0 else None,
                                    cell_inds_to_perturb="all",
                                    emb_layer=0,  # Last layer (per tutorial)
                                    forward_batch_size=forward_batch_size_state,
                                    nproc=nproc_state,
                                )
                            else:
                                # Human Geneformer requires state_embs_dict from EmbExtractor
                                status_text.text("Step 1/3: Extracting state embeddings...")
                                progress_bar.progress(20)

                                # Create EmbExtractor with exact_mean for state embeddings
                                embex = EmbExtractor(
                                    model_type="CellClassifier",
                                    num_classes=state_num_classes,
                                    emb_mode="cls",  # V2 uses cls mode
                                    filter_data=filter_all_states,  # Filter by all states (per tutorial)
                                    max_ncells=max_ncells_state if max_ncells_state > 0 else None,
                                    emb_layer=0,  # Last layer (per tutorial)
                                    emb_label=None,
                                    forward_batch_size=forward_batch_size_state,
                                    nproc=nproc_state,
                                    summary_stat="exact_mean",
                                    model_version="V2",
                                )

                                # Extract state embeddings
                                state_embs_dict = embex.get_state_embs(
                                    cell_states_to_model=cell_states_to_model,
                                    model_directory=os.path.abspath(state_model_path),
                                    input_data_file=tokenized_dataset_path_state,
                                    output_directory=emb_output_dir,
                                    output_prefix="state_embs"
                                )

                                st.write(f"**Extracted state embeddings:** {list(state_embs_dict.keys())}")

                                # Move tensors to CPU if on CUDA (required for multiprocessing)
                                import torch
                                cuda_tensors = [k for k, v in state_embs_dict.items() if v.device.type == 'cuda']
                                if cuda_tensors:
                                    for k in cuda_tensors:
                                        state_embs_dict[k] = state_embs_dict[k].cpu()
                                    st.info(f"ℹ️ Moved {len(cuda_tensors)} embeddings from CUDA to CPU for multiprocessing")

                                progress_bar.progress(40)

                                # Create perturber with state_embs_dict for human Geneformer
                                perturber_state = InSilicoPerturber(
                                    perturb_type=perturb_type_state,
                                    perturb_rank_shift=None,  # Always None for delete/overexpress modes
                                    genes_to_perturb=gene_list_state,
                                    combos=0,
                                    anchor_gene=None,
                                    model_type="CellClassifier",
                                    num_classes=state_num_classes,
                                    emb_mode="cls",  # V2 uses cls mode
                                    cell_emb_style="mean_pool",
                                    filter_data=filter_all_states,  # Filter by all states (per tutorial)
                                    cell_states_to_model=cell_states_to_model,
                                    state_embs_dict=state_embs_dict,
                                    max_ncells=max_ncells_state if max_ncells_state > 0 else None,
                                    cell_inds_to_perturb="all",
                                    emb_layer=0,  # Last layer (per tutorial)
                                    forward_batch_size=forward_batch_size_state,
                                    nproc=nproc_state,
                                    model_version="V2",
                                )

                            # Step 2 & 3: Run perturbation for each gene individually
                            # This allows comparing effect of each gene on state transition

                            if gene_list_state == "all":
                                # Use "all" mode - Geneformer will test each gene one by one
                                status_text.text("Step 2/3: Running perturbation for all genes...")

                                perturber_state.perturb_data(
                                    model_directory=os.path.abspath(state_model_path),
                                    input_data_file=tokenized_dataset_path_state,
                                    output_directory=perturb_output_dir,
                                    output_prefix="state_perturbation"
                                )

                                progress_bar.progress(70)
                                status_text.text("Step 3/3: Calculating statistics...")

                                ispstats_state = InSilicoPerturberStats(
                                    mode="goal_state_shift",
                                    genes_perturbed="all",
                                    combos=0,
                                    anchor_gene=None,
                                    cell_states_to_model=cell_states_to_model
                                )

                                ispstats_state.get_stats(
                                    perturb_output_dir,
                                    None,
                                    stats_output_dir,
                                    "goal_state_shift"
                                )
                            else:
                                # Process each gene individually and calculate FDR
                                import pickle
                                import random
                                from scipy.stats import ranksums
                                import statsmodels.stats.multitest as smt

                                n_genes = len(gene_list_state)
                                st.info(f"🧬 Processing {n_genes} genes individually with FDR calculation...")
                                gene_progress = st.progress(0)
                                gene_status = st.empty()

                                # Store raw cosine similarity data for each gene
                                # Structure: {gene: {state: [cos_sim_values]}}
                                gene_raw_data = {}

                                # Get token dictionary for gene ID conversion
                                if species_state == "mouse":
                                    token_dict_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                                    "geneformer_models/mouse-Geneformer-L12-E20/mouse_dictionaries/MLM-re_token_dictionary_v1.pkl")
                                else:
                                    token_dict_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                                    "geneformer_models/Geneformer/geneformer/token_dictionary_gc104M.pkl")
                                with open(token_dict_path, 'rb') as f:
                                    gene_token_dict = pickle.load(f)
                                token_gene_dict = {v: k for k, v in gene_token_dict.items()}

                                for i, gene in enumerate(gene_list_state):
                                    gene_status.text(f"Processing gene {i+1}/{n_genes}: {gene}")
                                    gene_progress.progress((i) / n_genes)

                                    # Create temp directory for this gene
                                    gene_perturb_dir = os.path.join(perturb_output_dir, f"gene_{i}")
                                    os.makedirs(gene_perturb_dir, exist_ok=True)

                                    # Get gene token
                                    gene_token = gene_token_dict.get(gene)
                                    if gene_token is None:
                                        st.warning(f"Gene {gene} not in token dictionary, skipping")
                                        continue

                                    # Create perturber for single gene
                                    if species_state == "mouse":
                                        perturber_single = InSilicoPerturber(
                                            perturb_type=perturb_type_state,
                                            perturb_rank_shift=None,  # Always None for delete/overexpress modes
                                            genes_to_perturb=[gene],
                                            combos=0,
                                            anchor_gene=None,
                                            model_type="CellClassifier",
                                            num_classes=state_num_classes,
                                            emb_mode="cell",
                                            cell_emb_style="mean_pool",
                                            filter_data=filter_all_states,
                                            cell_states_to_model=cell_states_to_model,
                                            max_ncells=max_ncells_state if max_ncells_state > 0 else None,
                                            cell_inds_to_perturb="all",
                                            emb_layer=0,
                                            forward_batch_size=forward_batch_size_state,
                                            nproc=nproc_state,
                                        )
                                    else:
                                        perturber_single = InSilicoPerturber(
                                            perturb_type=perturb_type_state,
                                            perturb_rank_shift=None,  # Always None for delete/overexpress modes
                                            genes_to_perturb=[gene],
                                            combos=0,
                                            anchor_gene=None,
                                            model_type="CellClassifier",
                                            num_classes=state_num_classes,
                                            emb_mode="cls",
                                            cell_emb_style="mean_pool",
                                            filter_data=filter_all_states,
                                            cell_states_to_model=cell_states_to_model,
                                            state_embs_dict=state_embs_dict,
                                            max_ncells=max_ncells_state if max_ncells_state > 0 else None,
                                            cell_inds_to_perturb="all",
                                            emb_layer=0,
                                            forward_batch_size=forward_batch_size_state,
                                            nproc=nproc_state,
                                            model_version="V2",
                                        )

                                    # Run perturbation
                                    perturber_single.perturb_data(
                                        model_directory=os.path.abspath(state_model_path),
                                        input_data_file=tokenized_dataset_path_state,
                                        output_directory=gene_perturb_dir,
                                        output_prefix=f"gene_{i}"
                                    )

                                    # Read pickle files directly to get raw cosine similarity values
                                    gene_raw_data[gene] = {}
                                    for pkl_file in os.listdir(gene_perturb_dir):
                                        if pkl_file.endswith("_raw.pickle"):
                                            pkl_path = os.path.join(gene_perturb_dir, pkl_file)
                                            with open(pkl_path, 'rb') as f:
                                                cos_sims_dict = pickle.load(f)

                                            # Determine format: mouse vs human Geneformer
                                            # Mouse: {(perturbed_genes, "cell_emb"): [(cos_sim_state1, cos_sim_state2, ...), ...]}
                                            # Human: {state_name: {(token, "cell_emb"): [cos_sim_values]}}
                                            first_key = next(iter(cos_sims_dict.keys()), None)

                                            if first_key and isinstance(first_key, tuple):
                                                # Mouse format: tuples as keys, values are lists of tuples
                                                # State order: [start_state, goal_state] + alt_states (from get_possible_states)
                                                possible_states = [start_state, goal_state] + alt_states
                                                for key, values in cos_sims_dict.items():
                                                    if isinstance(key, tuple) and len(key) == 2 and key[1] == "cell_emb":
                                                        # values is list of tuples: [(cos_sim_state1, cos_sim_state2, ...), ...]
                                                        for val_tuple in values:
                                                            if isinstance(val_tuple, tuple):
                                                                for state_idx, state in enumerate(possible_states):
                                                                    if state_idx < len(val_tuple):
                                                                        if state not in gene_raw_data[gene]:
                                                                            gene_raw_data[gene][state] = []
                                                                        gene_raw_data[gene][state].append(val_tuple[state_idx])
                                            else:
                                                # Human format: state names as top-level keys
                                                for state in [goal_state] + alt_states:
                                                    if state in cos_sims_dict:
                                                        state_data = cos_sims_dict[state]
                                                        for key, values in state_data.items():
                                                            if key[1] == "cell_emb" and isinstance(values, list):
                                                                if state not in gene_raw_data[gene]:
                                                                    gene_raw_data[gene][state] = []
                                                                gene_raw_data[gene][state].extend(values)

                                    gene_progress.progress((i + 1) / n_genes)

                                gene_status.text(f"✅ Perturbation complete. Calculating FDR...")

                                # Calculate FDR like Geneformer does
                                # 1. Create background distribution from all genes
                                goal_random_megalist = []
                                alt_random_dict = {alt: [] for alt in alt_states}

                                for gene, state_data in gene_raw_data.items():
                                    if goal_state in state_data:
                                        goal_random_megalist.extend(state_data[goal_state])
                                    for alt in alt_states:
                                        if alt in state_data:
                                            alt_random_dict[alt].extend(state_data[alt])

                                # Downsample if too large (like Geneformer)
                                if len(goal_random_megalist) > 100_000:
                                    random.seed(42)
                                    goal_random_megalist = random.sample(goal_random_megalist, k=100_000)
                                for alt in alt_states:
                                    if len(alt_random_dict[alt]) > 100_000:
                                        random.seed(42)
                                        alt_random_dict[alt] = random.sample(alt_random_dict[alt], k=100_000)

                                # 2. Calculate stats for each gene
                                results_list = []
                                for gene, state_data in gene_raw_data.items():
                                    result = {
                                        'Ensembl_ID': gene,
                                        'Gene_name': ensembl_to_symbol_state.get(gene, gene),
                                    }

                                    # Goal state shift
                                    if goal_state in state_data and state_data[goal_state]:
                                        gene_goal_values = state_data[goal_state]
                                        result['Shift_to_goal_end'] = np.mean(gene_goal_values)
                                        result['N_Detections'] = len(gene_goal_values)
                                        if goal_random_megalist:
                                            result['Goal_end_vs_random_pval'] = ranksums(
                                                goal_random_megalist, gene_goal_values
                                            ).pvalue
                                        else:
                                            result['Goal_end_vs_random_pval'] = 1.0
                                    else:
                                        result['Shift_to_goal_end'] = np.nan
                                        result['N_Detections'] = 0
                                        result['Goal_end_vs_random_pval'] = 1.0

                                    # Alt state shifts
                                    for alt in alt_states:
                                        if alt in state_data and state_data[alt]:
                                            gene_alt_values = state_data[alt]
                                            result[f'Shift_to_alt_end_{alt}'] = np.mean(gene_alt_values)
                                            if alt_random_dict[alt]:
                                                result[f'Alt_end_vs_random_pval_{alt}'] = ranksums(
                                                    alt_random_dict[alt], gene_alt_values
                                                ).pvalue
                                            else:
                                                result[f'Alt_end_vs_random_pval_{alt}'] = 1.0
                                        else:
                                            result[f'Shift_to_alt_end_{alt}'] = np.nan
                                            result[f'Alt_end_vs_random_pval_{alt}'] = 1.0

                                    results_list.append(result)

                                # Create dataframe
                                combined_df = pd.DataFrame(results_list)

                                # 3. Calculate FDR (Benjamini-Hochberg)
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

                                # Sort by significance and shift
                                sort_cols = ['Sig', 'Shift_to_goal_end', 'Goal_end_FDR'] if 'Sig' in combined_df.columns else ['Shift_to_goal_end']
                                combined_df = combined_df.sort_values(
                                    by=sort_cols,
                                    ascending=[False, False, True] if len(sort_cols) == 3 else [False]
                                )

                                # Reorder columns
                                priority_cols = ['Ensembl_ID', 'Gene_name', 'Shift_to_goal_end', 'Goal_end_vs_random_pval', 'Goal_end_FDR', 'Sig', 'N_Detections']
                                other_cols = [c for c in combined_df.columns if c not in priority_cols]
                                new_order = [c for c in priority_cols if c in combined_df.columns] + other_cols
                                combined_df = combined_df[new_order]

                                # Save results
                                combined_df.to_csv(os.path.join(stats_output_dir, "goal_state_shift.csv"), index=False)
                                st.success(f"✅ FDR calculation complete for {len(combined_df)} genes")

                            progress_bar.progress(100)
                            status_text.text("Analysis complete!")

                            st.session_state.geneformer_state_transition_complete = True
                            st.session_state.geneformer_state_transition_output = stats_output_dir
                            st.session_state.geneformer_state_transition_info = {
                                'start_state': start_state,
                                'goal_state': goal_state,
                                'alt_states': alt_states,
                                'perturb_type': perturb_type_state
                            }

                            progress_bar.progress(100)
                            status_text.text("Complete!")

                        except Exception as e:
                            st.error(f"Error during State Transition Analysis: {str(e)}")
                            # Check for multiprocessing error and suggest fix
                            error_msg = str(e).lower()
                            if "subprocess" in error_msg or "multiprocessing" in error_msg or "died during map" in error_msg:
                                st.warning("**Hint:** A multiprocessing error occurred. Please set **Num processes to 1** in Advanced options and try again.")
                            st.exception(e)

                # Display results outside spinner (check session state)
                if st.session_state.get('geneformer_state_transition_complete', False):
                    stats_output_dir = st.session_state.get('geneformer_state_transition_output')
                    transition_info = st.session_state.get('geneformer_state_transition_info', {})

                    if stats_output_dir and os.path.exists(stats_output_dir):
                        start_state_display = transition_info.get('start_state', 'Unknown')
                        goal_state_display = transition_info.get('goal_state', 'Unknown')
                        alt_states_display = transition_info.get('alt_states', [])
                        perturb_type_display = transition_info.get('perturb_type', 'delete')

                        st.success(f"✅ State Transition Analysis completed!")
                        st.write(f"**Transition:** {start_state_display} → {goal_state_display}")
                        if alt_states_display:
                            st.write(f"**Alternative states:** {', '.join(alt_states_display)}")

                        # Load and display results
                        stats_file_state = os.path.join(stats_output_dir, "goal_state_shift.csv")
                        if os.path.exists(stats_file_state):
                            stats_df_state = pd.read_csv(stats_file_state)

                            # Rename 'Unnamed: 0' to 'Ensembl_ID' if present
                            if 'Unnamed: 0' in stats_df_state.columns:
                                stats_df_state = stats_df_state.rename(columns={'Unnamed: 0': 'Ensembl_ID'})

                            st.subheader("State Transition Analysis Results")

                            # Explanation of Shift_to_goal_end interpretation
                            with st.expander("Shift_to_goal_end Interpretation and Calculation", expanded=True):
                                st.markdown("""
**Shift_to_goal_end formula:**
```
Shift = cos_sim(perturbed_embedding, goal_state) - cos_sim(original_embedding, goal_state)
```
Positive Shift = perturbation moves cells **closer** to the goal state
Negative Shift = perturbation moves cells **away** from the goal state
""")
                                st.markdown("---")

                                if perturb_type_display == "delete":
                                    st.markdown(f"""
**Perturbation type: Delete (Knockout)**

Geneformer ranks genes by expression level.
In Delete mode, the specified gene token is **removed** from the rank list.

| Shift_to_goal_end | Meaning | Gene Role |
|-------------------|---------|-----------|
| **Positive (+)** | Deletion **promotes** {start_state_display} -> {goal_state_display} transition | Transition **inhibitor** (brake) |
| **Negative (-)** | Deletion **inhibits** transition | Transition **promoter** (driver) |

**Note**: In Delete mode, genes with positive Shift are those whose deletion promotes transition = they normally **inhibit** the transition.
To find transition **promoters**, look at genes with negative Shift values, or consider using **Overexpress** mode.
""")
                                else:  # overexpress
                                    st.markdown(f"""
**Perturbation type: Overexpress**

Geneformer ranks genes by expression level (position 0 = highest expression).
In Overexpress mode, the specified gene token is **moved to the top (highest expression position)** of the rank list.
- If the gene is already in the cell: removed from its original position and inserted at the top
- If the gene is not in the cell: inserted at the top (inducing expression of a non-expressed gene)

| Shift_to_goal_end | Meaning | Gene Role |
|-------------------|---------|-----------|
| **Positive (+)** | Overexpression **promotes** {start_state_display} -> {goal_state_display} transition | Transition **promoter** (driver) |
| **Negative (-)** | Overexpression **inhibits** transition | Transition **inhibitor** (brake) |

In Overexpress mode, positive Shift = promoter and negative Shift = inhibitor, which is intuitive to interpret.
""")

                                # Common explanation for both modes
                                st.markdown("---")
                                st.markdown("""
**Delete vs Overexpress: Results are not a simple sign reversal**

The two modes perturb in different directions, so the magnitude of results differs:

| Original Expression | Delete (-> 0) | Overexpress (-> max) |
|--------------------|---------------|---------------------|
| **Low** | Small change | **Large change** |
| **Medium** | Medium change | Medium change |
| **High** | **Large change** | Small change |

**Conclusions:**
- **Sign**: Often reversed (due to the inhibitor/promoter relationship)
- **Magnitude**: Differs because it depends on original expression level
- **Statistical significance**: May differ

**Recommendation**: Running both modes and comparing results provides more reliable findings.
""")

                                st.markdown("---")
                                st.markdown("""
**Computation Time: Delete vs Overexpress**

Overexpress mode takes **significantly longer than Delete mode**.

| Mode | Cells Processed | Reason |
|------|----------------|--------|
| **Delete** | Only cells **expressing** the gene | Can only delete genes that exist |
| **Overexpress** | **All** start_state cells | Can add to cells not expressing the gene |

Example: If gene A is expressed in 100 out of 1000 cells
- Delete: processes 100 cells
- Overexpress: processes 1000 cells -> **10x the time**
""")

                                st.markdown("---")
                                st.markdown("""
**Alternative States (alt_states)**

Setting alt_states **does not affect the Shift_to_goal_end values**.

The Shift to each state is calculated independently:
- `Shift_to_goal_end`: uses only the goal_state embedding
- `Shift_to_alt_end_X`: uses only the alt_state X embedding

```
# Formula (independent for each state)
Shift_to_state = cos_sim(perturbed, state_embedding) - cos_sim(original, state_embedding)
```

Use cases for alt_states:
- Evaluate transition **specificity** (check effects on other states, not just goal state)
- Example: Genes that move toward both goal state and alt state have low specificity
""")

                            # Check for Shift_to_goal_end column
                            shift_col = None
                            for col in ["Shift_to_goal_end", "Shift_to_goal"]:
                                if col in stats_df_state.columns:
                                    shift_col = col
                                    break

                            fig_state = None  # Store figure for download

                            if shift_col:
                                # Filter significant genes if available
                                if "Sig" in stats_df_state.columns:
                                    sig_genes = stats_df_state[stats_df_state["Sig"] == 1]
                                    st.write(f"**Significant genes (FDR < 0.05):** {len(sig_genes)}")
                                    base_df = sig_genes if len(sig_genes) > 0 else stats_df_state
                                else:
                                    base_df = stats_df_state

                                # Get top positive and top negative genes
                                top_positive = base_df.nlargest(10, shift_col)
                                top_negative = base_df.nsmallest(10, shift_col)
                                # Use subset to properly identify duplicates by gene name
                                # (when fewer than 20 genes exist, nlargest and nsmallest overlap)
                                display_df = pd.concat([top_positive, top_negative]).drop_duplicates(subset=['Gene_name'])
                                display_df = display_df.sort_values(shift_col, ascending=False)

                                # Display columns
                                display_cols = ["Gene_name", "Ensembl_ID", shift_col]
                                if "Goal_end_FDR" in stats_df_state.columns:
                                    display_cols.append("Goal_end_FDR")
                                if "Shift_to_alt_end" in stats_df_state.columns:
                                    display_cols.append("Shift_to_alt_end")
                                if "N_Detections" in stats_df_state.columns:
                                    display_cols.append("N_Detections")

                                display_cols = [c for c in display_cols if c in display_df.columns]

                                # Show tables for positive and negative separately
                                col_pos, col_neg = st.columns(2)
                                with col_pos:
                                    if perturb_type_display == "delete":
                                        st.markdown("**Inhibitors (Positive Shift)**")
                                        st.caption("Deletion promotes transition")
                                    else:
                                        st.markdown("**Promoters (Positive Shift)**")
                                        st.caption("Overexpression promotes transition")
                                    st.dataframe(top_positive[display_cols])

                                with col_neg:
                                    if perturb_type_display == "delete":
                                        st.markdown("**Promoters (Negative Shift)**")
                                        st.caption("Deletion inhibits transition")
                                    else:
                                        st.markdown("**Inhibitors (Negative Shift)**")
                                        st.caption("Overexpression inhibits transition")
                                    st.dataframe(top_negative[display_cols])

                                # Visualization - show both positive and negative
                                import plotly.express as px
                                plot_positive = top_positive.head(10).copy()
                                plot_negative = top_negative.head(10).copy()
                                # Use subset to properly identify duplicates by gene name
                                # (when fewer than 20 genes exist, nlargest and nsmallest overlap)
                                plot_df = pd.concat([plot_positive, plot_negative]).drop_duplicates(subset=['Gene_name'])
                                plot_df = plot_df.sort_values(shift_col, ascending=True)  # For horizontal bar chart

                                if "Gene_name" in plot_df.columns:
                                    x_col = "Gene_name"
                                elif "Ensembl_ID" in plot_df.columns:
                                    x_col = "Ensembl_ID"
                                else:
                                    x_col = plot_df.columns[0]

                                # Color by FDR (-log10 for better visualization)
                                fdr_col = "Goal_end_FDR" if "Goal_end_FDR" in plot_df.columns else None
                                if fdr_col:
                                    plot_df['-log10(FDR)'] = -np.log10(plot_df[fdr_col].clip(lower=1e-10))
                                    max_log_fdr = plot_df['-log10(FDR)'].max()
                                    fig_state = px.bar(
                                        plot_df,
                                        y=x_col,
                                        x=shift_col,
                                        color='-log10(FDR)',
                                        orientation='h',
                                        title=f"Top genes affecting {start_state_display} → {goal_state_display} transition",
                                        labels={shift_col: 'Shift towards goal state', x_col: 'Gene'},
                                        color_continuous_scale='RdYlBu_r',  # Red=high significance, Blue=low
                                        range_color=[0, max_log_fdr]  # Fix minimum to 0 for proper color scaling
                                    )
                                    fig_state.update_coloraxes(colorbar_title="-log10(FDR)")
                                else:
                                    fig_state = px.bar(
                                        plot_df,
                                        y=x_col,
                                        x=shift_col,
                                        orientation='h',
                                        title=f"Top genes affecting {start_state_display} → {goal_state_display} transition",
                                        labels={shift_col: 'Shift towards goal state', x_col: 'Gene'}
                                    )
                                fig_state.update_layout(yaxis={'categoryorder': 'total ascending'})
                                st.plotly_chart(fig_state, use_container_width=True)
                            else:
                                st.dataframe(stats_df_state.head(50))

                            # Download as ZIP (CSV + PNG)
                            st.subheader("📥 Download Results")

                            import io
                            import zipfile

                            zip_buffer = io.BytesIO()
                            with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
                                # Add CSV
                                csv_data = stats_df_state.to_csv(index=False)
                                zf.writestr("state_transition_results.csv", csv_data)

                                # Add PDF if figure exists (using matplotlib as fallback)
                                if fig_state is not None:
                                    try:
                                        # Try kaleido first
                                        pdf_buffer = io.BytesIO()
                                        fig_state.write_image(pdf_buffer, format='pdf', width=1200, height=800)
                                        pdf_buffer.seek(0)
                                        zf.writestr("top20_genes_plot.pdf", pdf_buffer.read())
                                    except Exception as img_err:
                                        # Fallback to matplotlib (horizontal bar chart with FDR coloring)
                                        try:
                                            import matplotlib
                                            matplotlib.use('Agg')
                                            import matplotlib.pyplot as plt
                                            from matplotlib.colors import Normalize
                                            from matplotlib.cm import ScalarMappable

                                            fig_mpl, ax = plt.subplots(figsize=(10, 8))

                                            # Horizontal bar chart
                                            y_pos = range(len(plot_df))
                                            values = plot_df[shift_col].values

                                            # Color by FDR if available
                                            if '-log10(FDR)' in plot_df.columns:
                                                fdr_values = plot_df['-log10(FDR)'].values
                                                norm = Normalize(vmin=0, vmax=fdr_values.max())
                                                cmap = plt.cm.RdYlBu_r
                                                colors = [cmap(norm(v)) for v in fdr_values]
                                                bars = ax.barh(y_pos, values, color=colors)

                                                # Add colorbar
                                                sm = ScalarMappable(cmap=cmap, norm=norm)
                                                sm.set_array([])
                                                cbar = plt.colorbar(sm, ax=ax)
                                                cbar.set_label('-log10(FDR)')
                                            else:
                                                # Simple coloring by sign
                                                colors = ['#d62728' if v > 0 else '#1f77b4' for v in values]
                                                bars = ax.barh(y_pos, values, color=colors)

                                            ax.set_yticks(y_pos)
                                            ax.set_yticklabels(plot_df[x_col].values)
                                            ax.set_xlabel('Shift towards goal state')
                                            ax.set_ylabel('Gene')
                                            ax.set_title(f"Top genes affecting {start_state_display} → {goal_state_display} transition")
                                            ax.axvline(x=0, color='gray', linestyle='--', linewidth=0.5)
                                            plt.tight_layout()

                                            pdf_buffer = io.BytesIO()
                                            fig_mpl.savefig(pdf_buffer, format='pdf', bbox_inches='tight', dpi=150)
                                            pdf_buffer.seek(0)
                                            zf.writestr("top20_genes_plot.pdf", pdf_buffer.read())
                                            plt.close(fig_mpl)
                                        except Exception as mpl_err:
                                            st.warning(f"⚠️ Could not export plot as PDF: {mpl_err}")

                            zip_buffer.seek(0)

                            st.download_button(
                                "⬇️ Download Results (ZIP: CSV + PDF)",
                                zip_buffer.getvalue(),
                                f"state_transition_{start_state_display}_to_{goal_state_display}.zip",
                                "application/zip",
                                key="state_transition_download"
                            )

                            # Also offer CSV only download
                            st.download_button(
                                "📄 Download CSV only",
                                stats_df_state.to_csv(index=False),
                                "state_transition_results.csv",
                                "text/csv",
                                key="state_transition_csv_download"
                            )
                        else:
                            # List output files
                            output_files = os.listdir(stats_output_dir)
                            st.write("**Output files:**")
                            for f in output_files:
                                st.write(f"- {f}")


# Footer
st.markdown("---")
st.markdown("""
**Reference:** Theodoris, C.V., et al. (2023). Transfer learning enables predictions
in network biology. Nature, 618(7965), 616-624.

**Models:** [Hugging Face - ctheodoris/Geneformer](https://huggingface.co/ctheodoris/Geneformer)
""")
