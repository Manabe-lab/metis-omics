"""
GPU utility functions for deep learning apps
Shared between UniTVelo, noSpliceVelo, DeepVelo, Geneformer, etc.
"""

import streamlit as st
import os


def get_available_gpus_tensorflow():
    """
    Get list of available GPUs for TensorFlow
    Returns: (gpu_list, error_message)
    - gpu_list: [(device_id, device_info_string), ...]
    - error_message: None if GPUs available, error string otherwise
    """
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices('GPU')

        if not gpus:
            return [], "CPU mode (no GPU available)"

        gpu_list = []
        for i, gpu in enumerate(gpus):
            # Get GPU details
            try:
                details = tf.config.experimental.get_device_details(gpu)
                name = details.get('device_name', f'GPU {i}')
            except:
                name = f'GPU {i}'

            gpu_info = f"GPU {i}: {name}"
            gpu_list.append((i, gpu_info))

        return gpu_list, None

    except ImportError:
        return [], "TensorFlow not installed"
    except Exception as e:
        return [], f"Error detecting GPUs: {str(e)}"


def get_available_gpus_pytorch():
    """
    Get list of available GPUs for PyTorch
    Returns: (gpu_list, error_message)
    - gpu_list: [(device_id, device_info_string), ...]
    - error_message: None if GPUs available, error string otherwise
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return [], "CPU mode (CUDA not available)"

        gpu_list = []
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            memory_gb = props.total_memory / 1024**3
            sm = props.major * 10 + props.minor
            gpu_info = f"GPU {i}: {props.name} ({memory_gb:.1f}GB, sm_{sm})"
            gpu_list.append((i, gpu_info))

        if not gpu_list:
            return [], "No compatible GPU found"

        return gpu_list, None

    except ImportError:
        return [], "PyTorch not installed"
    except Exception as e:
        return [], f"Error detecting GPUs: {str(e)}"


def render_gpu_selector(framework="pytorch", key_prefix="gpu"):
    """
    Render GPU selection UI and return selected device

    Args:
        framework: "pytorch" or "tensorflow"
        key_prefix: prefix for streamlit widget keys

    Returns:
        dict with:
        - device: "cuda" or "cpu" (for pytorch) / device ID (for tensorflow)
        - gpu_id: selected GPU ID or -1 for CPU
        - multi_gpu: True if multiple GPUs selected
        - gpu_ids: list of selected GPU IDs
    """
    # Get available GPUs based on framework
    if framework == "pytorch":
        available_gpus, gpu_error = get_available_gpus_pytorch()
    else:
        available_gpus, gpu_error = get_available_gpus_tensorflow()

    result = {
        "device": "cpu",
        "gpu_id": -1,
        "multi_gpu": False,
        "gpu_ids": []
    }

    if gpu_error:
        st.warning(f"{gpu_error}")
        return result

    if len(available_gpus) == 0:
        st.info("CPU mode (no GPU detected)")
        return result

    if len(available_gpus) == 1:
        # Single GPU - use it automatically with option to use CPU
        gpu_id, gpu_info = available_gpus[0]

        use_gpu = st.checkbox(
            f"Use GPU: {gpu_info}",
            value=True,
            key=f"{key_prefix}_use_gpu"
        )

        if use_gpu:
            result["device"] = "cuda"
            result["gpu_id"] = gpu_id
            result["gpu_ids"] = [gpu_id]
        return result

    # Multiple GPUs - show selector
    gpu_options = {}

    # Add CPU option
    gpu_options["CPU (no GPU)"] = {"id": -1, "ids": []}

    # Add individual GPU options
    for gpu_id, gpu_info in available_gpus:
        gpu_options[gpu_info] = {"id": gpu_id, "ids": [gpu_id]}

    # Add "All GPUs" option for PyTorch
    if framework == "pytorch" and len(available_gpus) > 1:
        try:
            import torch
            total_vram = sum(
                torch.cuda.get_device_properties(idx).total_memory / 1024**3
                for idx, _ in available_gpus
            )
            all_ids = [idx for idx, _ in available_gpus]
            all_gpu_option = f"All GPUs ({len(available_gpus)} GPUs, {total_vram:.1f}GB total)"
            gpu_options[all_gpu_option] = {"id": all_ids[0], "ids": all_ids}
        except:
            pass

    # Default to first GPU
    options_list = list(gpu_options.keys())
    default_idx = 1 if len(options_list) > 1 else 0

    selected = st.selectbox(
        "Select computation device",
        options=options_list,
        index=default_idx,
        key=f"{key_prefix}_device_select",
        help="Select GPU for computation. CPU is slower but doesn't require GPU memory."
    )

    selected_info = gpu_options[selected]

    if selected_info["id"] == -1:
        return result

    result["device"] = "cuda"
    result["gpu_id"] = selected_info["id"]
    result["gpu_ids"] = selected_info["ids"]
    result["multi_gpu"] = len(selected_info["ids"]) > 1

    if result["multi_gpu"]:
        st.info(f"Multi-GPU mode: {len(result['gpu_ids'])} GPUs")

    return result


def render_simple_gpu_selector(key_prefix="gpu"):
    """
    Simpler GPU selector that just returns GPU ID (-1 for CPU)
    Works for subprocess-based apps where GPU detection happens in the subprocess

    Returns:
        int: GPU ID (-1 for CPU, 0+ for specific GPU)
    """
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            options = ["-1 - CPU"]
            for i in range(gpu_count):
                props = torch.cuda.get_device_properties(i)
                memory_gb = props.total_memory / 1024**3
                options.append(f"{i} - {props.name} ({memory_gb:.1f}GB)")

            selected = st.selectbox(
                "Computation device",
                options,
                index=1 if gpu_count > 0 else 0,
                key=f"{key_prefix}_device",
                help="Select GPU for computation. -1 uses CPU only."
            )
            return int(selected.split(" - ")[0])
        else:
            st.info("CPU mode (CUDA not available)")
            return -1
    except ImportError:
        # PyTorch not available in this environment
        # Show manual selection for subprocess environments
        options = ["-1 - CPU", "0 - GPU:0", "1 - GPU:1", "2 - GPU:2", "3 - GPU:3"]
        selected = st.selectbox(
            "Computation device",
            options,
            index=0,
            key=f"{key_prefix}_device",
            help="Select GPU for computation. The actual availability will be checked in the subprocess."
        )
        return int(selected.split(" - ")[0])
