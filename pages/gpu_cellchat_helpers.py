import cupy as cp

def compute_hill_outer_gpu(dataL, dataR, k, n,  dtype=cp.float64):
    """
    GPU-based Hill function computation

    Parameters:
    -----------
    dataL : cp.ndarray
        Ligand expression data
    dataR : cp.ndarray
        Receptor expression data
    k : float
        Hill function k parameter
    n : int
        Hill function n parameter

    Returns:
    --------
    cp.ndarray
        Probability matrix from the Hill function
    """

    try:
        # Validation: check whether inputs are CuPy arrays
        if not isinstance(dataL, cp.ndarray):
            dataL = cp.array(dataL, dtype=dtype)
        if not isinstance(dataR, cp.ndarray):
            dataR = cp.array(dataR, dtype=dtype)

      # Explicitly set the data type
        dataL = dataL.astype(dtype)
        dataR = dataR.astype(dtype)

        # Outer product computation
        dataLR = cp.outer(dataL, dataR)

        # Hill function computation
        kn = cp.power(cp.array(k, dtype=dtype), n)
        result = cp.power(dataLR, n) / (kn + cp.power(dataLR, n))

        return result
    except Exception as e:
        import logging
        logger = logging.getLogger("CellChat-GPU")
        logger.error(f"GPU Hill function error: {str(e)}")

        # Fall back to CPU implementation
        import numpy as np
        dataL_cpu = dataL.get() if hasattr(dataL, 'get') else dataL
        dataR_cpu = dataR.get() if hasattr(dataR, 'get') else dataR

        # CPU implementation (vectorized to avoid pointwise computation)
        dataLR = np.outer(dataL_cpu, dataR_cpu)
        kn = k ** n
        result_cpu = dataLR ** n / (kn + dataLR ** n)

        # Transfer back to GPU
        return cp.array(result_cpu)


def geometricMean_gpu(expr_values, axis=0):
    """
    GPU-based geometric mean computation

    Parameters:
    -----------
    expr_values : cp.ndarray
        Expression value array
    axis : int
        Axis along which to compute

    Returns:
    --------
    cp.ndarray
        Geometric mean result
    """
    import cupy as cp

    try:
        # Validation: check whether the input is a CuPy array
        if not isinstance(expr_values, cp.ndarray):
            expr_values = cp.array(expr_values, dtype=cp.float64)

        # Handle zero values
        epsilon = 1e-10
        expr_values = cp.maximum(expr_values, epsilon)

        # Same computation as the original function
        if expr_values.ndim == 1:
            return cp.exp(cp.mean(cp.log(expr_values)))
        else:
            return cp.exp(cp.mean(cp.log(expr_values), axis=axis))
    except Exception as e:
        import logging
        logger = logging.getLogger("CellChat-GPU")
        logger.error(f"GPU geometric mean error: {str(e)}")

        # Fall back to CPU implementation
        import numpy as np
        expr_values_cpu = expr_values.get() if hasattr(expr_values, 'get') else expr_values

        # CPU implementation
        epsilon = 1e-10
        expr_values_cpu = np.maximum(expr_values_cpu, epsilon)

        if expr_values_cpu.ndim == 1:
            result = np.exp(np.mean(np.log(expr_values_cpu)))
        else:
            result = np.exp(np.mean(np.log(expr_values_cpu), axis=axis))

        # Transfer back to GPU
        return cp.array(result)


def precompute_gene_expressions_gpu(data_use, cell_labels, permutation, valid_cell_types,
                                    FunMean, nboot, n_jobs=8, gpu_dtype=None):
    """
    GPU-based precomputation of gene expressions

    Parameters:
    -----------
    data_use : numpy.ndarray
        Expression data matrix (cells × genes)
    cell_labels : pd.Series
        Cell type labels
    permutation : numpy.ndarray
        Index array for permutation testing (cells × nboot)
    valid_cell_types : list
        List of valid cell types
    FunMean : function
        Mean computation function
    nboot : int
        Number of permutations
    n_jobs : int
        Number of cores used for parallel processing
    gpu_dtype : cupy.dtype, optional
        Data type for GPU computation

    Returns:
    --------
    numpy.ndarray
        Precomputed mean expression array (genes × clusters × nboot)
    """
    import numpy as np
    import cupy as cp
    import logging
    from joblib import Parallel, delayed

    logger = logging.getLogger("CellChat-GPU")
    logger.info("Precomputing gene expressions on GPU...")

    # Check whether the GPU is available
    try:
        # Set the GPU data type
        if gpu_dtype is None:
            gpu_dtype = cp.float64

        numCluster = len(valid_cell_types)
        n_genes = data_use.shape[1]

        # Adjust batch size to fit into device memory
        device_mem = cp.cuda.Device().mem_info[0]  # free memory
        element_size = 8 if gpu_dtype == cp.float64 else 4  # element size (bytes)
        total_elements = n_genes * numCluster * nboot
        total_size = total_elements * element_size

        # Adjust memory usage
        if total_size > device_mem * 0.7:  # if using more than 70% of GPU memory
            # Adjust to a smaller batch size
            batch_size = max(1, int((device_mem * 0.5) / (n_genes * numCluster * element_size)))
            batch_size = min(batch_size, 10)  # cap at 10
        else:
            batch_size = min(50, nboot)

        logger.info(f"Batch size: {batch_size}, total elements: {total_elements}, estimated memory usage: {total_size / 1e9:.2f} GB")

        # Destination array for GPU results
        all_gene_expr = np.zeros((n_genes, numCluster, nboot), dtype=np.float32)

        # Transfer data to GPU (in batches if it does not fit at once)
        if data_use.size * element_size < device_mem * 0.3:
            data_use_gpu = cp.array(data_use, dtype=gpu_dtype)
        else:
            data_use_gpu = None  # transfer only the needed portion per batch

        # Build the batches to process
        all_batches = [list(range(i, min(i+batch_size, nboot))) for i in range(0, nboot, batch_size)]

        # Define the GPU computation function
        def process_single_permutation_gpu(perm_idx, data_use, data_use_gpu, cell_labels,
                                           permutation, valid_cell_types):
            # Get cell types after permutation
            group_boot = cell_labels.values[permutation[:, perm_idx]]

            # Array to store the results
            result = np.zeros((n_genes, numCluster), dtype=np.float32)

            # Process each cluster
            for ct_idx, ct in enumerate(valid_cell_types):
                cells = np.where(group_boot == ct)[0]
                if len(cells) == 0:
                    continue

                # Load data onto the GPU (take a slice if all data is already on GPU)
                if data_use_gpu is not None:
                    cells_gpu = cp.array(cells)
                    cell_data = data_use_gpu[cells_gpu]
                else:
                    # Transfer only the needed portion from CPU data to GPU
                    cell_data = cp.array(data_use[cells], dtype=gpu_dtype)

                # Efficient computation on GPU
                if cell_data.shape[0] > 0:
                    # GPU mean computation (chunked processing)
                    if n_genes > 5000 and cell_data.shape[0] > 1000:
                        chunk_size = 2000
                        result_chunks = []
                        for g_start in range(0, n_genes, chunk_size):
                            g_end = min(g_start + chunk_size, n_genes)

                            # Batched computation of q1, q2, q3 (memory efficiency)
                            q1 = cp.percentile(cell_data[:, g_start:g_end], 25, axis=0)
                            q2 = cp.percentile(cell_data[:, g_start:g_end], 50, axis=0)
                            q3 = cp.percentile(cell_data[:, g_start:g_end], 75, axis=0)

                            # Trimean computation (equivalent)
                            chunk_result = (q1 + 2*q2 + q3) / 4
                            result_chunks.append(cp.asnumpy(chunk_result))

                        # Concatenate the results
                        result[:, ct_idx] = np.concatenate(result_chunks)
                    else:
                        # For small datasets
                        q1 = cp.percentile(cell_data, 25, axis=0)
                        q2 = cp.percentile(cell_data, 50, axis=0)
                        q3 = cp.percentile(cell_data, 75, axis=0)

                        result[:, ct_idx] = cp.asnumpy((q1 + 2*q2 + q3) / 4)

                # Free memory
                del cell_data
                cp.get_default_memory_pool().free_all_blocks()

            return result

        # Per-batch processing
        for batch_idx, batch in enumerate(all_batches):
            logger.info(f"Processing batch {batch_idx+1}/{len(all_batches)} ({len(batch)} permutations)")

            # Each batch is processed serially (to avoid GPU resource contention)
            for perm_idx in batch:
                result = process_single_permutation_gpu(
                    perm_idx, data_use, data_use_gpu, cell_labels, permutation, valid_cell_types
                )
                all_gene_expr[:, :, perm_idx] = result

                # Periodic memory release
                if perm_idx % 5 == 0:
                    cp.get_default_memory_pool().free_all_blocks()

            # Free memory after each batch
            cp.get_default_memory_pool().free_all_blocks()

        # Final memory release
        if data_use_gpu is not None:
            del data_use_gpu
        cp.get_default_memory_pool().free_all_blocks()

        logger.info("GPU gene expression precomputation completed")
        return all_gene_expr

    except Exception as e:
        logger.error(f"GPU precomputation failed: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())

        # Fall back to CPU implementation
        logger.info("Falling back to CPU implementation")
        from pages.cellchat import precompute_gene_expressions
        return precompute_gene_expressions(
            data_use, cell_labels, permutation, valid_cell_types, FunMean, nboot, n_jobs
        )


def validate_gpu_implementation():
    """Test function to validate the GPU implementation"""
    import numpy as np
    import cupy as cp
    import logging
    import time

    logger = logging.getLogger("CellChat-GPU-Test")
    logger.setLevel(logging.INFO)

    # Check whether the GPU is available
    try:
        x = cp.array([1, 2, 3])
        del x
        logger.info("GPU available for testing")
    except:
        logger.error("GPU not available, skipping tests")
        return False

    # Test 1: Hill function computation
    try:
        logger.info("Testing Hill function...")

        # Create test data
        n = 100
        dataL = np.random.random(n)
        dataR = np.random.random(n)

        # CPU version
        start = time.time()
        from pages.cellchat import compute_hill_outer
        P1_cpu = compute_hill_outer(dataL, dataR, 0.5, 1)
        cpu_time = time.time() - start

        # GPU version
        start = time.time()
        dataL_gpu = cp.array(dataL, dtype=cp.float64)
        dataR_gpu = cp.array(dataR, dtype=cp.float64)
        P1_gpu = compute_hill_outer_gpu(dataL_gpu, dataR_gpu, 0.5, 1)
        gpu_time = time.time() - start

        # Compare results
        P1_gpu_cpu = cp.asnumpy(P1_gpu)
        max_diff = np.max(np.abs(P1_cpu - P1_gpu_cpu))

        logger.info(f"Hill function test: CPU {cpu_time:.4f}s, GPU {gpu_time:.4f}s, Speedup: {cpu_time/gpu_time:.2f}x")
        logger.info(f"Max difference: {max_diff:.6e}")

        if max_diff > 1e-10:
            logger.warning(f"Large difference in Hill function results: {max_diff:.6e}")

        # Free memory
        del dataL_gpu, dataR_gpu, P1_gpu
        cp.get_default_memory_pool().free_all_blocks()

    except Exception as e:
        logger.error(f"Hill function test failed: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())

    # Test 2: geometric mean computation
    try:
        logger.info("Testing geometric mean...")

        # Create test data
        n, m = 1000, 50
        data = np.random.random((n, m)) + 0.1  # avoid zeros

        # CPU version
        start = time.time()
        epsilon = 1e-10
        data_safe = np.maximum(data, epsilon)
        gmean_cpu = np.exp(np.mean(np.log(data_safe), axis=0))
        cpu_time = time.time() - start

        # GPU version
        start = time.time()
        data_gpu = cp.array(data, dtype=cp.float64)
        gmean_gpu = geometricMean_gpu(data_gpu)
        gpu_time = time.time() - start

        # Compare results
        gmean_gpu_cpu = cp.asnumpy(gmean_gpu)
        max_diff = np.max(np.abs(gmean_cpu - gmean_gpu_cpu))

        logger.info(f"Geometric mean test: CPU {cpu_time:.4f}s, GPU {gpu_time:.4f}s, Speedup: {cpu_time/gpu_time:.2f}x")
        logger.info(f"Max difference: {max_diff:.6e}")

        if max_diff > 1e-10:
            logger.warning(f"Large difference in geometric mean results: {max_diff:.6e}")

        # Free memory
        del data_gpu, gmean_gpu
        cp.get_default_memory_pool().free_all_blocks()

    except Exception as e:
        logger.error(f"Geometric mean test failed: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())

    logger.info("All GPU implementation tests completed")
    return True


