#!/usr/bin/env python3
"""
Extract X and Y chromosome genes from 10x Genomics GTF files
Creates reference gene lists for filtering applications
"""

import gzip
import pickle
import os
from collections import defaultdict

# GTF file paths.
# Point CELLRANGER_REF_DIR at the directory holding the Cell Ranger reference
# bundles (default: ~/cellranger_refs).
CELLRANGER_REF_DIR = os.environ.get(
    'CELLRANGER_REF_DIR', os.path.expanduser('~/cellranger_refs'))

GTF_FILES = {
    'mm10_10x': os.path.join(CELLRANGER_REF_DIR, 'mm10-2020A/genes/genes.gtf'),
    'mm39_10x': os.path.join(CELLRANGER_REF_DIR, 'refdata-gex-GRCm39-2024-A/genes/genes.gtf.gz'),
    'hg38_2024_10x': os.path.join(CELLRANGER_REF_DIR, 'refdata-gex-GRCh38-2024-A/genes/genes.gtf.gz'),
    'hg38_2020_10x': os.path.join(CELLRANGER_REF_DIR, 'refdata-gex-GRCh38-2020-A/genes/genes.gtf')
}

# Output next to this repository's data/ directory
OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')

def parse_gtf_attributes(attr_string):
    """Parse GTF attribute string to dictionary"""
    attrs = {}
    for item in attr_string.strip().split(';'):
        item = item.strip()
        if item:
            key_value = item.split(' ', 1)
            if len(key_value) == 2:
                key, value = key_value
                attrs[key] = value.strip('"')
    return attrs

def extract_xy_genes(gtf_path, genome_name):
    """Extract genes on X and Y chromosomes from GTF file"""

    x_genes = set()
    y_genes = set()
    gene_info = defaultdict(dict)  # Store gene_name -> {chromosome, gene_id, gene_type}

    # Determine if file is gzipped
    open_func = gzip.open if gtf_path.endswith('.gz') else open
    mode = 'rt' if gtf_path.endswith('.gz') else 'r'

    print(f"Processing {genome_name}: {gtf_path}")

    with open_func(gtf_path, mode) as f:
        for line in f:
            if line.startswith('#'):
                continue

            fields = line.strip().split('\t')
            if len(fields) < 9:
                continue

            chrom = fields[0]
            feature_type = fields[2]
            attributes = parse_gtf_attributes(fields[8])

            # Only process gene entries
            if feature_type != 'gene':
                continue

            # Get gene name (symbol)
            gene_name = attributes.get('gene_name', None)
            gene_id = attributes.get('gene_id', None)
            gene_type = attributes.get('gene_type', 'unknown')

            if not gene_name:
                continue

            # Check for X or Y chromosome
            # Different naming conventions: chrX, X, chrY, Y
            chrom_clean = chrom.replace('chr', '').upper()

            if chrom_clean == 'X':
                x_genes.add(gene_name)
                gene_info[gene_name] = {
                    'chromosome': chrom,
                    'gene_id': gene_id,
                    'gene_type': gene_type
                }
            elif chrom_clean == 'Y':
                y_genes.add(gene_name)
                gene_info[gene_name] = {
                    'chromosome': chrom,
                    'gene_id': gene_id,
                    'gene_type': gene_type
                }

    print(f"  X chromosome: {len(x_genes)} genes")
    print(f"  Y chromosome: {len(y_genes)} genes")

    return {
        'X': sorted(list(x_genes)),
        'Y': sorted(list(y_genes)),
        'info': dict(gene_info)
    }

def main():
    """Extract XY genes from all reference genomes"""

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_results = {}

    for genome_name, gtf_path in GTF_FILES.items():
        if not os.path.exists(gtf_path):
            print(f"WARNING: {gtf_path} not found, skipping...")
            continue

        results = extract_xy_genes(gtf_path, genome_name)
        all_results[genome_name] = results

        # Save individual pickle files
        output_file = os.path.join(OUTPUT_DIR, f'{genome_name}_xy_genes.pkl')
        with open(output_file, 'wb') as f:
            pickle.dump(results, f)
        print(f"  Saved to: {output_file}\n")

        # Save text files for easy inspection
        x_file = os.path.join(OUTPUT_DIR, f'{genome_name}_X_genes.txt')
        y_file = os.path.join(OUTPUT_DIR, f'{genome_name}_Y_genes.txt')

        with open(x_file, 'w') as f:
            f.write('\n'.join(results['X']))

        with open(y_file, 'w') as f:
            f.write('\n'.join(results['Y']))

        print(f"  Text files: {x_file}, {y_file}\n")

    # Save combined reference
    combined_file = os.path.join(OUTPUT_DIR, 'xy_genes_all_genomes.pkl')
    with open(combined_file, 'wb') as f:
        pickle.dump(all_results, f)

    print(f"Combined reference saved to: {combined_file}")
    print("\nSummary:")
    for genome_name, results in all_results.items():
        print(f"  {genome_name}: X={len(results['X'])}, Y={len(results['Y'])}")

if __name__ == '__main__':
    main()
