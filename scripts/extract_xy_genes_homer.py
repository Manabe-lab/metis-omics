#!/usr/bin/env python3
"""
Extract X and Y chromosome genes from HOMER annotation files
Creates reference gene lists for filtering applications
"""

import re
import pickle
import os
from collections import defaultdict

# HOMER annotation file paths (using iRNA annotation files with gene symbols)
HOMER_FILES = {
    'mm10_homer': os.path.join(HOMER_ANN_DIR, 'mm10.annotation.txt'),
    'mm39_homer': os.path.join(HOMER_ANN_DIR, 'mm10.annotation.txt'),  # Use mm10 as fallback for mm39
    'hg38_homer': os.path.join(HOMER_ANN_DIR, 'hg19.annotation.txt')  # Use hg19 as fallback for hg38
}

# Output next to this repository's data/ directory
OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')

def extract_gene_from_annotation(annotation_text):
    """Extract gene symbol from HOMER annotation text
    Example: 'TTS (NM_001011874)' -> extract from RefSeq ID
            'promoter-TSS (Xkr4)' -> 'Xkr4'
            'exon (Xkr4, exon 1 of 3)' -> 'Xkr4'
    """
    # Try to extract gene symbol from parentheses
    match = re.search(r'\(([^,)]+)', annotation_text)
    if match:
        gene_candidate = match.group(1).strip()
        # If it's a RefSeq ID (NM_, NR_, XM_, etc.), skip
        if gene_candidate.startswith(('NM_', 'NR_', 'XM_', 'XR_', 'ENSMUST', 'ENST')):
            return None
        return gene_candidate
    return None

def extract_xy_genes_homer(homer_path, genome_name):
    """Extract genes on X and Y chromosomes from HOMER annotation file

    Expected format (tab-separated):
    RefSeq	Chr	Strand	Start	End	Symbol
    """

    x_genes = set()
    y_genes = set()
    gene_info = defaultdict(dict)

    print(f"Processing {genome_name}: {homer_path}")

    with open(homer_path, 'r') as f:
        # Skip header line
        header = f.readline()

        for line in f:
            fields = line.strip().split('\t')
            if len(fields) < 6:
                continue

            # Format: RefSeq, Chr, Strand, Start, End, Symbol
            refseq = fields[0]
            chrom = fields[1]
            gene_symbol = fields[5]

            # Skip if no gene symbol
            if not gene_symbol or gene_symbol == '':
                continue

            # Check for X or Y chromosome
            chrom_clean = chrom.replace('chr', '').upper()

            if chrom_clean == 'X':
                x_genes.add(gene_symbol)
                if gene_symbol not in gene_info:
                    gene_info[gene_symbol] = {
                        'chromosome': chrom,
                        'refseq': refseq
                    }
            elif chrom_clean == 'Y':
                y_genes.add(gene_symbol)
                if gene_symbol not in gene_info:
                    gene_info[gene_symbol] = {
                        'chromosome': chrom,
                        'refseq': refseq
                    }

    print(f"  X chromosome: {len(x_genes)} genes")
    print(f"  Y chromosome: {len(y_genes)} genes")

    return {
        'X': sorted(list(x_genes)),
        'Y': sorted(list(y_genes)),
        'info': dict(gene_info)
    }

def main():
    """Extract XY genes from all HOMER genomes"""

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_results = {}

    for genome_name, homer_path in HOMER_FILES.items():
        if not os.path.exists(homer_path):
            print(f"WARNING: {homer_path} not found, skipping...")
            continue

        results = extract_xy_genes_homer(homer_path, genome_name)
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
    combined_file = os.path.join(OUTPUT_DIR, 'xy_genes_homer_all_genomes.pkl')
    with open(combined_file, 'wb') as f:
        pickle.dump(all_results, f)

    print(f"Combined HOMER reference saved to: {combined_file}")
    print("\nSummary:")
    for genome_name, results in all_results.items():
        print(f"  {genome_name}: X={len(results['X'])}, Y={len(results['Y'])}")

if __name__ == '__main__':
    main()
