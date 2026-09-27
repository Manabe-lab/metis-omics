#!/usr/bin/env python3
"""
Extract special gene categories from 10x Genomics GTF files
Creates reference gene lists for:
- Mitochondrial genes (chrM/chrMT)
- Ribosomal protein genes (Rpl*, Rps*, RPL*, RPS*)
- Pseudogenes (gene_type contains 'pseudogene')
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

def extract_special_genes(gtf_path, genome_name):
    """Extract mitochondrial, ribosomal, and pseudogenes from GTF file"""

    mt_genes = set()
    ribosomal_genes = set()
    pseudogenes = set()
    retrogenes = set()
    lncrna_genes = set()
    small_rna_genes = set()
    gene_info = defaultdict(dict)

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

            # Get gene information
            gene_name = attributes.get('gene_name', None)
            gene_id = attributes.get('gene_id', None)
            gene_type = attributes.get('gene_type', 'unknown')
            tag = attributes.get('tag', '')  # Get tag attribute

            if not gene_name:
                continue

            # Store gene info
            gene_info[gene_name] = {
                'chromosome': chrom,
                'gene_id': gene_id,
                'gene_type': gene_type,
                'tag': tag
            }

            # 1. Mitochondrial genes (chrM, chrMT, MT)
            chrom_clean = chrom.replace('chr', '').upper()
            if chrom_clean in ['M', 'MT']:
                mt_genes.add(gene_name)

            # 2. Ribosomal protein genes
            # Mouse: Rpl*, Rps* (capitalized)
            # Human: RPL*, RPS* (uppercase)
            if (gene_name.startswith('Rpl') or gene_name.startswith('Rps') or
                gene_name.startswith('RPL') or gene_name.startswith('RPS')):
                ribosomal_genes.add(gene_name)

            # 3. Pseudogenes (gene_type contains 'pseudogene', excluding retrogenes)
            if 'pseudogene' in gene_type.lower():
                pseudogenes.add(gene_name)

            # 4. Retrogenes (tag contains 'retrogene')
            if 'retrogene' in tag.lower():
                retrogenes.add(gene_name)

            # 5. Long non-coding RNA (lncRNA)
            if gene_type.lower() in ['lncrna', 'lincrna', 'processed_transcript',
                                      'antisense', 'sense_intronic', 'sense_overlapping',
                                      '3prime_overlapping_ncrna']:
                lncrna_genes.add(gene_name)

            # 6. Small RNAs (miRNA, snoRNA, snRNA, scaRNA, etc.)
            small_rna_types = ['mirna', 'snorna', 'snrna', 'scrna', 'rrna',
                              'trna', 'misc_rna', 'ribozyme', 'srna']
            if any(rna_type in gene_type.lower() for rna_type in small_rna_types):
                small_rna_genes.add(gene_name)

    print(f"  Mitochondrial: {len(mt_genes)} genes")
    print(f"  Ribosomal: {len(ribosomal_genes)} genes")
    print(f"  Pseudogenes: {len(pseudogenes)} genes")
    print(f"  Retrogenes: {len(retrogenes)} genes")
    print(f"  lncRNA: {len(lncrna_genes)} genes")
    print(f"  Small RNA: {len(small_rna_genes)} genes")

    return {
        'mitochondrial': sorted(list(mt_genes)),
        'ribosomal': sorted(list(ribosomal_genes)),
        'pseudogene': sorted(list(pseudogenes)),
        'retrogene': sorted(list(retrogenes)),
        'lncrna': sorted(list(lncrna_genes)),
        'small_rna': sorted(list(small_rna_genes)),
        'info': dict(gene_info)
    }

def main():
    """Extract special genes from all reference genomes"""

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_results = {}

    for genome_name, gtf_path in GTF_FILES.items():
        if not os.path.exists(gtf_path):
            print(f"WARNING: {gtf_path} not found, skipping...")
            continue

        results = extract_special_genes(gtf_path, genome_name)
        all_results[genome_name] = results

        # Save individual pickle files
        output_file = os.path.join(OUTPUT_DIR, f'{genome_name}_special_genes.pkl')
        with open(output_file, 'wb') as f:
            pickle.dump(results, f)
        print(f"  Saved to: {output_file}\n")

        # Save text files for easy inspection
        for category in ['mitochondrial', 'ribosomal', 'pseudogene', 'retrogene', 'lncrna', 'small_rna']:
            txt_file = os.path.join(OUTPUT_DIR, f'{genome_name}_{category}_genes.txt')
            with open(txt_file, 'w') as f:
                f.write('\n'.join(results[category]))
            print(f"  Text file: {txt_file}")

        print()

    # Save combined reference
    combined_file = os.path.join(OUTPUT_DIR, 'special_genes_all_genomes.pkl')
    with open(combined_file, 'wb') as f:
        pickle.dump(all_results, f)

    print(f"Combined special genes reference saved to: {combined_file}")
    print("\nSummary:")
    for genome_name, results in all_results.items():
        print(f"  {genome_name}:")
        print(f"    - Mitochondrial: {len(results['mitochondrial'])}")
        print(f"    - Ribosomal: {len(results['ribosomal'])}")
        print(f"    - Pseudogenes: {len(results['pseudogene'])}")
        print(f"    - Retrogenes: {len(results['retrogene'])}")
        print(f"    - lncRNA: {len(results['lncrna'])}")
        print(f"    - Small RNA: {len(results['small_rna'])}")

if __name__ == '__main__':
    main()
