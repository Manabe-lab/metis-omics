# Licenses of bundled data

The GNU GPL v3.0 in [LICENSE](LICENSE) covers the **source code** of metis. The data files under
`db/` and `data/` come from third parties and stay under the terms of their original providers,
listed below. Please cite the original resource when you use its data.

Terms were checked on 2026-12-17. Providers can change them, so check the linked page before
reusing or redistributing the data, especially for commercial use.

## Not bundled

| Resource | Reason | How to get it |
|---|---|---|
| Enrichr libraries | The collection includes resources with their own restrictions, such as KEGG, whose [terms](https://www.kegg.jp/kegg/legal.html) require a license for non-academic use | **Gene set DB Manager** page |
| MSigDB | Some collections (e.g. KEGG, BioCarta) carry [additional conditions](https://www.gsea-msigdb.org/gsea/msigdb_license_terms.jsp) | **Gene set DB Manager** page |
| CTD gene–disease sets | [Research and educational use only](https://ctdbase.org/about/legal.jsp), with notification and linking requirements | [ctdbase.org](https://ctdbase.org/) |

KEGG, BioCarta and CTD gene sets have also been removed from the curated files in
`db/custum_gmt/` and `db/custum_gmt_mouse/`.

## Academic use only

| Files | Resource | Terms |
|---|---|---|
| `db/dorothea.*.tsv` | [DoRothEA](https://saezlab.github.io/dorothea/) | Package is GPL-3.0, but the authors state that it is intended **only for academic use**, because it contains resources whose licenses do not permit commercial use |

## Bundled under a stated license

| Files | Resource | License | Changes made here |
|---|---|---|---|
| `db/jaspar2026/` | [JASPAR 2026](https://jaspar.elixir.no/about/) | CC BY 4.0 | None recorded |
| `db/hocomoco14/` | [HOCOMOCO v14](https://hocomoco14.autosome.org/downloads) | WTFPL (the authors allow treating it as CC BY) | None recorded |
| `db/TRRUST/` | [TRRUST v2](https://www.grnpedia.org/trrust/) | CC BY-SA 4.0 | None recorded |
| `data/human1_subsystem_mapping.csv` | [Human-GEM](https://github.com/SysBioChalmers/Human-GEM) | CC BY 4.0 | Reaction-to-subsystem table extracted |
| `db/TRI.*.tsv`, `db/custum_gmt*/TRI.*.gmt` | [CollecTRI](https://github.com/saezlab/CollecTRI) | GPL-3.0 (repository); underlying resources keep their own licenses | GMT files split targets by sign |
| `db/progeny.*.tsv` | [PROGENy](https://github.com/saezlab/progeny) | Apache-2.0 | None recorded |
| `db/cellchat*.tsv`, `db/Cellchat_secretory.tsv`, `db/functionalclass/CellChat_*` | [CellChat](https://github.com/jinworks/CellChat) | GPL-3.0 | Ligand–receptor lists extracted |
| `db/nichenet*.tsv`, `db/nichenetr.db/`, `db/functionalclass/NicheNet_*` | [nichenetr](https://github.com/saeyslab/nichenetr) | GPL-3 (package DESCRIPTION) | Some ortholog mappings corrected; see `db/nichenetr.db/nichenetr_metadata.txt` |
| `db/ImmuCellAI/` | [ImmuCellAI-mouse](https://github.com/lydiaMyr/ImmuCellAI-mouse) | "GPL" (package DESCRIPTION; the repository has no LICENSE file) | Converted to linear scale |
| `db/blacklist/*-blacklist.v1.bed`, `*-blacklist.v2.bed` | [Boyle-Lab Blacklist](https://github.com/Boyle-Lab/Blacklist) | GPL-3.0 | None recorded |
| `db/custum_gmt*/Spectra_*` | [Spectra](https://github.com/dpeerlab/spectra) | MIT | Converted to GMT; mouse version converted from human |
| `data/demo/airway_counts.tsv` | [airway](https://bioconductor.org/packages/airway/) (Bioconductor data package; Himes et al., *PLoS One* 2014, GEO: GSE52778) | LGPL (package DESCRIPTION) | Ensembl IDs converted to gene symbols; all-zero genes removed; one row kept per symbol; columns renamed |
| MSigDB-derived sets in `db/custum_gmt*/` (e.g. `wnt-catenin`, `SenMayo`, Notch and kidney files) | [MSigDB](https://www.gsea-msigdb.org/gsea/msigdb_license_terms.jsp) | CC BY 4.0 (MSigDB v6.0–v7.5.1, v2022.1 and later) | Subsets selected; some converted between species |

## License not confirmed

No license statement was found, or the terms could not be checked. Please consult the source
before redistributing these files.

| Files | Source |
|---|---|
| `db/custum_gmt*/panglao_cell_markers_*` | [PanglaoDB](https://panglaodb.se/) (no license stated on the site) |
| `data/HOM_MouseHumanSequence.rpt` | Mouse Genome Informatics (MGI) |
| Other files in `db/custum_gmt*/` | Publications named in the description column of each file |
| Other files in `db/blacklist/` | ENCODE / CUT&RUN and CUT&Tag region lists |
| `data/housekeeping_eisenberg2013_human.txt` | Eisenberg & Levanon, 2013 |
| `data/totalseq_hashtag_barcodes.csv` | BioLegend TotalSeq barcode sequences |
| `db/SCENIC/`, other files in `db/functionalclass/` | Transcription factor and functional class lists |
| Gene ID, ortholog, transcript length and genome size tables | Derived from public annotation resources |

If you hold rights to any of these data and have concerns, please open an issue.
