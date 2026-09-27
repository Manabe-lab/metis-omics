"""term_format.py — Shared module for formatting GSEA / pathway / gene-set Term display names.

Terms from mSigDB (HALLMARK / REACTOME / GOBP ...) and Enrichr are all-caps with a
collection prefix (`HALLMARK_DNA_REPAIR` / `REACTOME DNA REPLICATION`) and hard to
read. This module reformats them for figure labels:

    - Remove collection prefixes (HALLMARK / REACTOME / GOBP ...)
    - Title Case that preserves acronyms (keeps DNA / STAT3 / mTOR / NF-kB intact)

Formatting is **deterministic and rule-based** (reproducible, fast, free, no API
dependency). The acronym dictionary is curated; missing entries can be added via
`extra_acronyms`.

Public API:
    format_term_label(label, strip_prefixes=None, caps_mode=..., extra_acronyms=())
    format_terms(iterable, ...)                # format in bulk
    smart_title(s, extra_acronyms=())
    COLLECTION_PREFIXES, CAPS_MODES, DEFAULT_STRIP_PREFIXES

Imported and shared by multiple apps such as GSEA_compare / GSEApy / decoupler.
"""
import re

# ------------------------------------------------------------------
#  Collection prefixes (mSigDB / Enrichr)
# ------------------------------------------------------------------
COLLECTION_PREFIXES = [
    'HALLMARK', 'REACTOME', 'GOBP', 'GOCC', 'GOMF', 'GO', 'KEGG', 'KEGG MEDICUS',
    'WP', 'BIOCARTA', 'PID', 'NABA', 'ST', 'SA', 'SIG', 'CHR', 'MODULE',
    'MSIGDB', 'CGP', 'CP', 'TFT', 'MIR', 'CGN', 'CM', 'IMMUNESIGDB', 'VAX',
]
# Representative prefixes removed by default
DEFAULT_STRIP_PREFIXES = [
    'HALLMARK', 'REACTOME', 'GOBP', 'GOCC', 'GOMF', 'KEGG', 'WP', 'BIOCARTA', 'PID',
]

# Capitalization modes (used as the options of a selectbox)
CAPS_MODES = [
    'As is', 'Title Case (preserve acronyms)', 'Title Case (naive)',
    'Sentence case (preserve acronyms)', 'Sentence case', 'lower', 'UPPER',
]

# ------------------------------------------------------------------
#  Vocabulary for Title Case
# ------------------------------------------------------------------
# Connective words lowercased mid-sentence (kept capitalized at the start/end)
_SMALL_WORDS = {
    'of', 'the', 'via', 'in', 'to', 'and', 'or', 'for', 'by', 'with', 'on', 'at',
    'a', 'an', 'from', 'as', 'vs', 'into', 'per', 'than', 'but', 'nor', 'so',
    'up', 'down',  # "... SIGNALING UP/DN" in pathway names is not handled separately, but treated as connectives
}

# Biological acronyms kept in all caps (upper-case keys).
# Policy: short/ambiguous tokens that could collide with English words are **excluded**
#   (e.g. CAT, CAR, MET, KIT, SET, AGE, BAD, FAT, FOX, MAX, IF, NO, ER, IR, HR ...).
#   Tokens containing digits (E2F, G2M, IL6, STAT3, P53, BMP9, MTORC1 ...) are kept
#   upper-cased automatically at runtime, so they are not listed here.
_ACRONYMS = {
    # --- Nucleic acids / metabolites ---
    'DNA', 'RNA', 'MRNA', 'TRNA', 'RRNA', 'MIRNA', 'SNRNA', 'SNORNA', 'NCRNA',
    'LNCRNA', 'SIRNA', 'SHRNA', 'CDNA', 'MTDNA', 'RDNA', 'PIRNA',
    'ATP', 'GTP', 'ADP', 'GDP', 'AMP', 'GMP', 'CAMP', 'CGMP', 'NAD', 'NADH',
    'NADP', 'NADPH', 'FAD', 'FADH', 'FMN', 'COA', 'GSH', 'GSSG', 'SAM', 'PAPS',
    'ROS', 'RNS', 'PIP', 'DAG', 'IP3',
    # --- General / cell structure ---
    'UV', 'ECM', 'EMT', 'MHC', 'TCR', 'BCR', 'PRR', 'PAMP', 'DAMP', 'GPCR', 'RTK',
    'GAG', 'GPI', 'LPS', 'OXPHOS', 'TCA', 'UPR', 'ERAD', 'SASP', 'NMD',
    # --- Signal transduction ---
    'TNF', 'TNFA', 'TNFB', 'NFKB', 'NFAT', 'NFE2', 'JAK', 'STAT', 'RAS', 'RAF',
    'MEK', 'ERK', 'MAPK', 'JNK', 'SAPK', 'MTOR', 'MTORC', 'AKT', 'PKA', 'PKB',
    'PKC', 'PKG', 'PKD', 'AMPK', 'PI3K', 'PTEN', 'PDK', 'SGK', 'GSK',
    'KRAS', 'NRAS', 'HRAS', 'MYC', 'MYCN', 'TGF', 'TGFA', 'TGFB', 'BMP', 'GDF',
    'WNT', 'SHH', 'IHH', 'DHH', 'NOTCH', 'HES', 'HEY', 'FGF', 'FGFR', 'EGF',
    'EGFR', 'ERBB', 'VEGF', 'VEGFR', 'PDGF', 'PDGFR', 'IGF', 'IGFR', 'HGF',
    'NGF', 'BDNF', 'NTRK', 'CTGF', 'JAKSTAT',
    # --- Cell cycle / DNA repair ---
    'CDK', 'CDKN', 'CDC', 'APC', 'PLK', 'WEE', 'CHK', 'ATR', 'ATM', 'DNAPK',
    'PARP', 'BRCA', 'RAD', 'MRN', 'RPA', 'PCNA', 'MCM', 'ORC', 'NER', 'BER',
    'MMR', 'NHEJ', 'MMEJ', 'SSA', 'ICL', 'MDM2', 'MDMX',
    # --- Nuclear receptors / TFs ---
    'HIF', 'VHL', 'PPAR', 'PPARA', 'PPARD', 'PPARG', 'RXR', 'RAR', 'LXR', 'FXR',
    'PXR', 'VDR', 'NRF1', 'NRF2', 'KEAP1', 'AHR', 'ARNT', 'CREB', 'ATF', 'CEBP',
    'EGR', 'ELK', 'SRF', 'MEF2', 'GATA', 'TBX', 'RUNX', 'SOX', 'PAX', 'HOX',
    'LHX', 'DLX', 'NKX', 'FOXO', 'FOXP', 'FOXA', 'FOXM', 'YAP', 'TAZ', 'TEAD',
    'SMAD', 'STAT', 'IRF', 'NFY', 'USF', 'SREBP', 'CHREBP', 'TFEB', 'TFE3',
    # --- Enzymes ---
    'CYP', 'GST', 'UGT', 'SULT', 'SOD', 'GPX', 'PRDX', 'TRX', 'NOS', 'NOX',
    'COX', 'LOX', 'PLA', 'PLC', 'PLD', 'MMP', 'TIMP', 'ADAM', 'ADAMTS', 'CASP',
    'GSDMD', 'GZMB', 'HMGCR', 'FASN', 'ACOX', 'GAPDH', 'LDH', 'PDH', 'IDH',
    'SDH', 'PFK', 'GLUT', 'SLC', 'ABC',
    # --- Immunity / cytokines ---
    'TLR', 'NLR', 'RLR', 'NLRP', 'CGAS', 'STING', 'IFN', 'IFNG', 'IFNA', 'IFNB',
    'IFNL', 'ISG', 'CSF', 'GMCSF', 'MCSF', 'GCSF', 'EPO', 'TPO', 'SCF',
    'CXCL', 'CCL', 'CXCR', 'CCR', 'HLA', 'B2M', 'TAP', 'FCR', 'IGG', 'IGA',
    'IGM', 'IGE',
    # --- Chromatin / epigenetics ---
    'HAT', 'HDAC', 'KMT', 'KDM', 'DNMT', 'TET', 'PRC', 'EZH', 'SUZ', 'EED',
    'CTCF', 'SMC', 'BAF', 'SWI', 'SNF', 'ISWI', 'CHD', 'INO',
    # --- Lipids / metabolic pathways ---
    'LDL', 'HDL', 'VLDL', 'IDL', 'APOB', 'APOE', 'ACAT', 'SCD', 'CPT', 'ACC',
    # --- Autophagy / protein homeostasis ---
    'ATG', 'LAMP', 'VPS', 'SQSTM', 'UB', 'SUMO', 'HSP', 'HSF',
}

# Acronyms with a canonical form other than all caps (upper-case key → display form).
# The canonical form takes highest priority (evaluated before the digit-token rule).
_ACRONYM_CANON = {
    'MTOR': 'mTOR', 'MTORC': 'mTORC', 'MTORC1': 'mTORC1', 'MTORC2': 'mTORC2',
    'MRNA': 'mRNA', 'TRNA': 'tRNA', 'RRNA': 'rRNA', 'MIRNA': 'miRNA',
    'SNRNA': 'snRNA', 'SNORNA': 'snoRNA', 'NCRNA': 'ncRNA', 'LNCRNA': 'lncRNA',
    'SIRNA': 'siRNA', 'SHRNA': 'shRNA', 'CDNA': 'cDNA', 'MTDNA': 'mtDNA',
    'RDNA': 'rDNA', 'PIRNA': 'piRNA', 'NFKB': 'NF-kB',
}


def smart_title(s, extra_acronyms=()):
    """Title Case that preserves acronyms.

    Starting from an all-caps Term, keeps dictionary acronyms and digit-containing
    tokens upper-cased, lowercases connective words, and capitalizes the first
    letter of everything else. Hyphen-separated parts are processed recursively.
    """
    acros = _ACRONYMS | {a.upper() for a in extra_acronyms}

    def cap_token(tok, is_edge):
        if '-' in tok:
            return '-'.join(cap_token(p, is_edge) for p in tok.split('-'))
        if not tok:
            return tok
        up = tok.upper()
        if up in _ACRONYM_CANON:
            return _ACRONYM_CANON[up]
        if up in acros:
            return up
        if any(ch.isdigit() for ch in tok):        # E2F, G2M, IL6, STAT3, P53
            return up
        low = tok.lower()
        if low in _SMALL_WORDS and not is_edge:
            return low
        return low[:1].upper() + low[1:]

    words = s.split()
    n = len(words)
    return ' '.join(cap_token(w, is_edge=(i == 0 or i == n - 1))
                    for i, w in enumerate(words))


def _is_acronym_token(tok, acros):
    """Whether the token is an acronym / canonical acronym / contains digits (= keep upper case)."""
    up = tok.upper()
    return up in _ACRONYM_CANON or up in acros or any(ch.isdigit() for ch in tok)


def smart_sentence(s, extra_acronyms=()):
    """Sentence case that preserves acronyms.

    Only the first word is capitalized as the sentence start; other regular words
    are lowercased. Dictionary acronyms, canonical acronyms, and digit-containing
    tokens always keep their (canonical) upper-case form.
    Examples: 'HALLMARK_DNA_REPAIR' -> 'DNA repair',
        'EPITHELIAL_MESENCHYMAL_TRANSITION' -> 'Epithelial mesenchymal transition',
        'IL6_JAK_STAT3_SIGNALING' -> 'IL6 JAK STAT3 signaling'
    """
    acros = _ACRONYMS | {a.upper() for a in extra_acronyms}

    def conv(tok):
        if '-' in tok:
            return '-'.join(conv(p) for p in tok.split('-'))
        if not tok:
            return tok
        up = tok.upper()
        if up in _ACRONYM_CANON:
            return _ACRONYM_CANON[up]
        if up in acros or any(ch.isdigit() for ch in tok):
            return up
        return tok.lower()

    words = s.split()
    out = [conv(w) for w in words]
    # If the first word is a regular word, capitalize its first letter (acronym/digit tokens stay as-is)
    if out and not _is_acronym_token(words[0], acros):
        out[0] = out[0][:1].upper() + out[0][1:]
    return ' '.join(out)


def _strip_prefix(s, strip_prefixes):
    for p in sorted(strip_prefixes, key=len, reverse=True):  # longest prefix first
        if not p:
            continue
        m = re.match(rf'^{re.escape(p)}[\s_]+', s, flags=re.I)
        if m:
            return s[m.end():]
    return s


def format_term_label(label, strip_prefixes=None, caps_mode='Title Case (preserve acronyms)',
                      extra_acronyms=(), normalize_sep=True):
    """Shared function to format a Term display name.

    Parameters
    ----------
    label : str
        Original Term name (e.g. 'HALLMARK_DNA_REPAIR' / 'REACTOME DNA REPLICATION').
    strip_prefixes : list[str] | None
        Collection prefixes to remove. None uses DEFAULT_STRIP_PREFIXES.
    caps_mode : str
        One of CAPS_MODES.
    extra_acronyms : iterable[str]
        Additional acronyms to keep upper-cased if missing from the dictionary.
    normalize_sep : bool
        If True, normalize mSigDB '_' to spaces before processing.

    Returns
    -------
    str
    """
    if strip_prefixes is None:
        strip_prefixes = DEFAULT_STRIP_PREFIXES
    s = str(label)
    if normalize_sep:
        s = s.replace('_', ' ')
        # Also convert the prefix list to space form (supports both HALLMARK_ and HALLMARK)
        strip_prefixes = [p.replace('_', ' ') for p in strip_prefixes]
    s = _strip_prefix(s, strip_prefixes).strip()
    if caps_mode == 'Title Case (preserve acronyms)':
        s = smart_title(s, extra_acronyms)
    elif caps_mode == 'Title Case (naive)':
        s = s.title()
    elif caps_mode == 'Sentence case (preserve acronyms)':
        s = smart_sentence(s, extra_acronyms)
    elif caps_mode == 'Sentence case':
        s = (s[:1].upper() + s[1:].lower()) if s else s
    elif caps_mode == 'lower':
        s = s.lower()
    elif caps_mode == 'UPPER':
        s = s.upper()
    return s or str(label)


def format_terms(labels, strip_prefixes=None, caps_mode='Title Case (preserve acronyms)',
                 extra_acronyms=(), normalize_sep=True):
    """Format multiple Term names and return them as a list."""
    return [format_term_label(t, strip_prefixes, caps_mode, extra_acronyms, normalize_sep)
            for t in labels]
