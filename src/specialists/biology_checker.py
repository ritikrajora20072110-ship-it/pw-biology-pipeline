"""Biology specialist checker using scispaCy (terminology/OCR) and Biopython (sequences).

Gracefully degrades when optional scispaCy model wheels are not yet downloaded so the
pipeline never crashes while still catching biomedical OCR corruption and sequence errors.
"""

from __future__ import annotations

import logging
import re
from typing import Any, List, Optional, Set, Tuple

from src.schemas import FlagRecord, QuestionRecord, SubjectRoutingResult

logger = logging.getLogger(__name__)

# Curated core Biology/Biomedical terms frequently damaged by PDF OCR
CORE_BIOLOGY_TERMS: Tuple[str, ...] = (
    "mitochondria", "mitochondrion", "chloroplast", "chlorophyll", "ribosome",
    "lysosome", "endoplasmic", "reticulum", "cytoplasm", "nucleoplasm", "nucleolus",
    "chromosome", "chromatid", "centromere", "centrosome", "cytoskeleton", "prokaryote",
    "eukaryote", "photosynthesis", "respiration", "glycolysis", "fermentation",
    "transpiration", "osmosis", "plasmolysis", "diffusion", "transcription",
    "translation", "replication", "nucleotide", "nucleoside", "polynucleotide",
    "polypeptide", "polymerase", "endonuclease", "exonuclease", "helicase", "ligase",
    "operon", "promoter", "repressor", "heterozygous", "homozygous", "phenotype",
    "genotype", "chromosome", "crossing", "linkage", "epistasis", "polygenic",
    "pleiotropy", "mutation", "aneuploidy", "polyploidy", "electrophoresis",
    "biotechnology", "recombinant", "bacteriophage", "agrobacterium", "plasmid",
    "hemoglobin", "haemoglobin", "erythrocyte", "leukocyte", "thrombocyte",
    "lymphocyte", "macrophage", "phagocytosis", "immunoglobulin", "interferon",
    "hypothalamus", "pituitary", "adrenaline", "noradrenaline", "thyroxine",
    "calcitonin", "parathormone", "aldosterone", "progesterone", "testosterone",
    "oestrogen", "estrogen", "spermatogenesis", "oogenesis", "fertilization",
    "fertilisation", "implantation", "parturition", "gastrulation", "blastocyst",
    "glomerulus", "nephron", "osmoregulation", "alveoli", "bronchioles", "diaphragm",
    "peristalsis", "villi", "microvilli", "epithelium", "parenchyma", "collenchyma",
    "sclerenchyma", "meristematic", "epidermis", "endodermis", "pericycle", "cambium",
    "vascular", "gymnosperm", "angiosperm", "bryophyte", "pteridophyte", "cotyledon",
    "monocotyledon", "dicotyledon", "placentation", "aestivation", "inflorescence",
    "pollination", "endosperm", "embryo", "microsporogenesis", "megasporogenesis",
    "biodiversity", "ecosystem", "eutrophication", "biomagnification", "succession",
    "symbiosis", "mutualism", "commensalism", "parasitism", "autotroph", "heterotroph",
    "decomposer", "detritivore", "homologous", "analogous", "speciation", "phylogeny",
    "taxonomy", "nomenclature", "escherichia", "drosophila", "saccharomyces",
    "plasmodium", "mycobacterium", "streptococcus", "staphylococcus", "rhizobium",
    "lactobacillus", "arabidopsis", "pisum", "homo", "sapiens",
)

# Common OCR digit-for-letter corruptions inside scientific words
DIGIT_OCR_TRANSLATION = str.maketrans({"0": "o", "1": "i", "5": "s", "8": "b"})
DIGIT_OCR_TRANSLATION_L = str.maketrans({"0": "o", "1": "l", "5": "s", "8": "b"})

# Explicit DNA / RNA sequence patterns
POLARITY_SEQ_RE = re.compile(
    r"(?:5['′]\s*[-–—]?\s*)([A-Za-z0-9\-\s]{5,80})(?:\s*[-–—]?\s*3['′])"
    r"|(?:3['′]\s*[-–—]?\s*)([A-Za-z0-9\-\s]{5,80})(?:\s*[-–—]?\s*5['′])"
)

CONTEXT_SEQ_RE = re.compile(
    r"\b(?:DNA|RNA|mRNA|tRNA|cDNA|template\s+strand|coding\s+strand|sense\s+strand|"
    r"antisense\s+strand|sequence|codon|anticodon)\s*(?:is|of|:|=|-)?\s*"
    r"['\"]?([A-Za-z0-9]{6,60})['\"]?",
    re.IGNORECASE,
)

# Three-letter amino acid polypeptide chain e.g. Met-Ala-Gly-Ser
THREE_LETTER_AA_SET: Set[str] = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "STOP", "TER", "SEC", "PYL",
}
PEPTIDE_CHAIN_RE = re.compile(r"\b(?:[A-Z][a-z]{2}-){2,}[A-Z][a-z]{2}\b")

# Common non-sequence English/exam uppercase acronyms to ignore
IGNORE_UPPER_TOKENS = {
    "ASSERTION", "REASON", "STATEMENT", "COLUMN", "OPTION", "ANSWER", "SECTION",
    "BIOLOGY", "BOTANY", "ZOOLOGY", "NCERT", "NEET", "AIIMS", "JIPMER", "FIGURE",
    "DIAGRAM", "CORRECT", "INCORRECT", "FOLLOWING", "BOTH", "NONE", "TRUE", "FALSE",
    "NADPH", "RUBISCO", "ELISA", "GMO", "RNAI", "AIDS", "HIV", "DNA", "RNA",
    "MRNA", "TRNA", "RRNA", "ATP", "ADP", "AMP", "GTP", "GDP", "FAD", "FADH",
    "NADH", "EDTA", "IAA", "IBA", "NAA", "ABA", "GA3", "BOD", "COD", "GPP", "NPP",
}

_SCISPACY_NLP: Any = None
_SCISPACY_ATTEMPTED: bool = False


def _load_scispacy(model_name: str = "en_core_sci_sm") -> Optional[Any]:
    """Lazy-load scispaCy model if installed; return None cleanly otherwise."""
    global _SCISPACY_NLP, _SCISPACY_ATTEMPTED
    if _SCISPACY_ATTEMPTED:
        return _SCISPACY_NLP
    _SCISPACY_ATTEMPTED = True
    try:
        import spacy

        for candidate in (model_name, "en_core_sci_sm", "en_core_sci_md", "en_core_web_sm"):
            try:
                _SCISPACY_NLP = spacy.load(candidate)
                logger.info("Loaded spaCy/scispaCy model '%s' for biology checks", candidate)
                return _SCISPACY_NLP
            except Exception:  # noqa: BLE001
                continue
        logger.info(
            "scispaCy model '%s' not downloaded; using built-in biomedical lexicon + RapidFuzz.",
            model_name,
        )
    except Exception as exc:  # noqa: BLE001
        logger.info(
            "spacy/scispaCy unavailable (%s); using built-in biomedical lexicon + RapidFuzz.",
            exc,
        )
    return None


def _biopython_validate_sequence(
    seq_str: str,
    seq_kind: str,
) -> Tuple[bool, List[str]]:
    """Validate a DNA or RNA sequence using Biopython Seq (with clean fallback)."""
    cleaned = re.sub(r"[\s\-]+", "", seq_str)
    valid_dna = set("ATGC")
    valid_rna = set("AUGC")
    allowed = valid_rna if seq_kind == "RNA" else valid_dna

    try:
        from Bio.Seq import Seq

        bio_seq = Seq(cleaned)
        chars = str(bio_seq)
    except ImportError:
        chars = cleaned

    invalid_chars: List[str] = []
    for ch in chars:
        # Lowercase letters or digits inside an uppercase sequence indicate OCR corruption
        if ch not in allowed:
            invalid_chars.append(ch)
    return (len(invalid_chars) == 0), sorted(set(invalid_chars))


def _fuzzy_match_term(token: str) -> Optional[Tuple[str, float]]:
    """Return closest core biology term if token looks like an OCR corruption."""
    try:
        from rapidfuzz import fuzz, process

        match = process.extractOne(token.lower(), CORE_BIOLOGY_TERMS, scorer=fuzz.ratio)
        if match:
            return str(match[0]), float(match[1])
        return None
    except ImportError:
        # Pure-Python fallback via difflib
        import difflib

        matches = difflib.get_close_matches(token.lower(), CORE_BIOLOGY_TERMS, n=1, cutoff=0.82)
        if matches:
            ratio = difflib.SequenceMatcher(None, token.lower(), matches[0]).ratio() * 100.0
            return matches[0], ratio
        return None


def _check_biomedical_ocr_damage(
    text: str,
    scispacy_model: str,
) -> List[Tuple[str, str, float, str]]:
    """Detect OCR spelling damage in biomedical terms via scispaCy + lexicon matching.

    Returns list of (corrupted_token, suggested_term, confidence, reason).
    """
    findings: List[Tuple[str, str, float, str]] = []
    seen: Set[str] = set()
    nlp = _load_scispacy(scispacy_model)

    # Collect candidate tokens (prefer scispaCy tokenization if loaded)
    if nlp is not None:
        doc = nlp(text)
        tokens = [t.text for t in doc if not t.is_space and not t.is_punct]
        known_ents = {ent.text.lower() for ent in doc.ents}
    else:
        tokens = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)?", text)
        known_ents = set()

    term_set = set(CORE_BIOLOGY_TERMS)

    for tok in tokens:
        if len(tok) < 6 or tok.isdigit() or tok.lower() in seen:
            continue
        if tok.upper() in IGNORE_UPPER_TOKENS:
            continue

        # Pattern 1: Mixed letters + digits inside a biological word (e.g. mitoch0ndria, ch1oroplast)
        if re.search(r"[A-Za-z]", tok) and re.search(r"\d", tok):
            # Ignore known scientific alphanumeric tokens like C3, C4, pBR322, Vitamin B12, CO2, H2O, G1, G2, S1
            if re.match(r"^(?:[A-Z]{1,3}\d{1,3}[a-z]?|pBR\d+|EcoR[I1]|B\d{1,2}|C\d|G\d|F\d|T\d|P\d|IL-\d+)$", tok):
                continue
            cand_i = tok.lower().translate(DIGIT_OCR_TRANSLATION)
            cand_l = tok.lower().translate(DIGIT_OCR_TRANSLATION_L)
            for cand in (cand_i, cand_l):
                if cand in term_set:
                    seen.add(tok.lower())
                    findings.append(
                        (
                            tok,
                            cand,
                            0.94,
                            f"Digit-for-letter OCR corruption in biological term '{tok}' (expected '{cand}')",
                        )
                    )
                    break
                matched = _fuzzy_match_term(cand)
                if matched and matched[1] >= 90.0:
                    seen.add(tok.lower())
                    findings.append(
                        (
                            tok,
                            matched[0],
                            0.88,
                            f"Suspected OCR digit corruption '{tok}' (likely '{matched[0]}')",
                        )
                    )
                    break
            continue

        # Pattern 2: Pure alphabetic word >= 8 chars very close (not exact) to a known biology term
        if tok.isalpha() and len(tok) >= 8:
            lower = tok.lower()
            if lower in term_set or lower in known_ents:
                continue
            # Ignore standard plural/suffix inflections of valid terms
            if any(
                lower.startswith(base[:7]) and abs(len(lower) - len(base)) <= 3
                and lower.endswith(("s", "es", "ed", "ing", "al", "ic", "ous", "tion", "sion", "ly"))
                for base in term_set
            ):
                continue
            matched = _fuzzy_match_term(lower)
            if matched:
                best_term, score = matched
                # Narrow high-precision band: 1-char OCR typo like "endoplasmlc" or "mitochondrla"
                if 86.0 <= score < 100.0 and abs(len(lower) - len(best_term)) <= 1:
                    # Confirm it looks like an OCR substitution (l/i, rn/m, c/e, etc.)
                    diff_count = sum(a != b for a, b in zip(lower, best_term)) + abs(
                        len(lower) - len(best_term)
                    )
                    if diff_count == 1:
                        seen.add(lower)
                        findings.append(
                            (
                                tok,
                                best_term,
                                0.80,
                                f"Possible OCR spelling damage in biomedical term '{tok}' (expected '{best_term}')",
                            )
                        )

    return findings


def _check_sequences(text: str) -> List[Tuple[str, str, float, str]]:
    """Detect invalid DNA/RNA/polypeptide sequences using Biopython."""
    findings: List[Tuple[str, str, float, str]] = []
    seen_seqs: Set[str] = set()
    text_lower = text.lower()

    # 1. Explicit 5'-...-3' or 3'-...-5' polarity sequences
    for match in POLARITY_SEQ_RE.finditer(text):
        raw_seq = (match.group(1) or match.group(2) or "").strip()
        compact = re.sub(r"[\s\-]+", "", raw_seq)
        if len(compact) < 5 or compact in seen_seqs:
            continue
        # Ensure it's nucleotide-like (mostly A/T/G/C/U) rather than prose between quotes
        nt_count = sum(ch.upper() in {"A", "T", "G", "C", "U"} for ch in compact)
        if nt_count / max(1, len(compact)) < 0.60:
            continue
        seen_seqs.add(compact)

        # Determine whether context indicates RNA or DNA
        window_start = max(0, match.start() - 50)
        window = text[window_start : match.end() + 30].lower()
        is_rna = any(k in window for k in ("rna", "mrna", "trna", "codon", "anticodon", "transcript"))
        is_dna = any(k in window for k in ("dna", "template", "coding strand", "replication"))

        if is_rna and not is_dna:
            seq_kind = "RNA"
        elif is_dna and not is_rna:
            seq_kind = "DNA"
        else:
            seq_kind = "RNA" if ("U" in compact.upper() and "T" not in compact.upper()) else "DNA"

        ok, invalid_chars = _biopython_validate_sequence(compact, seq_kind)
        if not ok:
            if seq_kind == "DNA" and invalid_chars == ["U"]:
                reason = (
                    f"DNA sequence '{raw_seq}' contains uracil ('U'); verify whether "
                    "strand is RNA or OCR damaged"
                )
            elif seq_kind == "RNA" and invalid_chars == ["T"]:
                reason = (
                    f"RNA sequence '{raw_seq}' contains thymine ('T'); RNA should use 'U'"
                )
            else:
                reason = (
                    f"Invalid character(s) {invalid_chars} inside {seq_kind} sequence '{raw_seq}' "
                    "(possible OCR corruption)"
                )
            findings.append((raw_seq, seq_kind, 0.93, reason))

    # 2. Context-labelled sequences without 5'/3' markers
    for match in CONTEXT_SEQ_RE.finditer(text):
        raw_seq = match.group(1).strip()
        if raw_seq in seen_seqs or raw_seq.upper() in IGNORE_UPPER_TOKENS:
            continue
        # Must look predominantly like an uppercase sequence string
        upper_chars = sum(c.isupper() or c.isdigit() for c in raw_seq)
        nt_chars = sum(c.upper() in {"A", "T", "G", "C", "U"} for c in raw_seq)
        if upper_chars / max(1, len(raw_seq)) < 0.70 or nt_chars / max(1, len(raw_seq)) < 0.65:
            continue
        seen_seqs.add(raw_seq)
        prefix = text[max(0, match.start() - 10) : match.start() + 20].lower()
        seq_kind = "RNA" if "rna" in prefix else "DNA"
        ok, invalid_chars = _biopython_validate_sequence(raw_seq, seq_kind)
        if not ok:
            findings.append(
                (
                    raw_seq,
                    seq_kind,
                    0.90,
                    f"Invalid character(s) {invalid_chars} inside {seq_kind} sequence '{raw_seq}'",
                )
            )

    # 3. Three-letter amino acid chains (e.g., Met-Ala-Gly-Xyz)
    if any(k in text_lower for k in ("peptide", "polypeptide", "amino acid", "protein", "translation", "met-")):
        for match in PEPTIDE_CHAIN_RE.finditer(text):
            chain = match.group(0)
            residues = chain.split("-")
            bad = [r for r in residues if r.upper() not in THREE_LETTER_AA_SET]
            if bad:
                findings.append(
                    (
                        chain,
                        "polypeptide",
                        0.88,
                        f"Invalid amino acid 3-letter code(s) {bad} in polypeptide chain '{chain}'",
                    )
                )

    return findings


def check_biology(
    question: QuestionRecord,
    routing: SubjectRoutingResult,
    scispacy_model: str = "en_core_sci_sm",
) -> List[FlagRecord]:
    """Run scispaCy terminology/OCR checks and Biopython sequence checks."""
    flags: List[FlagRecord] = []
    combined_parts = [question.question_text] + [o.text for o in question.options]
    if question.answer.solution_text:
        combined_parts.append(question.answer.solution_text)
    combined_text = "\n".join(p for p in combined_parts if p)

    # 1. Biomedical OCR damage check (scispaCy + lexicon)
    term_issues = _check_biomedical_ocr_damage(combined_text, scispacy_model=scispacy_model)
    for bad_tok, suggestion, conf, reason in term_issues:
        flags.append(
            FlagRecord(
                flag_id="",
                source_pdf=question.source_pdf,
                question_number=question.question_number or "UNKNOWN",
                pages=list(question.pages),
                routed_subjects=routing.all_subjects,
                category="text_quality",
                severity="Medium" if conf < 0.90 else "High",
                confidence=conf,
                decision_mode="automated" if conf >= 0.90 else "human_review_required",
                uncertainty_status="certain" if conf >= 0.90 else "likely",
                checker_name="biology_checker:scispacy",
                issue_summary=reason,
                evidence_text=f"Found token '{bad_tok}' -> suggested '{suggestion}'",
                recommended_action=(
                    f"Verify and correct '{bad_tok}' to '{suggestion}' against the source PDF."
                ),
            )
        )

    # 2. Biopython sequence integrity check
    seq_issues = _check_sequences(combined_text)
    for raw_seq, seq_kind, conf, reason in seq_issues:
        flags.append(
            FlagRecord(
                flag_id="",
                source_pdf=question.source_pdf,
                question_number=question.question_number or "UNKNOWN",
                pages=list(question.pages),
                routed_subjects=routing.all_subjects,
                category="text_quality",
                severity="High",
                confidence=conf,
                decision_mode="automated",
                uncertainty_status="certain",
                checker_name="biology_checker:biopython",
                issue_summary=reason,
                evidence_text=f"Sequence ({seq_kind}): {raw_seq}",
                recommended_action=(
                    "Inspect original PDF sequence characters and fix invalid nucleotide/amino-acid symbols."
                ),
            )
        )

    return flags
