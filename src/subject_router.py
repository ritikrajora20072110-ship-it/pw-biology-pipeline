"""Stage 1: Subject, Biology subtopic, question format, and visual-requirement router.

Always runs BEFORE deep verification so each question is dispatched only to the
relevant subject specialists alongside universal completeness and visual checks.
"""

from __future__ import annotations

from collections import Counter
import re
from typing import Dict, List, Optional, Tuple

from src.schemas import (
    BiologySubtopic,
    QuestionFormat,
    QuestionRecord,
    SubjectName,
    SubjectRoutingResult,
)

# Domain-general keyword/pattern dictionaries (never tied to any specific PDF)
BIOLOGY_KEYWORDS: Tuple[str, ...] = (
    "cell", "mitochondria", "mitochondrion", "chloroplast", "stroma", "grana", "thylakoid",
    "cristae", "ribosome", "nucleus", "nucleolus", "lysosome", "golgi", "endoplasmic",
    "reticulum", "organelle", "membrane", "cytoplasm", "vacuole", "prokaryote", "eukaryote",
    "dna", "rna", "mrna", "trna", "rrna", "codon", "anticodon", "gene", "allele",
    "chromosome", "chromatid", "mitosis", "meiosis", "transcription", "translation",
    "replication", "operon", "lac operon", "mutation", "genome", "genotype", "genotypic",
    "phenotype", "phenotypic", "mendel", "mendelian", "punnett", "linkage", "crossing over",
    "pedigree", "plasmid", "pcr", "restriction enzyme", "recombinant", "biotechnology",
    "transgenic", "monohybrid", "dihybrid", "heterozygous", "homozygous",
    "photosynthesis", "photosystem", "respiration", "glycolysis", "krebs", "calvin",
    "atp", "nadph", "rubisco", "chlorophyll", "stomata", "transpiration", "xylem",
    "phloem", "cambium", "epidermis", "meristem", "vascular", "parenchyma", "collenchyma",
    "sclerenchyma", "enzyme", "substrate", "hormone", "insulin", "glucagon", "adrenaline",
    "thyroxine", "pituitary", "hypothalamus", "neuron", "synapse", "axon", "nephron",
    "glomerulus", "alveoli", "hemoglobin", "haemoglobin", "erythrocyte", "leukocyte",
    "lymphocyte", "antibody", "antigen", "immunity", "vaccine", "pathogen", "bacteria",
    "bacterial", "virus", "viral", "fungi", "fungal", "algae", "bryophyte", "pteridophyte",
    "gymnosperm", "angiosperm", "dicot", "monocot", "ovule", "pollen", "stamen", "carpel",
    "embryo", "placenta", "gamete", "zygote", "tissue", "epithelium", "cartilage",
    "ligament", "tendon", "sarcomere", "myosin", "actin", "homeostasis", "osmoregulation",
    "ecosystem", "trophic", "food web", "food chain", "biome", "biodiversity", "niche",
    "succession", "eutrophication", "symbiosis", "mutualism", "parasitism", "predation",
    "species", "genus", "phylum", "kingdom", "taxonomy", "evolution", "natural selection",
    "speciation", "homologous", "analogous", "fossil", "hardy-weinberg",
    "plant", "animal", "organism", "leaf", "root", "stem", "flower", "seed", "fruit",
    "blood", "heart", "kidney", "liver", "lung", "brain", "digestive", "reproductive",
    "microbe", "yeast", "mesophile", "thermophile", "psychrophile", "halophile",
)

BIOLOGY_SUBTOPIC_KEYWORDS: Dict[BiologySubtopic, Tuple[str, ...]] = {
    "genetics_molecular": (
        "dna", "rna", "mrna", "trna", "rrna", "codon", "anticodon", "transcription",
        "translation", "replication", "operon", "allele", "genotype", "phenotype",
        "mendel", "mendelian", "punnett", "linkage", "crossing over", "chromosome",
        "mutation", "pedigree", "heterozygous", "homozygous", "dominant", "recessive",
        "nucleotide", "base pair", "polymerase", "helicase", "ligase", "intron", "exon",
        "hardy-weinberg", "dihybrid", "monohybrid", "test cross", "epistasis",
    ),
    "physiology": (
        "photosynthesis", "respiration", "glycolysis", "krebs", "calvin", "c3", "c4",
        "cam pathway", "transpiration", "osmosis", "water potential", "hormone", "auxin",
        "gibberellin", "cytokinin", "abscisic", "ethylene", "insulin", "adrenaline",
        "neuron", "synapse", "action potential", "nephron", "glomerular", "alveoli",
        "cardiac", "ecg", "blood pressure", "digestion", "peristalsis", "enzyme",
        "haemoglobin", "hemoglobin", "oxygen dissociation", "sarcomere", "muscle contraction",
    ),
    "ecology": (
        "ecosystem", "trophic", "food chain", "food web", "ecological pyramid", "biomass",
        "productivity", "gpp", "npp", "succession", "climax community", "biome", "niche",
        "population growth", "carrying capacity", "biodiversity", "endemic", "hotspot",
        "conservation", "eutrophication", "biomagnification", "greenhouse", "ozone",
        "mutualism", "commensalism", "parasitism", "predation", "competition",
    ),
    "anatomy_morphology": (
        "xylem", "phloem", "cambium", "epidermis", "cortex", "endodermis", "pericycle",
        "pith", "vascular bundle", "dicot", "monocot", "meristem", "parenchyma",
        "collenchyma", "sclerenchyma", "placentation", "aestivation", "inflorescence",
        "venation", "phyllotaxy", "epithelium", "connective tissue", "cartilage", "bone",
        "joint", "skull", "vertebra", "flower", "stamen", "ovary", "anther", "ovule",
    ),
    "cell_microbiology": (
        "mitochondria", "chloroplast", "ribosome", "lysosome", "golgi", "endoplasmic",
        "vacuole", "centrosome", "cytoskeleton", "cell cycle", "mitosis", "meiosis",
        "prophase", "metaphase", "anaphase", "telophase", "bacteria", "virus", "prion",
        "viroid", "mycoplasma", "cyanobacteria", "fungi", "protozoa", "antibiotic",
    ),
    "biotechnology": (
        "plasmid", "pcr", "restriction enzyme", "endonuclease", "recombinant", "vector",
        "pbr322", "gel electrophoresis", "bt cotton", "transgenic", "gene therapy",
        "elisa", "bioreactor", "cloning", "agrobacterium", "ti plasmid", "rna interference",
    ),
    "evolution_taxonomy": (
        "taxonomy", "binomial", "nomenclature", "herbarium", "phylum", "kingdom",
        "evolution", "darwin", "lamarck", "natural selection", "adaptive radiation",
        "homologous", "analogous", "convergent", "divergent", "speciation", "fossil",
    ),
}

CHEMISTRY_KEYWORDS: Tuple[str, ...] = (
    "molarity", "molality", "normality", "ph", "poh", "buffer", "titration", "mole",
    "moles", "stoichiometry", "oxidation", "reduction", "redox", "oxidising", "reducing",
    "enthalpy", "entropy", "gibbs", "equilibrium", "catalyst", "activation energy",
    "covalent", "ionic bond", "hydrogen bond", "isomer", "alkane", "alkene", "alkyne",
    "aldehyde", "ketone", "carboxylic", "ester", "amine", "amino acid", "peptide bond",
    "glycosidic", "phosphodiester", "hydrolysis", "condensation", "acid", "base", "salt",
    "electrolysis", "electrode", "valence", "orbital", "hybridization", "atomic number",
    "molecular mass", "biochemical", "cofactor", "prosthetic group",
)

PHYSICS_KEYWORDS: Tuple[str, ...] = (
    "velocity", "acceleration", "momentum", "force", "newton", "torque", "friction",
    "kinetic energy", "potential energy", "work done", "power", "watt", "joule",
    "wavelength", "frequency", "amplitude", "refraction", "diffraction", "interference",
    "lens", "mirror", "focal length", "magnification", "microscope", "resolving power",
    "electric field", "magnetic field", "current", "voltage", "resistance", "ohm",
    "capacitor", "inductor", "thermodynamics", "pressure", "osmotic pressure",
    "turgor pressure", "water potential", "radioactive", "half-life", "isotope",
    "spectral", "absorption spectrum", "action spectrum", "photon", "quantum",
)

# Genuine Mathematics triggers only (excludes generic English/exam words like "combination")
MATHEMATICS_KEYWORDS: Tuple[str, ...] = (
    "ncr", "npr", "factorial", "probability", "permutation", "permutations",
    "derivative", "integral", "calculus", "matrix", "matrices", "determinant",
    "logarithm", "quadratic", "polynomial", "trigonometry", "trigonometric",
    "vector", "eigenvalue", "parabola", "hyperbola", "ellipse", "asymptote",
    "inequality", "geometric progression", "arithmetic progression",
    "binomial theorem", "binomial expansion", "variance",
    "standard deviation", "chi-square", "shannon", "simpson index",
    "solve for x", "differentiate", "integrate",
)

# Regex triggers for secondary domain invocation
CHEMICAL_FORMULA_TRIGGER = re.compile(
    r"(?:"
    r"\b(?:CO[₂2]|H[₂2]O|O[₂2]|N[₂2]|NH[₃3]|CH[₄4]|C[₆6]H[₁1][₂2]O[₆6]|"
    r"H[₂2]SO[₄4]|HCl|NaOH|NaCl|CaCO[₃3]|NaHCO[₃3]|HNO[₃3]|ATP|ADP|AMP|NADH|NADPH|FAD|FADH[₂2]|"
    r"RuBP|PGA|PEP|OAA)\b"
    r"|(?:[A-Z][a-z]?[₀-₉]+){2,}"
    r"|\b(?:H|Na|K|Ca|Mg|Fe|Cl|OH|HCO[₃3]|SO[₄4]|PO[₄4])[\u207a\u207b\u00b2\u00b3\+\-]"
    r"|[→⇌]|->"
    r")"
)

UNIT_PATTERN_TRIGGER = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:"
    r"µm|μm|um|nm|mm|cm|km|mL|ml|µL|μL|uL|mg|µg|μg|ug|kg|mol/L|mmol|mM|"
    r"kPa|MPa|Pa|mmHg|atm|°C|oC|deg\s*C|Hz|kHz|MHz|kJ|kcal|mV|Ω|m/s|m/s²|g/cm³|bar"
    r")\b"
)

MATH_EXPRESSION_TRIGGER = re.compile(
    r"(?:"
    r"\b\d+\s*:\s*\d+(?:\s*:\s*\d+)*\b"               # Genetics / numerical ratios like 9:3:3:1
    r"|[a-zA-Z]\s*(?:\^|\*\*|²|³)\s*\d"              # Powers like p^2 or p²
    r"|\bdN\s*/\s*dt\b"                              # Population growth equation
    r"|[Ψψ]\s*[wsp]\s*="                             # Water potential formula
    r"|\b[a-zA-Z]\s*[\+\-\*/]\s*[a-zA-Z]\s*=\s*\d"   # Algebraic equation p + q = 1
    r"|\b\d+(?:\.\d+)?\s*%"                          # Quantitative percentage calculation
    r")"
)

# Visual requirement cues (STEM-ONLY; always require explicit visual noun with "shown")
VISUAL_CUE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "given_figure",
        re.compile(
            r"\b(?:given|following|above|below|adjacent|accompanying)\s+"
            r"(?:figure|fig\.?|diagram|graph|chart|image|illustration|picture|sketch|drawing|flowchart|pedigree|micrograph)\b",
            re.I,
        ),
    ),
    (
        "figure_below",
        re.compile(
            r"\b(?:figure|fig\.?|diagram|graph|chart|flowchart|pedigree|micrograph|picture|image)\s+"
            r"(?:given\s+)?(?:below|above|here|alongside)\b",
            re.I,
        ),
    ),
    (
        "shown_in_visual",
        re.compile(
            r"\b(?:as\s+)?(?:shown|depicted|represented|illustrated)\s+in\s+(?:the\s+)?"
            r"(?:given\s+|following\s+|above\s+|below\s+|adjacent\s+)?"
            r"(?:figure|fig\.?|diagram|graph|picture|image|chart|illustration|flowchart|pedigree|plot|micrograph)\b",
            re.I,
        ),
    ),
    (
        "refer_to_visual",
        re.compile(
            r"\brefer\s+to\s+the\s+(?:given\s+|following\s+)?"
            r"(?:figure|fig\.?|diagram|graph|picture|image|chart)\b",
            re.I,
        ),
    ),
    (
        "identify_labels",
        re.compile(
            r"\b(?:identify|recognise|recognize|match|name|select)\s+(?:the\s+)?(?:correct\s+option\s+which\s+represents\s+)?"
            r"(?:parts?|structures?|regions?|stages?|labels?|components?)?\s*"
            r"(?:labelled|labeled|marked)\s*(?:as\s+)?\(?['\"]?[A-E]['\"]?\s*(?:,|and|to)\s*['\"]?[A-E]['\"]?\)?\b",
            re.I,
        ),
    ),
    (
        "labelled_parts",
        re.compile(
            r"\b(?:labelled|labeled|marked)\s+(?:as\s+)?(?:parts?\s+)?\(?[A-E](?:\s*,\s*[A-E])*\)?(?:\b|(?=\s))",
            re.I,
        ),
    ),
    (
        "study_diagram",
        re.compile(
            r"\b(?:study|observe|examine|look\s+at|recognise|recognize)\s+the\s+(?:given\s+|following\s+)?"
            r"(?:figure|fig\.?|diagram|graph|chart|pedigree|curve|flowchart|picture|image)\b",
            re.I,
        ),
    ),
    (
        "which_graph",
        re.compile(
            r"\bwhich\s+(?:of\s+the\s+following\s+)?(?:graph|curve|diagram|figure|plot)\s+(?:correctly|best|accurately)\b",
            re.I,
        ),
    ),
    ("x_y_axes", re.compile(r"\b(?:x-axis|y-axis|abscissa|ordinate)\b", re.I)),
)

ASSERTION_REASON_RE = re.compile(
    r"(?:\bassertion\s*\(?A\)?.*\breason\s*\(?R\)?|\bstatement\s*[-–—]?\s*(?:I|1)\b.*\bstatement\s*[-–—]?\s*(?:II|2)\b)",
    re.I | re.S,
)

MATCH_FOLLOWING_RE = re.compile(
    r"(?:\bmatch\s+(?:the\s+)?(?:column|list|following|items)\b|\bcolumn\s*[-–—]?\s*(?:I|1|A)\b.*\bcolumn\s*[-–—]?\s*(?:II|2|B)\b)",
    re.I | re.S,
)


def _count_keyword_hits(text_lower: str, keywords: Tuple[str, ...]) -> int:
    hits = 0
    for kw in keywords:
        if " " in kw or "-" in kw:
            if kw in text_lower:
                hits += 2
        else:
            # Match singular or simple plural forms cleanly (e.g., chloroplast / chloroplasts)
            if re.search(rf"\b{re.escape(kw)}s?\b", text_lower):
                hits += 1
    return hits


def _detect_biology_subtopic(text_lower: str) -> BiologySubtopic:
    best_topic: BiologySubtopic = "general_biology"
    best_score = 0
    for topic, kws in BIOLOGY_SUBTOPIC_KEYWORDS.items():
        score = _count_keyword_hits(text_lower, kws)
        if score > best_score:
            best_score = score
            best_topic = topic
    return best_topic


def _detect_visual_cues(question: QuestionRecord) -> Tuple[bool, List[str]]:
    """Detect visual requirements strictly from the question STEM (never options)."""
    stem_text = (question.question_text or "").strip()
    cues: List[str] = []
    for name, pattern in VISUAL_CUE_PATTERNS:
        if pattern.search(stem_text):
            cues.append(name)

    # Structural cue: >= 2 options exist with empty text (typical image-based MCQ options)
    if question.options:
        empty_text_opts = [opt for opt in question.options if not opt.text.strip()]
        if len(empty_text_opts) >= 2:
            cues.append("empty_option_texts_expect_images")

    has_images = bool(question.images) or any(bool(o.image_paths) for o in question.options)
    requires_visual = bool(cues) or has_images
    return requires_visual, cues


def _detect_question_format(
    question: QuestionRecord,
    combined_text: str,
    requires_visual: bool,
) -> QuestionFormat:
    option_images_count = sum(1 for opt in question.options if opt.image_paths)
    empty_text_opts = sum(1 for opt in question.options if not opt.text.strip())
    if option_images_count >= 2 or (len(question.options) >= 2 and empty_text_opts >= 2):
        return "image_options"

    if ASSERTION_REASON_RE.search(combined_text):
        return "assertion_reason"

    if MATCH_FOLLOWING_RE.search(combined_text):
        return "match_the_following"

    has_stem_img = any(
        img.placement in {"stem", "figure_caption"} for img in question.images
    )
    if has_stem_img or requires_visual:
        return "stem_diagram_or_graph"

    return "text_only"


def _score_question_subjects(
    question: QuestionRecord,
) -> Tuple[Dict[SubjectName, float], str, str, bool, bool, bool]:
    """Compute subject scores using question_text + tables + options + captions/section."""
    parts = [
        question.chapter or "",
        question.exam_meta.section or "",
        question.question_text,
        "\n".join(question.tables),
        " ".join(opt.text for opt in question.options),
        " ".join(img.caption or "" for img in question.images),
        question.answer.solution_text or "",
    ]
    combined = "\n".join(p for p in parts if p).strip()
    lower = combined.lower()

    scores: Dict[SubjectName, float] = {
        "Biology": float(_count_keyword_hits(lower, BIOLOGY_KEYWORDS)),
        "Chemistry": float(_count_keyword_hits(lower, CHEMISTRY_KEYWORDS)),
        "Physics": float(_count_keyword_hits(lower, PHYSICS_KEYWORDS)),
        "Mathematics": float(_count_keyword_hits(lower, MATHEMATICS_KEYWORDS)),
    }

    has_chem_formula = bool(CHEMICAL_FORMULA_TRIGGER.search(combined))
    has_units = bool(UNIT_PATTERN_TRIGGER.search(combined))
    has_math_expr = bool(MATH_EXPRESSION_TRIGGER.search(combined))

    if has_chem_formula:
        scores["Chemistry"] += 1.5
    if has_units:
        scores["Physics"] += 1.0
    if has_math_expr:
        scores["Mathematics"] += 1.0

    sec_and_chap = f"{question.chapter or ''} {question.exam_meta.section or ''}".lower()
    if any(k in sec_and_chap for k in ("bio", "botany", "zoology", "life science", "living", "plant", "animal", "morphology", "anatomy")):
        scores["Biology"] += 3.5
    elif "chem" in sec_and_chap:
        scores["Chemistry"] += 3.5
    elif "phys" in sec_and_chap:
        scores["Physics"] += 3.5
    elif "math" in sec_and_chap:
        scores["Mathematics"] += 3.5

    return scores, combined, lower, has_chem_formula, has_units, has_math_expr


def route_question(
    question: QuestionRecord,
    document_prior: Optional[SubjectName] = None,
) -> SubjectRoutingResult:
    """Classify a QuestionRecord's subject(s), Biology subtopic, format, and routed checkers.

    Uses full `question_text + tables + options` and optionally applies a document-level
    subject prior so questions in a single-subject PDF only override the majority subject
    when strong subject-specific evidence is present.
    """
    scores, combined, lower, has_chem_formula, has_units, has_math_expr = (
        _score_question_subjects(question)
    )

    subject_priority: List[SubjectName] = ["Biology", "Chemistry", "Physics", "Mathematics"]
    raw_best: SubjectName = max(
        subject_priority,
        key=lambda subj: (scores[subj], -subject_priority.index(subj)),
    )
    if all(v == 0.0 for v in scores.values()):
        raw_best = document_prior or "Biology"

    # Apply document-level subject prior: only switch away from majority subject
    # when strong, unambiguous subject-specific evidence exists.
    primary_subject: SubjectName = raw_best
    if document_prior is not None and raw_best != document_prior:
        prior_score = scores[document_prior]
        best_score = scores[raw_best]
        strong_override = (
            best_score >= 4.0
            and best_score >= max(prior_score * 2.0, prior_score + 3.0)
        )
        if not strong_override:
            primary_subject = document_prior

    # Secondary subjects: any non-primary subject with meaningful evidence
    secondary_subjects: List[SubjectName] = []
    if primary_subject != "Biology" and scores["Biology"] >= 2.0:
        secondary_subjects.append("Biology")
    if primary_subject != "Chemistry" and (scores["Chemistry"] >= 2.0 or has_chem_formula):
        secondary_subjects.append("Chemistry")
    if primary_subject != "Physics" and (scores["Physics"] >= 2.0 or has_units):
        secondary_subjects.append("Physics")
    if primary_subject != "Mathematics" and (scores["Mathematics"] >= 2.0 or has_math_expr):
        secondary_subjects.append("Mathematics")

    bio_subtopic: Optional[BiologySubtopic] = None
    if primary_subject == "Biology" or "Biology" in secondary_subjects:
        bio_subtopic = _detect_biology_subtopic(lower)

    # Stem-only visual requirement detection
    requires_visual, visual_cues = _detect_visual_cues(question)
    q_format = _detect_question_format(question, combined, requires_visual)

    total_score = sum(scores.values())
    if total_score <= 0:
        routing_conf = 0.65 if document_prior else 0.55
    else:
        top_share = scores[primary_subject] / total_score
        routing_conf = round(min(0.98, max(0.60, 0.55 + 0.43 * top_share)), 2)

    all_subjects = [primary_subject] + secondary_subjects
    routed_checkers = ["completeness", "visual"]
    if "Biology" in all_subjects:
        routed_checkers.append("biology_checker")
    if "Chemistry" in all_subjects:
        routed_checkers.append("chemistry_checker")
    if "Physics" in all_subjects:
        routed_checkers.append("physics_unit_checker")
    if "Mathematics" in all_subjects:
        routed_checkers.append("math_checker")

    return SubjectRoutingResult(
        primary_subject=primary_subject,
        secondary_subjects=secondary_subjects,
        biology_subtopic=bio_subtopic,
        question_format=q_format,
        requires_visual=requires_visual,
        visual_cues_found=visual_cues,
        routing_confidence=routing_conf,
        routed_checkers=routed_checkers,
    )


def route_document_questions(
    questions: List[QuestionRecord],
) -> Dict[int, SubjectRoutingResult]:
    """Route all questions in a PDF using a document-level majority subject prior."""
    if not questions:
        return {}

    # Pass 1: compute raw primary subject votes across the PDF
    raw_votes: Counter[SubjectName] = Counter()
    for q in questions:
        raw_res = route_question(q, document_prior=None)
        raw_votes[raw_res.primary_subject] += 1

    majority_subject: Optional[SubjectName] = None
    if len(questions) >= 2 and raw_votes:
        top_subj, top_cnt = raw_votes.most_common(1)[0]
        if top_cnt / len(questions) >= 0.50:
            majority_subject = top_subj

    # Pass 2: apply document-level subject prior cleanly
    return {
        idx: route_question(q, document_prior=majority_subject)
        for idx, q in enumerate(questions)
    }
