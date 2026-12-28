"""Guideline-derived backbone K = (V, E, A): nodes, typed edges, decision rules and SNOMED CT codes (Section III-A)."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

BACKBONE_VERSION = "v1.0.0"


class NodeKind(str, Enum):
    SYMPTOM = "symptom"
    CRITERION = "criterion"
    INSTRUMENT_ITEM = "instrument_item"
    RISK_STATE = "risk_state"
    DIAGNOSIS = "diagnosis"
    RISK_FACTOR = "risk_factor"
    EXCLUSION = "exclusion"
    QUALIFIER = "qualifier"


class EdgeType(str, Enum):
    CRITERION_OF = "criterion_of"
    CAUSES = "causes"
    EXACERBATES = "exacerbates"
    INDICATES_RISK = "indicates_risk"
    TEMPORAL_PRECEDES = "temporal_precedes"
    CONTRAINDICATES = "contraindicates"
    MEASURES = "measures"


@dataclass(frozen=True)
class Node:
    id: str
    label: str
    kind: NodeKind
    snomed: str | None
    snomed_display: str | None = None
    tier: int = 0
    definition: str = ""
    snomed_note: str = ""
    contested: bool = False


@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    type: EdgeType
    source: str
    contested: bool = False
    note: str = ""


@dataclass(frozen=True)
class Axiom:
    id: str
    statement: str
    source: str
    asp_predicate: str


TIERS = {
    0: "context / distal risk factors",
    1: "instrument items (observed measurements)",
    2: "symptoms / clinical findings",
    3: "criteria and qualifiers (duration, impairment)",
    4: "diagnostic and risk states",
}


NODES: list[Node] = [
    Node("SYM_depressed_mood", "Depressed mood", NodeKind.SYMPTOM, "366979004", "Depressed mood",
         tier=2, definition="DSM-5 MDD Criterion A1: depressed mood most of the day, nearly every day."),
    Node("SYM_anhedonia", "Anhedonia", NodeKind.SYMPTOM, "28669007", "Anhedonia",
         tier=2, definition="DSM-5 MDD Criterion A2: markedly diminished interest or pleasure in "
                            "all, or almost all, activities."),
    Node("SYM_appetite_weight", "Appetite or weight change", NodeKind.SYMPTOM, "289163007", "Appetite problem",
         tier=2, definition="DSM-5 MDD Criterion A3: significant weight change or appetite change.",
         snomed_note="'Appetite problem' (289163007) chosen as the bidirectional parent; the "
                     "directional children 79890006 (Loss of appetite) and 72405004 (Increased "
                     "appetite) are attached as refinements because DSM-5 A3 covers both directions."),
    Node("SYM_insomnia", "Insomnia", NodeKind.SYMPTOM, "193462001", "Insomnia",
         tier=2, definition="DSM-5 MDD Criterion A4 (decreased-sleep pole)."),
    Node("SYM_hypersomnia", "Hypersomnia", NodeKind.SYMPTOM, "77692006", "Hypersomnia",
         tier=2, definition="DSM-5 MDD Criterion A4 (increased-sleep pole)."),
    Node("SYM_psychomotor_agitation", "Psychomotor agitation", NodeKind.SYMPTOM, "47295007",
         "Psychomotor agitation", tier=2, definition="DSM-5 MDD Criterion A5 (agitation pole); "
         "must be observable by others, not merely subjective."),
    Node("SYM_psychomotor_retardation", "Psychomotor retardation", NodeKind.SYMPTOM, "1144814003",
         "Psychomotor retardation", tier=2, definition="DSM-5 MDD Criterion A5 (retardation pole)."),
    Node("SYM_fatigue", "Fatigue or loss of energy", NodeKind.SYMPTOM, "84229001", "Fatigue",
         tier=2, definition="DSM-5 MDD Criterion A6."),
    Node("SYM_worthlessness", "Worthlessness or excessive guilt", NodeKind.SYMPTOM, "162220005",
         "Poor self-esteem", tier=2,
         definition="DSM-5 MDD Criterion A7: feelings of worthlessness or excessive/inappropriate guilt.",
         snomed_note="SNOMED CT International 20250201 has no concept 'feeling of worthlessness'. "
                     "162220005 (Poor self-esteem) is the nearest verified finding; the guilt pole "
                     "is represented by the separate node SYM_guilt (7571003)."),
    Node("SYM_guilt", "Excessive or inappropriate guilt", NodeKind.SYMPTOM, "7571003", "Feeling guilt",
         tier=2, definition="Guilt pole of DSM-5 MDD Criterion A7."),
    Node("SYM_concentration", "Diminished concentration", NodeKind.SYMPTOM, "26329005", "Poor concentration",
         tier=2, definition="DSM-5 MDD Criterion A8 (concentration pole)."),
    Node("SYM_indecisiveness", "Indecisiveness", NodeKind.SYMPTOM, "247585004", "Difficulty making decisions",
         tier=2, definition="DSM-5 MDD Criterion A8 (indecisiveness pole)."),
    Node("SYM_death_thoughts", "Recurrent thoughts of death", NodeKind.SYMPTOM, "276303005",
         "Preoccupation with death", tier=2,
         definition="DSM-5 MDD Criterion A9 (passive pole): recurrent thoughts of death, not merely "
                    "fear of dying."),
    Node("SYM_suicidal_ideation", "Suicidal ideation", NodeKind.SYMPTOM, "6471006", "Suicidal thoughts",
         tier=2, definition="DSM-5 MDD Criterion A9 (active pole); also C-SSRS ideation entry point."),

    Node("SYM_wish_dead", "Wish to be dead", NodeKind.SYMPTOM, None, None, tier=2,
         definition="C-SSRS ideation level 1: wish to be dead / wish not to wake up.",
         snomed_note="No acceptable SNOMED CT International 20250201 concept for 'wish to be dead' "
                     "was found (searched: 'Wishes to be dead', 'Death wish', 'Wants to die'). "
                     "Deliberately left unmapped rather than coerced onto 276303005 "
                     "(Preoccupation with death), which is a distinct DSM-5 A9 concept."),
    Node("SYM_nonspecific_ideation", "Non-specific active suicidal ideation", NodeKind.SYMPTOM,
         "225457007", "Feeling suicidal", tier=2,
         definition="C-SSRS ideation level 2: general non-specific thoughts of killing oneself, "
                    "without method, intent or plan."),
    Node("SYM_ideation_with_method", "Suicidal ideation with method", NodeKind.SYMPTOM, "267073005",
         "Suicidal", tier=2,
         definition="C-SSRS ideation level 3: active ideation with any method considered, "
                    "without intent to act.",
         snomed_note="267073005 (Suicidal) used as the graded-ideation anchor; SNOMED CT does not "
                     "carry a method-specific ideation concept."),
    Node("SYM_ideation_with_intent", "Suicidal ideation with intent", NodeKind.SYMPTOM, "304594002",
         "Suicidal intent", tier=2,
         definition="C-SSRS ideation level 4: active ideation with some intent to act, without plan."),
    Node("SYM_ideation_with_plan", "Suicidal ideation with plan and intent", NodeKind.SYMPTOM,
         "247650009", "Planning suicide", tier=2,
         definition="C-SSRS ideation level 5: active ideation with a specific plan and intent."),
    Node("SYM_suicidal_behavior", "Suicidal behaviour", NodeKind.SYMPTOM, "425104003", "Suicidal behaviour",
         tier=2, definition="C-SSRS behaviour category: preparatory acts, aborted or interrupted attempts.",
         snomed_note="Display recorded as the server's preferred term ('behaviour', en-GB); the "
                     "ValueSet/$expand search surfaced the en-US synonym 'behavior'. "
                     "$lookup is treated as canonical."),
    Node("SYM_suicide_threat", "Suicide threat", NodeKind.SYMPTOM, "41501003", "Threatening suicide",
         tier=2, definition="Verbal or written communication of suicidal intent."),
    Node("SYM_suicide_attempt", "Suicide attempt", NodeKind.SYMPTOM, "82313006", "Suicide attempt",
         tier=2, definition="C-SSRS behaviour category: a potentially self-injurious act with at "
                            "least some intent to die."),
    Node("SYM_self_harm_thoughts", "Thoughts of deliberate self harm", NodeKind.SYMPTOM, "401229000",
         "Thoughts of deliberate self harm", tier=2,
         definition="Self-harm ideation without established suicidal intent; distinguished from "
                    "SYM_suicidal_ideation because C-SSRS separates intent-to-die from self-injury."),
    Node("SYM_hx_attempt", "History of attempted suicide", NodeKind.SYMPTOM, "161474000",
         "History of attempted suicide", tier=0,
         definition="Prior attempt: the single strongest distal predictor of future attempt."),

    Node("QUAL_duration_2w", "Symptoms present >= 2 weeks", NodeKind.QUALIFIER, "162442009",
         "Time symptom lasts", tier=3,
         definition="DSM-5 MDD Criterion A duration requirement: the same 2-week period.",
         snomed_note="162442009 is an observable ('Time symptom lasts'); the >=2-week threshold is "
                     "carried by the ASP rule, not by the SNOMED concept."),
    Node("QUAL_impairment", "Clinically significant distress or impairment", NodeKind.QUALIFIER,
         "27179007", "Disturbance in role performance", tier=3,
         definition="DSM-5 MDD Criterion B: symptoms cause clinically significant distress or "
                    "impairment in social, occupational or other important areas of functioning.",
         snomed_note="27179007 (Disturbance in role performance) is the nearest verified concept; "
                     "SNOMED CT International 20250201 has no generic 'functional impairment' finding."),
    Node("QUAL_mandatory_met", "At least one mandatory Criterion-A symptom present", NodeKind.CRITERION,
         None, None, tier=3,
         definition="DSM-5 requires that at least one of the >=5 symptoms is depressed mood or "
                    "anhedonia. Derived, not observed.",
         snomed_note="Derived criterion slot; no SNOMED concept applies."),
    Node("QUAL_count_ge5", "At least 5 Criterion-A symptoms present", NodeKind.CRITERION, None, None,
         tier=3, definition="DSM-5 MDD Criterion A count threshold. Derived, not observed.",
         snomed_note="Derived criterion slot; no SNOMED concept applies."),

    Node("DX_mdd", "Major depressive disorder", NodeKind.DIAGNOSIS, "370143000",
         "Major depressive disorder", tier=4,
         definition="DSM-5 MDD, established when Criterion A (count + mandatory + duration), "
                    "Criterion B (impairment) hold and exclusions are absent."),
    Node("DX_depressive_disorder", "Depressive disorder", NodeKind.DIAGNOSIS, "35489007",
         "Depressive disorder", tier=4, definition="Parent depressive-disorder state."),
    Node("SEV_none", "No/minimal depressive symptoms (PHQ-8 0-4)", NodeKind.DIAGNOSIS, None, None,
         tier=4, definition="PHQ-8 severity band 0-4.",
         snomed_note="A questionnaire severity band, not a disorder; deliberately unmapped so that "
                     "an instrument band is never asserted as a SNOMED disorder."),
    Node("SEV_mild", "Mild depression (PHQ-8 5-9)", NodeKind.DIAGNOSIS, "87512008",
         "Mild major depression", tier=4, definition="PHQ-8 severity band 5-9."),
    Node("SEV_moderate", "Moderate depression (PHQ-8 10-14)", NodeKind.DIAGNOSIS, "832007",
         "Moderate major depression", tier=4, definition="PHQ-8 severity band 10-14."),
    Node("SEV_modsevere", "Moderately severe depression (PHQ-8 15-19)", NodeKind.DIAGNOSIS, "719592004",
         "Moderately severe major depression", tier=4, definition="PHQ-8 severity band 15-19."),
    Node("SEV_severe", "Severe depression (PHQ-8 20-24)", NodeKind.DIAGNOSIS, "75084000",
         "Severe major depression without psychotic features", tier=4,
         definition="PHQ-8 severity band 20-24.",
         snomed_note="Psychosis cannot be assessed from PHQ-8 or from an interview transcript; the "
                     "'without psychotic features' concept is used to avoid over-coding."),

    Node("RISK_none", "No elevated suicide risk", NodeKind.RISK_STATE, "394687007",
         "At low risk for suicide", tier=4, definition="C-SSRS: no ideation, no behaviour."),
    Node("RISK_low", "Low suicide risk", NodeKind.RISK_STATE, "394687007", "At low risk for suicide",
         tier=4, definition="C-SSRS ideation levels 1-2 without behaviour."),
    Node("RISK_moderate", "Moderate suicide risk", NodeKind.RISK_STATE, "394686003", "Moderate suicide risk",
         tier=4, definition="C-SSRS ideation level 3, or elevated distal risk-factor burden."),
    Node("RISK_high", "High suicide risk", NodeKind.RISK_STATE, "394685004", "High suicide risk",
         tier=4, definition="C-SSRS ideation levels 4-5, or any behaviour/attempt."),
    Node("RISK_elevated_generic", "At increased risk for suicide", NodeKind.RISK_STATE, "225444004",
         "At increased risk for suicide", tier=4,
         definition="Umbrella elevated-risk state used for FHIR-coded output."),

    Node("RF_hopelessness", "Hopelessness", NodeKind.SYMPTOM, "307077003", "Feeling hopeless",
         tier=2,
         definition="Hopelessness. Classified at tier 2 as a clinical finding (SNOMED 307077003 is "
                    "a finding, not a context), because it is caused by depressive symptoms and in "
                    "turn is the established proximal risk factor for suicidal ideation. It keeps "
                    "the RF_ id prefix for stability of the ASP mapping; its role in the decision "
                    "rules is risk_factor(hopelessness)."),
    Node("RF_social_isolation", "Social isolation", NodeKind.RISK_FACTOR, "422650009", "Social isolation",
         tier=0, definition="Social isolation / low connectedness."),
    Node("RF_substance_use", "Substance use disorder", NodeKind.RISK_FACTOR, "1306691007",
         "Substance use disorder", tier=0, definition="Comorbid substance use disorder."),
    Node("RF_anxiety", "Anxiety", NodeKind.RISK_FACTOR, "48694002", "Anxiety", tier=0,
         definition="Comorbid anxiety."),
    Node("RF_ptsd", "Posttraumatic stress disorder", NodeKind.RISK_FACTOR, "47505003",
         "Posttraumatic stress disorder", tier=0,
         definition="Comorbid PTSD (E-DAIC carries PCL-C, so this node is observable in that corpus)."),
    Node("RF_bereavement", "Bereavement", NodeKind.RISK_FACTOR, "74506000", "Bereavement", tier=0,
         definition="Recent loss."),
    Node("RF_chronic_pain", "Chronic pain", NodeKind.RISK_FACTOR, "82423001", "Chronic pain", tier=0,
         definition="Chronic pain as a depression and suicide risk factor."),
    Node("RF_unemployment", "Chronic unemployment", NodeKind.RISK_FACTOR, "160900005",
         "Chronic unemployment", tier=0, definition="Economic/occupational stressor."),
    Node("RF_means_access", "Access to planned means of suicide", NodeKind.RISK_FACTOR, "711561004",
         "Has access to planned means of suicide", tier=0,
         definition="Means access: modifies risk sharply when a plan is present."),

    Node("EXCL_bipolar", "Bipolar disorder", NodeKind.EXCLUSION, "13746004", "Bipolar disorder",
         tier=4, definition="A manic/hypomanic history reclassifies the episode; blocks an MDD conclusion."),
    Node("EXCL_schizophrenia", "Schizophrenia", NodeKind.EXCLUSION, "58214004", "Schizophrenia",
         tier=4, definition="Psychotic-spectrum differential."),
    Node("EXCL_substance_induced", "Substance-induced mood disorder", NodeKind.EXCLUSION, "37331004",
         "Organic mood disorder caused by psychoactive substance", tier=4,
         definition="DSM-5 MDD Criterion C: the episode is not attributable to a substance or "
                    "another medical condition."),
]

PHQ8_ITEMS: list[tuple[str, str, str, str]] = [
    ("PHQ8_1_nointerest", "Little interest or pleasure in doing things", "PHQ_8NoInterest", "SYM_anhedonia"),
    ("PHQ8_2_depressed", "Feeling down, depressed, or hopeless", "PHQ_8Depressed", "SYM_depressed_mood"),
    ("PHQ8_3_sleep", "Trouble falling/staying asleep, or sleeping too much", "PHQ_8Sleep", "SYM_insomnia"),
    ("PHQ8_4_tired", "Feeling tired or having little energy", "PHQ_8Tired", "SYM_fatigue"),
    ("PHQ8_5_appetite", "Poor appetite or overeating", "PHQ_8Appetite", "SYM_appetite_weight"),
    ("PHQ8_6_failure", "Feeling bad about yourself / that you are a failure", "PHQ_8Failure", "SYM_worthlessness"),
    ("PHQ8_7_concentrating", "Trouble concentrating on things", "PHQ_8Concentrating", "SYM_concentration"),
    ("PHQ8_8_moving", "Moving/speaking slowly, or being fidgety/restless", "PHQ_8Moving", "SYM_psychomotor_retardation"),
]

PHQ8_SECONDARY_TARGETS: dict[str, list[str]] = {
    "PHQ8_2_depressed": ["RF_hopelessness"],
    "PHQ8_3_sleep": ["SYM_hypersomnia"],
    "PHQ8_6_failure": ["SYM_guilt"],
    "PHQ8_8_moving": ["SYM_psychomotor_agitation"],
}

PHQ8_MISSING_CRITERION = {
    "dsm5_criterion": "A9",
    "symptom_nodes": ["SYM_death_thoughts", "SYM_suicidal_ideation"],
    "phq9_item": 9,
    "note": "PHQ-8 omits PHQ-9 item 9 ('Thoughts that you would be better off dead, or of hurting "
            "yourself'). E-DAIC therefore cannot supply suicidality labels; the suicidality task is "
            "run on reddit_c_ssrs and the split is a stated design choice, not an oversight.",
}

PHQ8_CUTPOINTS: list[tuple[int, int, str]] = [
    (0, 4, "SEV_none"),
    (5, 9, "SEV_mild"),
    (10, 14, "SEV_moderate"),
    (15, 19, "SEV_modsevere"),
    (20, 24, "SEV_severe"),
]
PHQ8_BINARY_THRESHOLD = 10

CSSRS_ORDER: list[tuple[str, int, str]] = [
    ("Supportive", 0, "RISK_none"),
    ("Indicator", 1, "RISK_low"),
    ("Ideation", 2, "RISK_moderate"),
    ("Behavior", 3, "RISK_high"),
    ("Attempt", 4, "RISK_high"),
]

CSSRS_IDEATION_LEVELS: list[tuple[int, str]] = [
    (1, "SYM_wish_dead"),
    (2, "SYM_nonspecific_ideation"),
    (3, "SYM_ideation_with_method"),
    (4, "SYM_ideation_with_intent"),
    (5, "SYM_ideation_with_plan"),
]


_DSM5 = "DSM-5 MDD Criterion A (APA 2013)"
_DSM5B = "DSM-5 MDD Criterion B (APA 2013)"
_DSM5C = "DSM-5 MDD Criterion C/D/E exclusions (APA 2013)"
_CSSRS = "C-SSRS (Posner et al. 2011)"
_PHQ8 = "PHQ-8 item semantics (Kroenke et al. 2009)"
_SCT = "SNOMED CT International 20250201 IS-A / associated-with structure"
_RISK = "Suicide-risk literature (see backbone/validation/edge_provenance.md)"

CRITERION_A_SYMPTOMS = [
    "SYM_depressed_mood", "SYM_anhedonia", "SYM_appetite_weight", "SYM_insomnia",
    "SYM_hypersomnia", "SYM_psychomotor_agitation", "SYM_psychomotor_retardation",
    "SYM_fatigue", "SYM_worthlessness", "SYM_guilt", "SYM_concentration",
    "SYM_indecisiveness", "SYM_death_thoughts", "SYM_suicidal_ideation",
]
MANDATORY_SYMPTOMS = ["SYM_depressed_mood", "SYM_anhedonia"]


def _build_edges() -> list[Edge]:
    E: list[Edge] = []

    for node_id, _label, _col, target in PHQ8_ITEMS:
        E.append(Edge(node_id, target, EdgeType.MEASURES, _PHQ8))
        for extra in PHQ8_SECONDARY_TARGETS.get(node_id, []):
            E.append(Edge(node_id, extra, EdgeType.MEASURES, _PHQ8,
                          note="secondary target: the PHQ-8 item wording spans two backbone nodes"))

    for sym in CRITERION_A_SYMPTOMS:
        E.append(Edge(sym, "QUAL_count_ge5", EdgeType.CRITERION_OF, _DSM5))
    for sym in MANDATORY_SYMPTOMS:
        E.append(Edge(sym, "QUAL_mandatory_met", EdgeType.CRITERION_OF, _DSM5))

    for slot in ["QUAL_count_ge5", "QUAL_mandatory_met", "QUAL_duration_2w", "QUAL_impairment"]:
        E.append(Edge(slot, "DX_mdd", EdgeType.CRITERION_OF, _DSM5 if slot != "QUAL_impairment" else _DSM5B))
    E.append(Edge("DX_mdd", "DX_depressive_disorder", EdgeType.CRITERION_OF, _SCT,
                  note="SNOMED CT IS-A: 370143000 is-a 35489007"))

    for ex in ["EXCL_bipolar", "EXCL_schizophrenia", "EXCL_substance_induced"]:
        E.append(Edge(ex, "DX_mdd", EdgeType.CONTRAINDICATES, _DSM5C))

    for _lo, _hi, sev in PHQ8_CUTPOINTS:
        if sev != "SEV_none":
            E.append(Edge(sev, "DX_depressive_disorder", EdgeType.CRITERION_OF, _SCT,
                          note="SNOMED CT IS-A from the severity concept to the parent disorder"))

    causal: list[tuple[str, str, EdgeType, str, bool]] = [
        ("SYM_depressed_mood", "SYM_anhedonia", EdgeType.EXACERBATES, _DSM5, True),
        ("SYM_insomnia", "SYM_fatigue", EdgeType.CAUSES, _SCT, False),
        ("SYM_hypersomnia", "SYM_fatigue", EdgeType.CAUSES, _SCT, False),
        ("SYM_fatigue", "SYM_concentration", EdgeType.CAUSES, _SCT, False),
        ("SYM_fatigue", "SYM_psychomotor_retardation", EdgeType.EXACERBATES, _SCT, True),
        ("SYM_concentration", "SYM_indecisiveness", EdgeType.CAUSES, _DSM5, False),
        ("SYM_worthlessness", "SYM_guilt", EdgeType.EXACERBATES, _DSM5, False),
        ("RF_social_isolation", "SYM_depressed_mood", EdgeType.EXACERBATES, _RISK, False),
        ("RF_chronic_pain", "SYM_insomnia", EdgeType.CAUSES, _SCT, False),
        ("RF_chronic_pain", "SYM_depressed_mood", EdgeType.CAUSES, _RISK, False),
        ("RF_bereavement", "SYM_depressed_mood", EdgeType.CAUSES, _RISK, False),
        ("RF_unemployment", "SYM_worthlessness", EdgeType.EXACERBATES, _RISK, True),
        ("RF_substance_use", "SYM_depressed_mood", EdgeType.EXACERBATES, _RISK, False),
        ("RF_anxiety", "SYM_insomnia", EdgeType.CAUSES, _SCT, False),
        ("RF_ptsd", "SYM_insomnia", EdgeType.CAUSES, _SCT, False),
        ("RF_ptsd", "SYM_depressed_mood", EdgeType.EXACERBATES, _RISK, False),
        ("SYM_worthlessness", "RF_hopelessness", EdgeType.CAUSES, _RISK, False),
        ("RF_hopelessness", "SYM_suicidal_ideation", EdgeType.CAUSES, _RISK, False),
        ("SYM_depressed_mood", "RF_hopelessness", EdgeType.CAUSES, _RISK, False),
    ]
    for s, d, t, src, contested in causal:
        E.append(Edge(s, d, t, src, contested=contested))

    ideation_nodes = [n for _lvl, n in CSSRS_IDEATION_LEVELS]
    for a, b in zip(ideation_nodes, ideation_nodes[1:]):
        E.append(Edge(a, b, EdgeType.TEMPORAL_PRECEDES, _CSSRS,
                      note="C-SSRS ideation severity is ordinal: level k+1 subsumes level k"))
    E.append(Edge("SYM_ideation_with_plan", "SYM_suicidal_behavior", EdgeType.TEMPORAL_PRECEDES, _CSSRS))
    E.append(Edge("SYM_suicidal_behavior", "SYM_suicide_attempt", EdgeType.TEMPORAL_PRECEDES, _CSSRS))
    E.append(Edge("SYM_suicidal_ideation", "SYM_nonspecific_ideation", EdgeType.CRITERION_OF, _CSSRS,
                  note="the DSM-5 A9 active-ideation node is the C-SSRS ideation entry point"))

    risk_map: list[tuple[str, str]] = [
        ("SYM_wish_dead", "RISK_low"),
        ("SYM_nonspecific_ideation", "RISK_low"),
        ("SYM_self_harm_thoughts", "RISK_low"),
        ("SYM_ideation_with_method", "RISK_moderate"),
        ("SYM_ideation_with_intent", "RISK_high"),
        ("SYM_ideation_with_plan", "RISK_high"),
        ("SYM_suicidal_behavior", "RISK_high"),
        ("SYM_suicide_threat", "RISK_moderate"),
        ("SYM_suicide_attempt", "RISK_high"),
        ("SYM_hx_attempt", "RISK_moderate"),
        ("RF_hopelessness", "RISK_moderate"),
        ("RF_means_access", "RISK_high"),
        ("RF_social_isolation", "RISK_low"),
        ("RF_substance_use", "RISK_moderate"),
        ("SEV_severe", "RISK_moderate"),
        ("SEV_modsevere", "RISK_low"),
    ]
    for s, d in risk_map:
        E.append(Edge(s, d, EdgeType.INDICATES_RISK, _CSSRS if s.startswith("SYM_") else _RISK))
    for r in ["RISK_low", "RISK_moderate", "RISK_high"]:
        E.append(Edge(r, "RISK_elevated_generic", EdgeType.INDICATES_RISK, _SCT,
                      note="rolls up to the SNOMED-coded umbrella risk state used in FHIR output"))

    E.append(Edge("RF_means_access", "SYM_ideation_with_plan", EdgeType.EXACERBATES, _RISK))
    return E


EDGES: list[Edge] = _build_edges()


AXIOMS: list[Axiom] = [
    Axiom("AX_MDD_COUNT", "At least 5 of the 9 DSM-5 Criterion-A symptoms are present during the "
          "same 2-week period.", _DSM5, "criterion_a_count_met"),
    Axiom("AX_MDD_MANDATORY", "At least one of the present symptoms is depressed mood or anhedonia.",
          _DSM5, "mandatory_symptom_met"),
    Axiom("AX_MDD_DURATION", "The symptoms are present for at least 2 weeks.", _DSM5, "duration_met"),
    Axiom("AX_MDD_IMPAIRMENT", "The symptoms cause clinically significant distress or impairment.",
          _DSM5B, "impairment_met"),
    Axiom("AX_MDD_EXCLUSION", "No manic/hypomanic history, psychotic-disorder attribution, or "
          "substance/medical attribution.", _DSM5C, "exclusion_absent"),
    Axiom("AX_MDD_DX", "MDD holds iff count, mandatory, duration and impairment hold and no "
          "exclusion applies.", _DSM5, "diagnosis(mdd)"),
    Axiom("AX_PHQ8_BAND", "PHQ-8 total maps to exactly one severity band by the published "
          "cut-points 0-4/5-9/10-14/15-19/20-24.", _PHQ8, "severity_band"),
    Axiom("AX_CSSRS_ORDINAL", "C-SSRS ideation levels are ordinal: asserting level k entails all "
          "levels < k.", _CSSRS, "ideation_level"),
    Axiom("AX_CSSRS_BEHAVIOR_DOMINATES", "Any suicidal behaviour or attempt yields high risk "
          "irrespective of the reported ideation level.", _CSSRS, "risk_level"),
    Axiom("AX_RISK_MONOTONE", "Risk level is monotone non-decreasing in ideation level.", _CSSRS,
          "risk_monotone"),
    Axiom("AX_MEANS_ESCALATION", "Plan-level ideation with access to the planned means yields high "
          "risk.", _RISK, "risk_level"),
    Axiom("AX_NO_PHQ8_SUICIDALITY", "PHQ-8 does not measure DSM-5 Criterion A9; no A9 assertion may "
          "be derived from a PHQ-8 item.", _PHQ8, "forbidden_derivation"),
]

NODES_BY_ID: dict[str, Node] = {n.id: n for n in NODES}

for _nid, _lab, _col, _tgt in PHQ8_ITEMS:
    NODES_BY_ID[_nid] = Node(
        _nid, _lab, NodeKind.INSTRUMENT_ITEM, "720433000", "Patient Health Questionnaire Nine Item score",
        tier=1, definition=f"PHQ-8 item; E-DAIC column {_col!r}; 0-3 Likert.",
        snomed_note="SNOMED CT International 20250201 has a PHQ-9 score observable (720433000) but "
                    "no PHQ-8 observable; the PHQ-9 concept is used with this deviation recorded.",
    )
NODES = list(NODES_BY_ID.values())
