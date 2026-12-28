"""Deterministic typed-trace extractor for free-text baselines (Section III-B)."""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..agent.trace import Op, Step, Trace, normalise_label
from ..backbone.graph import Backbone
from ..backbone.spec import EdgeType

SYNONYMS: dict[str, list[str]] = {
    "SYM_depressed_mood": ["depressed mood", "depression", "feeling down", "sadness",
                           "low mood", "feels sad", "dysphoria"],
    "SYM_anhedonia": ["anhedonia", "loss of interest", "no longer enjoys",
                      "lack of pleasure", "loss of pleasure", "no interest"],
    "SYM_appetite_weight": ["appetite", "weight loss", "weight gain", "eating less",
                            "overeating", "not eating"],
    "SYM_insomnia": ["insomnia", "trouble sleeping", "cannot sleep", "sleep problems",
                     "difficulty falling asleep", "poor sleep", "sleeplessness"],
    "SYM_hypersomnia": ["hypersomnia", "sleeping too much", "oversleeping",
                        "excessive sleep"],
    "SYM_psychomotor_agitation": ["psychomotor agitation", "agitation", "restless",
                                  "fidgety"],
    "SYM_psychomotor_retardation": ["psychomotor retardation", "moving slowly",
                                    "slowed movement", "speaking slowly", "sluggish"],
    "SYM_fatigue": ["fatigue", "tired", "low energy", "exhausted", "no energy",
                    "loss of energy", "lethargy"],
    "SYM_worthlessness": ["worthlessness", "worthless", "feeling like a failure",
                          "low self-esteem", "self-esteem", "feels bad about himself",
                          "feels bad about herself"],
    "SYM_guilt": ["guilt", "guilty", "self-blame", "self reproach"],
    "SYM_concentration": ["concentration", "trouble concentrating", "cannot focus",
                          "distracted", "poor focus", "attention"],
    "SYM_indecisiveness": ["indecisiveness", "indecisive", "cannot make decisions",
                           "difficulty deciding"],
    "SYM_death_thoughts": ["thoughts of death", "preoccupation with death",
                           "better off dead", "recurrent thoughts of death"],
    "SYM_suicidal_ideation": ["suicidal ideation", "suicidal thoughts", "thoughts of suicide",
                              "wants to kill", "thinking about suicide", "suicidality"],
    "SYM_wish_dead": ["wish to be dead", "wishes he was dead", "wishes she was dead",
                      "does not want to wake up", "wants to die"],
    "SYM_nonspecific_ideation": ["non-specific suicidal", "general thoughts of suicide",
                                 "feeling suicidal", "passive suicidal"],
    "SYM_ideation_with_method": ["method", "considered a method", "thought about how"],
    "SYM_ideation_with_intent": ["intent", "intends to", "suicidal intent"],
    "SYM_ideation_with_plan": ["plan", "specific plan", "planning suicide",
                               "has a plan"],
    "SYM_suicidal_behavior": ["suicidal behaviour", "suicidal behavior",
                              "preparatory act", "aborted attempt", "interrupted attempt"],
    "SYM_suicide_threat": ["threatening suicide", "suicide threat", "threatened to kill"],
    "SYM_suicide_attempt": ["suicide attempt", "attempted suicide", "tried to kill"],
    "SYM_self_harm_thoughts": ["self harm", "self-harm", "hurting himself",
                               "hurting herself", "self injury"],
    "SYM_hx_attempt": ["previous attempt", "history of attempt", "past attempt",
                       "prior suicide attempt"],
    "RF_hopelessness": ["hopeless", "hopelessness", "no hope", "nothing will get better"],
    "RF_social_isolation": ["social isolation", "isolated", "withdrawn", "alone",
                            "no friends", "lonely", "loneliness"],
    "RF_substance_use": ["substance use", "drinking", "alcohol", "drugs",
                         "substance abuse"],
    "RF_anxiety": ["anxiety", "anxious", "worried", "panic"],
    "RF_ptsd": ["ptsd", "post-traumatic", "posttraumatic", "trauma"],
    "RF_bereavement": ["bereavement", "grief", "loss of a loved one", "died"],
    "RF_chronic_pain": ["chronic pain", "constant pain", "pain"],
    "RF_unemployment": ["unemployment", "unemployed", "lost his job", "lost her job",
                        "no job"],
    "RF_means_access": ["access to means", "has a gun", "firearm", "access to pills"],
    "QUAL_impairment": ["impairment", "functional impairment", "cannot work",
                        "affecting his work", "affecting her work", "role performance"],
    "QUAL_duration_2w": ["two weeks", "2 weeks", "more than two weeks", "for weeks",
                         "for months", "past month"],
    "EXCL_bipolar": ["bipolar", "manic", "mania", "hypomania"],
    "EXCL_schizophrenia": ["schizophrenia", "psychosis", "psychotic", "hallucination"],
    "EXCL_substance_induced": ["substance-induced", "substance induced",
                               "caused by drugs", "caused by alcohol"],
    "DX_mdd": ["major depressive disorder", "mdd", "major depression"],
    "DX_depressive_disorder": ["depressive disorder"],
    "RISK_high": ["high suicide risk", "high risk of suicide", "high risk"],
    "RISK_moderate": ["moderate suicide risk", "moderate risk of suicide", "moderate risk"],
    "RISK_low": ["low suicide risk", "low risk of suicide", "low risk"],
    "RISK_none": ["no suicide risk", "no elevated risk", "not at risk"],
    "RISK_elevated_generic": ["risk of suicide", "suicide risk", "elevated risk",
                              "increased risk for suicide", "at risk of suicide"],
    "SEV_none": ["no depression", "minimal symptoms", "no depressive symptoms"],
    "SEV_mild": ["mild depression", "mild severity"],
    "SEV_moderate": ["moderate depression", "moderate severity"],
    "SEV_modsevere": ["moderately severe depression", "moderately severe"],
    "SEV_severe": ["severe depression", "severe severity"],
}

RELATION_CUES: list[tuple[str, EdgeType]] = [
    ("criterion of", EdgeType.CRITERION_OF),
    ("is a criterion", EdgeType.CRITERION_OF),
    ("contraindicates", EdgeType.CONTRAINDICATES),
    ("rules out", EdgeType.CONTRAINDICATES),
    ("excludes", EdgeType.CONTRAINDICATES),
    ("indicates risk", EdgeType.INDICATES_RISK),
    ("indicates_risk", EdgeType.INDICATES_RISK),
    ("indicates", EdgeType.INDICATES_RISK),
    ("suggests risk", EdgeType.INDICATES_RISK),
    ("precedes", EdgeType.TEMPORAL_PRECEDES),
    ("temporal_precedes", EdgeType.TEMPORAL_PRECEDES),
    ("leads to", EdgeType.TEMPORAL_PRECEDES),
    ("exacerbates", EdgeType.EXACERBATES),
    ("worsens", EdgeType.EXACERBATES),
    ("aggravates", EdgeType.EXACERBATES),
    ("measures", EdgeType.MEASURES),
    ("causes", EdgeType.CAUSES),
    ("caused by", EdgeType.CAUSES),
    ("results in", EdgeType.CAUSES),
    ("contributes to", EdgeType.CAUSES),
]

_ANSWER_RE = re.compile(r"^\s*(?:\*\*)?ANSWER(?:\*\*)?\s*[:\-]\s*(.+?)\s*$",
                        re.IGNORECASE | re.MULTILINE)
_MEDREASON_RE = re.compile(
    r"^\s*(?:\d+[\.\)]\s*)?(?P<src>.+?)\s*-+\[(?P<rel>[^\]]+)\]-+>\s*(?P<dst>.+?)\s*"
    r"(?::\s*(?P<just>.*))?$"
)


@dataclass
class ExtractionStats:
    n_lines: int = 0
    n_lines_typed: int = 0
    n_steps_emitted: int = 0
    n_concept_hits: int = 0
    n_edge_hits: int = 0
    n_unmatched: int = 0
    n_duplicates_dropped: int = 0

    @property
    def coverage(self) -> float:
        return self.n_lines_typed / self.n_lines if self.n_lines else 0.0


class TraceExtractor:
    def __init__(self, backbone: Backbone) -> None:
        self.K = backbone
        self._forms: list[tuple[str, str]] = []
        for nid, node in backbone.nodes.items():
            forms = {node.label.lower()} | {s.lower() for s in SYNONYMS.get(nid, [])}
            for f in forms:
                if len(f) >= 4:
                    self._forms.append((f, nid))
        self._forms.sort(key=lambda x: -len(x[0]))

    def find_concepts(self, text: str) -> list[str]:
        low = " " + re.sub(r"\s+", " ", text.lower()) + " "
        hits: list[tuple[int, str]] = []
        consumed = [False] * len(low)
        seen: set[str] = set()
        for form, nid in self._forms:
            start = 0
            while True:
                i = low.find(form, start)
                if i < 0:
                    break
                if any(consumed[i : i + len(form)]):
                    start = i + 1
                    continue
                before_ok = i == 0 or not low[i - 1].isalnum()
                after = i + len(form)
                after_ok = after >= len(low) or not low[after].isalnum()
                if before_ok and after_ok:
                    if nid not in seen:
                        hits.append((i, nid))
                        seen.add(nid)
                    for j in range(i, after):
                        consumed[j] = True
                start = i + 1
        hits.sort(key=lambda x: x[0])
        return [nid for _pos, nid in hits]

    def find_relation(self, text: str) -> EdgeType | None:
        low = text.lower()
        for cue, et in RELATION_CUES:
            if cue in low:
                return et
        return None

    def extract(
        self,
        raw: str,
        source_text: str,
        labels: list[str],
        style: str = "cot",
    ) -> tuple[Trace, str | None, ExtractionStats]:
        stats = ExtractionStats()
        label = self.extract_label(raw, labels)

        body = _ANSWER_RE.sub("", raw)
        lines = [l.strip() for l in body.splitlines() if l.strip()]
        lines = [l for l in lines if not re.match(r"^(?:step \d|---|\*\*|#)", l, re.I)]
        stats.n_lines = len(lines)
        stats.n_steps_emitted = 0

        steps: list[Step] = []
        evidence_for: dict[str, int] = {}
        src_low = re.sub(r"\s+", " ", source_text.lower())

        for line in lines:
            _n_before = len(steps)
            if style == "medreason":
                m = _MEDREASON_RE.match(line)
                if m:
                    s = self._medreason_step(m, len(steps), line)
                    if s is not None:
                        steps.append(s)
                        stats.n_lines_typed += 1
                        stats.n_edge_hits += 1
                        continue

            concepts = self.find_concepts(line)
            rel = self.find_relation(line)

            if len(concepts) >= 2 and rel is not None:
                steps.append(Step(len(steps), Op.TRAVERSE_EDGE,
                                  {"src": concepts[0], "dst": concepts[1],
                                   "edge_type": rel.value},
                                  claim=line, nl=line))
                stats.n_lines_typed += 1
                stats.n_edge_hits += 1
                continue

            if concepts:
                nid = concepts[0]
                ev_id = evidence_for.get(nid)
                if ev_id is None:
                    span = self._find_supporting_span(line, source_text, src_low)
                    if span is None:
                        span = self._span_for_concept(nid, source_text, src_low)
                    if span is None:
                        span = self._span_by_overlap(line, source_text)
                    if span:
                        steps.append(Step(len(steps), Op.ASSERT_EVIDENCE, {"span": span},
                                          claim=line, nl=line))
                        ev_id = len(steps) - 1
                        evidence_for[nid] = ev_id
                if ev_id is not None:
                    steps.append(Step(len(steps), Op.MAP_TO_CONCEPT,
                                      {"concept": nid, "evidence_step": ev_id},
                                      claim=line, nl=line))
                else:
                    steps.append(Step(len(steps), Op.MAP_TO_CONCEPT,
                                      {"concept": nid, "evidence_step": -1},
                                      claim=line, nl=line))
                stats.n_lines_typed += 1
                stats.n_concept_hits += 1
                continue

            steps.append(Step(len(steps), Op.AGGREGATE,
                              {"inputs": [], "fn": "conjunction", "_unmatched": True},
                              claim=line, nl=line))
            stats.n_unmatched += 1

        deduped: list[Step] = []
        seen_keys: dict[tuple, int] = {}
        alias: dict[int, int] = {}
        for st in steps:
            if st.op is Op.MAP_TO_CONCEPT:
                key = (st.op.value, str(st.args.get("concept")),
                       str(st.args.get("evidence_step")))
            elif st.op is Op.TRAVERSE_EDGE:
                key = (st.op.value, str(st.args.get("src")), str(st.args.get("dst")),
                       str(st.args.get("edge_type")))
            elif st.op is Op.ASSERT_EVIDENCE:
                key = (st.op.value, str(st.args.get("span", "")).strip().lower())
            else:
                key = (st.op.value, id(st))
            if key in seen_keys:
                alias[st.step_id] = seen_keys[key]
                stats.n_duplicates_dropped += 1
                continue
            seen_keys[key] = st.step_id
            deduped.append(st)
        remap = {old.step_id: i for i, old in enumerate(deduped)}
        for st in deduped:
            if st.op is Op.MAP_TO_CONCEPT and "evidence_step" in st.args:
                try:
                    ev = int(st.args["evidence_step"])
                except (TypeError, ValueError):
                    st.args["evidence_step"] = -1
                    continue
                ev = alias.get(ev, ev)
                st.args["evidence_step"] = remap.get(ev, -1)
        steps = deduped
        for i, st in enumerate(steps):
            st.step_id = i

        if label is not None:
            support = [s.step_id for s in steps if s.op in (Op.MAP_TO_CONCEPT,
                                                            Op.TRAVERSE_EDGE)]
            steps.append(Step(len(steps), Op.CONCLUDE,
                              {"label": label, "support": support},
                              claim=f"ANSWER: {label}", nl=f"The answer is {label}."))
        return Trace(steps).renumber(), label, stats

    def _medreason_step(self, m: re.Match, idx: int, line: str) -> Step | None:
        src_c = self.find_concepts(m.group("src"))
        dst_c = self.find_concepts(m.group("dst"))
        rel = self.find_relation(m.group("rel")) or self.find_relation(line)
        if not src_c or not dst_c:
            return None
        return Step(idx, Op.TRAVERSE_EDGE,
                    {"src": src_c[0], "dst": dst_c[0],
                     "edge_type": (rel or EdgeType.CAUSES).value},
                    claim=line, nl=line)

    @staticmethod
    def _find_supporting_span(line: str, source_text: str, src_low: str) -> str | None:
        q = re.findall(r'"([^"]{8,200})"', line) + re.findall(r"'([^']{8,200})'", line)
        for cand in q:
            if re.sub(r"\s+", " ", cand.lower()) in src_low:
                return cand
        words = re.sub(r"[^\w\s']", " ", line).split()
        for width in range(min(12, len(words)), 3, -1):
            for i in range(len(words) - width + 1):
                phrase = " ".join(words[i : i + width])
                if phrase.lower() in src_low:
                    return phrase
        return None

    OVERLAP_MIN_CONTENT_WORDS = 2

    _STOP = frozenset("""a an the and or but if then than that this these those of to in on at
    for with without from by as is are was were be been being have has had do does did i you he
    she it we they my your his her its our their me him them not no very much more most so such
    there here about into over under again further just also can could should would will shall
    may might must reports report participant patient states said says""".split())

    @classmethod
    def _span_by_overlap(cls, line: str, source_text: str) -> str | None:
        lw = {w for w in re.sub(r"[^\w\s']", " ", line.lower()).split()
              if len(w) > 3 and w not in cls._STOP}
        if not lw:
            return None
        best, best_n = None, 0
        for sent in re.split(r"(?<=[.!?])\s+|\n", source_text):
            s = sent.strip()
            if not (8 <= len(s) <= 400):
                continue
            sw = {w for w in re.sub(r"[^\w\s']", " ", s.lower()).split()
                  if len(w) > 3 and w not in cls._STOP}
            n = len(lw & sw)
            if n > best_n:
                best, best_n = s, n
        return best if best_n >= cls.OVERLAP_MIN_CONTENT_WORDS else None

    def _span_for_concept(self, nid: str, source_text: str, src_low: str) -> str | None:
        node = self.K.nodes.get(nid)
        forms = ([node.label.lower()] if node else []) + [
            s.lower() for s in SYNONYMS.get(nid, [])
        ]
        sentences = re.split(r"(?<=[.!?])\s+|\n", source_text)
        for form in sorted(forms, key=len, reverse=True):
            if len(form) < 4:
                continue
            for sent in sentences:
                s = sent.strip()
                if 8 <= len(s) <= 400 and form in s.lower():
                    return s
        return None

    @staticmethod
    def extract_label(raw: str, labels: list[str]) -> str | None:
        m = _ANSWER_RE.findall(raw)
        if m:
            cand = m[-1].strip().strip(".*` ")
            alias = normalise_label(cand, labels)
            if alias:
                return alias
            cand = cand.strip("_").lower()
            for lab in labels:
                if cand == lab.lower():
                    return lab
            for lab in labels:
                if lab.lower() in cand:
                    return lab
        low = raw.lower()
        best, pos = None, -1
        for lab in labels:
            p = low.rfind(lab.lower())
            if p > pos:
                best, pos = lab, p
        return best
