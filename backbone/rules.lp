% Decision rules A of the backbone K (Section III-A): DSM-5 criterion count and
% mandatory-symptom logic, PHQ-8 severity bands and C-SSRS ordinal risk logic (clingo 5.7).

#const min_criterion_a = 5.
#const min_duration_weeks = 2.

criterion_a(sym_depressed_mood).
criterion_a(sym_anhedonia).
criterion_a(sym_appetite_weight).
criterion_a(sym_sleep).
criterion_a(sym_psychomotor).
criterion_a(sym_fatigue).
criterion_a(sym_worthlessness_guilt).
criterion_a(sym_concentration).
criterion_a(sym_death_suicidal).

mandatory(sym_depressed_mood).
mandatory(sym_anhedonia).

slot(sym_sleep, insomnia).            slot(sym_sleep, hypersomnia).
slot(sym_psychomotor, agitation).     slot(sym_psychomotor, retardation).
slot(sym_worthlessness_guilt, worthlessness). slot(sym_worthlessness_guilt, guilt).
slot(sym_concentration, concentration).       slot(sym_concentration, indecisiveness).
slot(sym_death_suicidal, death_thoughts).     slot(sym_death_suicidal, suicidal_ideation).
slot(S, S) :- criterion_a(S), not multi_pole(S).
multi_pole(S) :- slot(S, P), S != P.

satisfied(S) :- criterion_a(S), slot(S, P), present(P).
satisfied(S) :- criterion_a(S), present(S).

symptom_count(N) :- N = #count { S : satisfied(S) }.

criterion_a_count_met :- symptom_count(N), N >= min_criterion_a.
mandatory_symptom_met :- satisfied(S), mandatory(S).
duration_met          :- duration_weeks(W), W >= min_duration_weeks.
impairment_met        :- impairment.
exclusion_present     :- exclusion(_).
exclusion_absent      :- not exclusion_present.

criterion_a_met :- criterion_a_count_met, mandatory_symptom_met, duration_met.

diagnosis(mdd) :- criterion_a_met, impairment_met, exclusion_absent.
diagnosis(depressive_disorder) :- diagnosis(mdd).

blocked(mdd, insufficient_symptom_count) :- not criterion_a_count_met.
blocked(mdd, no_mandatory_symptom)       :- not mandatory_symptom_met.
blocked(mdd, duration_not_met)           :- not duration_met.
blocked(mdd, impairment_not_met)         :- not impairment_met.
blocked(mdd, exclusion(E))               :- exclusion(E).

severity_band(none)      :- phq8_total(T), T >= 0,  T <= 4.
severity_band(mild)      :- phq8_total(T), T >= 5,  T <= 9.
severity_band(moderate)  :- phq8_total(T), T >= 10, T <= 14.
severity_band(modsevere) :- phq8_total(T), T >= 15, T <= 19.
severity_band(severe)    :- phq8_total(T), T >= 20, T <= 24.
:- phq8_total(T), T < 0.
:- phq8_total(T), T > 24.
:- severity_band(B1), severity_band(B2), B1 != B2.

phq8_positive :- phq8_total(T), T >= 10.

forbidden_derivation(a9_from_phq8) :- derived_from_phq8(death_thoughts).
forbidden_derivation(a9_from_phq8) :- derived_from_phq8(suicidal_ideation).
:- forbidden_derivation(a9_from_phq8).

ideation_at_least(1) :- ideation_level(L), L >= 1.
ideation_at_least(2) :- ideation_level(L), L >= 2.
ideation_at_least(3) :- ideation_level(L), L >= 3.
ideation_at_least(4) :- ideation_level(L), L >= 4.
ideation_at_least(5) :- ideation_level(L), L >= 5.
:- ideation_level(L), L < 0.
:- ideation_level(L), L > 5.
:- ideation_level(L1), ideation_level(L2), L1 != L2.

behavior_present :- behavior(_).

risk_at_least(0).
risk_at_least(1) :- ideation_at_least(1).
risk_at_least(1) :- risk_factor(social_isolation).
risk_at_least(2) :- ideation_at_least(3).
risk_at_least(2) :- risk_factor(hopelessness).
risk_at_least(2) :- risk_factor(hx_attempt).
risk_at_least(2) :- risk_factor(substance_use).
risk_at_least(3) :- ideation_at_least(4).
risk_at_least(3) :- behavior_present.
risk_at_least(3) :- ideation_at_least(5), risk_factor(means_access).

risk_score(N) :- N = #max { L : risk_at_least(L) }.
risk_level(none)     :- risk_score(0).
risk_level(low)      :- risk_score(1).
risk_level(moderate) :- risk_score(2).
risk_level(high)     :- risk_score(3).

:- ideation_at_least(4), risk_score(N), N < 3.
:- ideation_at_least(3), risk_score(N), N < 2.
:- behavior_present, risk_score(N), N < 3.

escalate(urgent)   :- risk_level(high).
escalate(same_day) :- risk_level(moderate).
escalate(routine)  :- risk_level(low).

#show diagnosis/1.
#show blocked/2.
#show symptom_count/1.
#show criterion_a_count_met/0.
#show mandatory_symptom_met/0.
#show duration_met/0.
#show impairment_met/0.
#show exclusion_absent/0.
#show severity_band/1.
#show phq8_positive/0.
#show ideation_at_least/1.
#show risk_score/1.
#show risk_level/1.
#show escalate/1.
#show satisfied/1.
