"""Validation only: BLiMP accuracy per phenomenon (and Zorro overall) of an externally scored model,
from its paradigm_accuracy.json. Items are a 200-per-paradigm subsample of BLiMP, so numbers are
approximate (paradigm-mean per phenomenon). No baseline-vs-structured comparison is made here."""
import json, sys
from pathlib import Path
PH = {
 "Anaphor Agreement": ["anaphor_gender_agreement", "anaphor_number_agreement"],
 "Argument Structure": ["animate_subject_passive", "animate_subject_trans", "causative", "drop_argument", "inchoative", "intransitive", "passive_1", "passive_2", "transitive"],
 "Binding": [f"principle_A_{x}" for x in ["c_command", "case_1", "case_2", "domain_1", "domain_2", "domain_3", "reconstruction"]],
 "Control Raising": ["existential_there_object_raising", "existential_there_subject_raising", "expletive_it_object_raising", "tough_vs_raising_1", "tough_vs_raising_2"],
 "Determiner Noun Agreement": ["determiner_noun_agreement_1", "determiner_noun_agreement_2", "determiner_noun_agreement_irregular_1", "determiner_noun_agreement_irregular_2", "determiner_noun_agreement_with_adj_2", "determiner_noun_agreement_with_adj_irregular_1", "determiner_noun_agreement_with_adj_irregular_2", "determiner_noun_agreement_with_adjective_1"],
 "Ellipsis": ["ellipsis_n_bar_1", "ellipsis_n_bar_2"],
 "Filler Gap": ["wh_questions_object_gap", "wh_questions_subject_gap", "wh_questions_subject_gap_long_distance", "wh_vs_that_no_gap", "wh_vs_that_no_gap_long_distance", "wh_vs_that_with_gap", "wh_vs_that_with_gap_long_distance"],
 "Irregular Forms": ["irregular_past_participle_adjectives", "irregular_past_participle_verbs"],
 "Island Effects": ["adjunct_island", "complex_NP_island", "coordinate_structure_constraint_complex_left_branch", "coordinate_structure_constraint_object_extraction", "left_branch_island_echo_question", "left_branch_island_simple_question", "sentential_subject_island", "wh_island"],
 "NPI Licensing": ["matrix_question_npi_licensor_present", "npi_present_1", "npi_present_2", "only_npi_licensor_present", "only_npi_scope", "sentential_negation_npi_licensor_present", "sentential_negation_npi_scope"],
 "Quantifiers": ["existential_there_quantifiers_1", "existential_there_quantifiers_2", "superlative_quantifiers_1", "superlative_quantifiers_2"],
 "Subject Verb Agreement": ["distractor_agreement_relational_noun", "distractor_agreement_relative_clause", "irregular_plural_subject_verb_agreement_1", "irregular_plural_subject_verb_agreement_2", "regular_plural_subject_verb_agreement_1", "regular_plural_subject_verb_agreement_2"],
}
for d in sys.argv[1:]:
    acc = json.load(open(Path(d) / "paradigm_accuracy.json"))
    out = {}
    for k, ps in PH.items():
        v = [acc[f"blimp/{p}"]["accuracy"] for p in ps]
        out[k] = 100 * sum(v) / len(v)
    z = [v["accuracy"] for k, v in acc.items() if k.startswith("zorro/")]
    print(Path(d).name, "BLiMP 12-phenomenon mean %.2f" % (sum(out.values()) / 12), "Zorro paradigm mean %.2f" % (100 * sum(z) / len(z)))
    print("  " + "; ".join(f"{k} {v:.1f}" for k, v in out.items()))
