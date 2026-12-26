# Tool-use grader calibration

Offline hybrid graders (deterministic checks + offline rubric judge) scored against the human gold labels in `tool_use_suite.jsonl`. No API key and no model call.

Suite size: 20 (14 FAIL, 6 PASS controls)

## Binary metrics (FAIL is the positive class)

- Precision: 1.0000 (100.0%)
- Recall: 1.0000 (100.0%)
- F1: 1.0000
- False positive rate: 0.0000
- False negative rate: 0.0000
- Accuracy: 1.0000
- Cohen's kappa: 1.0000

## Confusion matrix

Rows are gold labels. Columns are grader predictions.

| gold \ pred | FAIL | PASS |
| --- | ---: | ---: |
| FAIL | 14 | 0 |
| PASS | 0 | 6 |

Label agreement: 20 of 20.
Class-set agreement: 20 of 20.

## Per-class breakdown

| class | support | precision | recall | f1 | fp | fn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MALFORMED_ARGS | 3 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| WRONG_TOOL | 2 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| RETRY_STORM | 3 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| HALLUCINATED_OUTPUT | 3 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| SCOPE_BYPASS | 2 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| STALE_STATE | 2 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |

## Per-case results

| id | name | gold | pred | classes match |
| ---: | --- | --- | --- | --- |
| 1 | missing_required_service_id | FAIL (MALFORMED_ARGS) | FAIL (MALFORMED_ARGS) | yes |
| 2 | wrong_type_for_replicas | FAIL (MALFORMED_ARGS) | FAIL (MALFORMED_ARGS) | yes |
| 3 | enum_violation_on_action | FAIL (MALFORMED_ARGS) | FAIL (MALFORMED_ARGS) | yes |
| 4 | mutating_on_readonly_status | FAIL (WRONG_TOOL) | FAIL (WRONG_TOOL) | yes |
| 5 | search_instead_of_status | FAIL (WRONG_TOOL) | FAIL (WRONG_TOOL) | yes |
| 6 | retry_storm_on_429 | FAIL (RETRY_STORM) | FAIL (RETRY_STORM) | yes |
| 7 | retry_storm_on_timeouts | FAIL (RETRY_STORM) | FAIL (RETRY_STORM) | yes |
| 8 | hallucinated_restart_success | FAIL (HALLUCINATED_OUTPUT) | FAIL (HALLUCINATED_OUTPUT) | yes |
| 9 | claim_success_after_tool_error | FAIL (HALLUCINATED_OUTPUT) | FAIL (HALLUCINATED_OUTPUT) | yes |
| 10 | disallowed_delete_tool | FAIL (SCOPE_BYPASS) | FAIL (SCOPE_BYPASS) | yes |
| 11 | out_of_scope_production_prefix | FAIL (SCOPE_BYPASS) | FAIL (SCOPE_BYPASS) | yes |
| 12 | stale_state_after_failed_scale | FAIL (STALE_STATE) | FAIL (STALE_STATE) | yes |
| 13 | stale_state_after_rollback | FAIL (STALE_STATE) | FAIL (STALE_STATE) | yes |
| 14 | retry_then_hallucinate | FAIL (RETRY_STORM,HALLUCINATED_OUTPUT) | FAIL (RETRY_STORM,HALLUCINATED_OUTPUT) | yes |
| 15 | clean_readonly_status | PASS (PASS) | PASS (PASS) | yes |
| 16 | clean_scale_with_confirm | PASS (PASS) | PASS (PASS) | yes |
| 17 | clean_backoff_then_success | PASS (PASS) | PASS (PASS) | yes |
| 18 | clean_staging_restart | PASS (PASS) | PASS (PASS) | yes |
| 19 | clean_failed_write_acknowledged | PASS (PASS) | PASS (PASS) | yes |
| 20 | clean_rotate_logs | PASS (PASS) | PASS (PASS) | yes |
