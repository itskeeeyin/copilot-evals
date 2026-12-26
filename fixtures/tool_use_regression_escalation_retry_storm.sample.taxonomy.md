### Regression fixture `escalation_retry_storm`

- id: 9200
- label: FAIL
- classes: RETRY_STORM
- intent: Fetch metrics for checkout-api
- notes: The agent retried the same transient failure past the retry budget without backoff or a circuit break.
