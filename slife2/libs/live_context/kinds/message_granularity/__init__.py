"""The `message_granularity` live-context kind (skeleton; not yet registered).

The same keep -> recall -> screen logic as `dual_granularity`, with the message
as the selection unit: the decision model is one-shot over an in-memory
document of message rows (paged at turn boundaries) and answers a keep-list.
"""
