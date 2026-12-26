"""The `messages.live_context` kinds, one package each.

A kind package is self-contained: it imports the contract, the shared turn
layer and its own modules, and no other kind.  `slife2.libs.live_context.registry`
is the only shared module that names a kind package, and it imports lazily.
"""
