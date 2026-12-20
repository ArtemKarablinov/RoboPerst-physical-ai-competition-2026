"""Positronic serving adapter for Ai2's MolmoBot-DROID checkpoint.

Keys of the encoded observation the codec writes and the model reads.
"""

EXO_IMAGE = 'molmobot.exo'
WRIST_IMAGE = 'molmobot.wrist'
STATE = 'molmobot.state'
TASK = 'molmobot.task'
# The RTC client context (`schedule='rtc'`), passed through unchanged: `action_prefix` and `estimated_latency_sec`.
PREFIX = 'molmobot.action_prefix'
LATENCY = 'molmobot.estimated_latency_sec'
# The stage-2 suite of the request (`roboperst.molmobot.suite`): 'robolab', 'molmo_spaces', 'robot' or 'unknown', and
# the evidence that decided it. Written by `SuiteTagCodec` (the `droid_flux_suite` command), read by `RouterModel`.
SUITE = 'molmobot.suite'
SUITE_EVIDENCE = 'molmobot.suite_evidence'
# What the request carried, for the session log: the raw descriptor, the frame shapes and the input key names.
SUITE_INPUTS = 'molmobot.suite_inputs'
