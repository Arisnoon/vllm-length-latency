"""lenlat: harness and analysis for the vLLM length-latency replay experiment.

Modules in pipeline order (see README.md in this directory for the data flow):

    util         hashing, canonical JSON, timestamped logging, GPU / host snapshots
    config       load configs/study.yaml, protocol hash (config_hash), in-place value edits
    data         LongBench-E examples, official prompt template, JSON-lines I/O
    evaluator    answer scoring: vendored LongBench QA-F1 and normalized exact match
    traces       the three arm traces of a matched block and the invariants they must satisfy
    plan         deterministic, counterbalanced execution order of the run matrix
    server       start / stop the vLLM server process, queue state, startup-log parsing
    sse          server-sent-event parsing and first-token detection
    client       open-loop asynchronous replay client (monotonic clock, no retries)
    telemetry    side-car sampler of vLLM /metrics and NVML, and its reader
    runner       one timed run: warm-up, telemetry, replay, drain, scoring, protocol checks
    calibration  calibration measurements and the mechanical rules of protocol.md section 6
    recovery     deadline-miss percentiles, the recovery-time rule, baseline length model
    analysis     per-run summaries, paired effects, two-stage block bootstrap (predeclared)
    report       result tables from the run logs (predeclared)
    plotstyle    shared figure style: colours, markers, log axes, captions
    figures      figures from the run logs and result tables (predeclared)
    posthoc      POST HOC diagnostics, chosen after the results were seen
"""
