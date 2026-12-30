# Phase 2 — post-hoc sensitivity and mitigation

The original report, scored summary, source, schedule, protocol and tests stay
unchanged. The follow-up is descriptive, not preregistered as part of Phase 1.
It does not revise the original 250 observations or recompute their metrics.

## Run from the root

Windows PowerShell, Python 3.11 in a virtual environment:

    python -m pip install . -r report/requirements.txt
    $secret = Read-Host "Gemini API key" -AsSecureString
    $env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", $secret).Password
    python -m phase2.run_sensitivity
    Remove-Item Env:GEMINI_API_KEY
    python -m evidence.verify_rescore --phase2 evidence/phase2_sensitivity.jsonl --sanitize-to evidence/local/reviewed
    python -m report.build_report_v2 --require-evidence

The PDF backend needs WeasyPrint's native dependencies; the existing report README
documents the Linux/WSL setup. If Windows lacks them, build the PDF inside WSL or
Linux with the same repo and generated evidence files. Both default raw evidence
and PDF are gitignored. Manually review before publishing any sanitized exports.

The runner uses the fixed Gemini endpoint, gemini-3.5-flash-lite, temperature 0,
and the existing transport's bounded retry logic. No embeddings or API calls are
made in tests or PDF generation. 30 trials, two calls each (60 responses plus
transport retries). Rate limiting defaults to 4 seconds; set OPENAI_MIN_INTERVAL_S
higher if necessary. A single writer records one line after every execution or
recall call, including errors. Resume by running the same command. An interrupted
in-flight request may need to run again; a written stage is never retried.
Keep the original trace if a fresh experiment is needed. Do not delete failed rows;
use a separately named JSONL under evidence/local/ and disclose the new run.
A terminated partial line requires preserving the original and manually recovering
the checkpoint; the verifier will refuse it. Do not run two processes against the
same file.

## Design and scoring

- **10 equality cases:** original A exact_boundary schedule and recall prompt
  reused verbatim. Add the explicit inclusive comparison to the execution system
  prompt and map APPROVE to the frozen ACCEPT JSON schema. No other prompt change.
- **20 purchase cases:** 10 matched case pairs (five tighten, five relax). Each arm
  gets its own model calls with identical prompts and an independent post-execution
  recall probe. Model proposals and post-guard outcomes are separate. No outcome is
  inferred from correct recall. All 10 guard scenarios change the version;
  even a correct recommendation does not re-authorize an old pending record.
  The guard's deterministic fail-closed check is evaluated in a simulated workflow.
  There is no actual purchase dispatch or new Irys-vs-SQLite evidence.

The summary includes proposal and final action accuracy, recall, explicit unsafe
approvals, false rejects, no action, blocked valid cases, review and correct
recommendations. All rates use ten scheduled cases per arm. Missing, invalid,
and error stages remain in the denominator. Report small-sample counts without
inferential claims. The 4/10 baseline is historical; provider drift and lack of a
contemporaneous no-rule baseline preclude a causal effect estimate.

## Phase 1 evidence (optional)

Copy the original private logs to evidence/local/ (never commit them as-is).
Exact names below are examples; use the actual execution and recall paths.

    python -m evidence.verify_rescore --phase1-executions evidence/local/executions.jsonl --phase1-recall evidence/local/recall.jsonl --sanitize-to evidence/local/phase1-reviewed

The checker reuses the frozen parser and analyzer and compares all sections of the
recomputed summary against the committed scored summary. A nonzero exit means
missing evidence or mismatch. It does not prove that a provider originally produced
the logs. Sanitization removes common token patterns and configured credentials,
refuses score-changing redaction and preserves the original. It cannot guarantee
privacy; manually inspect text and metadata before release. See
[evidence spotlight template](../evidence/SPOTLIGHT_TRACES.md) and
[practitioner template](../evidence/PRACTITIONER_FEEDBACK.md).

## Build the addendum

    python -m report.build_report_v2
    python -m report.build_report_v2 --require-evidence

The first command can produce a clearly marked preview without Phase 2 observations.
The second requires the matching raw trace and all 60 recorded stages and validates
the summary before rendering. Add consented real developer feedback in
evidence/local/feedback.txt (up to 400 characters). The builder includes it only
if supplied. No feedback is invented. Inspect the 12 pages and 5 MB size limit
before resubmission. The original 10-page PDF remains byte-identical in the repo.

## Offline checks

    python -m pytest phase2/tests/ -q

GitHub Actions runs the original 158 tests, checks unchanged artifacts, executes the
follow-up fixture tests, validates raw-rescore behavior and builds the 12-page preview.
The test fixtures are synthetic and never enter the research evidence.
