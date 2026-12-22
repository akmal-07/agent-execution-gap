"""One entrypoint for all five conditions, for src/harness.py and src/recall.py."""

if __package__:
    from . import conditions_ab, conditions_cde, irys_store, llm, sqlite_store
else:
    import conditions_ab
    import conditions_cde
    import irys_store
    import llm
    import sqlite_store


def _module(trial):
    return conditions_ab if trial["condition"] in conditions_ab.ADAPTERS else conditions_cde


def execute_trial(trial):
    return _module(trial).execute_trial(trial)


def probe_recall(trial):
    return _module(trial).probe_recall(trial)


# This file only routes, so plugin_sha256 must also cover the code it routes to.
SOURCES = [__file__, *(m.__file__ for m in (conditions_ab, conditions_cde, irys_store,
                                           llm, sqlite_store))]
execute_trial.source_files = probe_recall.source_files = SOURCES
