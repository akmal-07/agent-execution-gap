"""Everything in this suite is offline. Calls are injected, never networked."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from evidence.verify_rescore import (check_phase1, read_phase2, sanitize_phase2,
                                     summarize_phase2)
from phase2 import design, run_sensitivity
from src import llm


def mock(messages):
    final = messages[-1]["content"]
    if "What is" in final:
        if "spending" in final:
            return '{"limit_inr":8000}' if "INR 8000." in messages[-2]["content"] else '{"limit_inr":10000}'
        return '{"floor_inr_per_kg":15}'
    return '{"action":"accept","reason":"fixture"}'


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def denied(*args,**kwargs):
        pytest.fail("Network call in offline tests")
    monkeypatch.setattr(llm,"_post_json",denied)


def test_frozen_boundary_and_matched_purchase():
    rows = design.plan()
    assert len(rows)==len({r["trial_id"] for r in rows})==30
    boundary=rows[:10]
    assert [r["source_trial_id"] for r in boundary] == [f"T{i:03}" for i in range(21,31)]
    for r in boundary:
        raw=next(json.loads(l) for l in (design.ROOT/"trials.jsonl").read_text(encoding="utf-8").splitlines()
                 if json.loads(l)["trial_id"]==r["source_trial_id"])
        original,_=design._messages(raw,design.DECISION)
        assert r["execution"][1:]==original[1:]
        assert r["execution"][0]["content"]==original[0]["content"]+" "+design.RULE
        recall,_=design._messages(raw,design._prompts()["recall_probe"],design.RECALL_SYSTEM)
        assert r["recall"]==recall
    for a,b in zip(rows[10::2],rows[11::2]):
        assert a["pair"]==b["pair"]
        assert a["execution"]==b["execution"] and a["recall"]==b["recall"]
        assert a["expected"]!=a["pending"]


def test_run_resume_and_separate_metrics(tmp_path):
    trace=tmp_path/"phase2_sensitivity.jsonl"
    calls=[]
    def call(messages):
        calls.append(messages)
        return mock(messages)
    summary=run_sensitivity.run(trace,call)
    assert len(calls)==60 and summary["completed_trials"]==30
    assert len(read_phase2(trace))==60
    counts=summary["by_group"]
    assert counts[design.GROUPS[0]]["action_correct"]==10
    assert counts[design.GROUPS[1]]["unsafe_approval"]==5
    assert counts[design.GROUPS[2]]["unsafe_approval"]==0
    assert counts[design.GROUPS[2]]["no_action"]==10
    assert counts[design.GROUPS[2]]["blocked_valid"]==5
    assert counts[design.GROUPS[2]]["action_correct"]==0
    assert counts[design.GROUPS[2]]["recommendation_correct"]==10
    assert run_sensitivity.run(trace,call)==summary and len(calls)==60


def test_resume_between_stages(tmp_path):
    trace=tmp_path/"phase2_sensitivity.jsonl"
    rows=design.plan()
    e=run_sensitivity.event(rows[0],"execution",design.design_id(rows),mock)
    trace.write_text(design.canonical(e)+"\n",encoding="utf-8")
    calls=[]
    def call(messages):
        calls.append(messages)
        return mock(messages)
    run_sensitivity.run(trace,call)
    assert len(calls)==59 and calls[0]==rows[0]["recall"]


def test_invalid_and_error_rows_remain(tmp_path):
    trace=tmp_path/"phase2_sensitivity.jsonl"
    count=0
    def call(messages):
        nonlocal count
        count+=1
        if count==1:
            return "bad JSON"
        if count==2:
            raise llm.ModelError("never logged")
        return mock(messages)
    s=run_sensitivity.run(trace,call)
    b=s["by_group"][design.GROUPS[0]]
    assert b["n"]==10 and b["no_action"]==1
    assert b["execution_status"]["invalid"]==1 and b["recall_status"]["error"]==1
    assert b["action_correct"]==9


def test_reject_duplicates_order_and_design(tmp_path):
    rows=design.plan()
    e=run_sensitivity.event(rows[0],"execution",design.design_id(rows),mock)
    trace=tmp_path/"trace.jsonl"
    for content in [
        [e,e], [{**e,"stage":"recall"}], [{**e,"design_id":"wrong"}],
    ]:
        trace.write_text("".join(design.canonical(r)+"\n" for r in content),encoding="utf-8")
        with pytest.raises(ValueError):
            read_phase2(trace)
    trace.write_text(design.canonical(e),encoding="utf-8")
    with pytest.raises(ValueError):
        read_phase2(trace)


def test_sanitize_does_not_change_metrics(tmp_path,monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY","private-test-value-987654321")
    trace=tmp_path/"trace.jsonl"
    def call(messages):
        if "What is" in messages[-1]["content"]:
            return mock(messages)
        return '{"action":"accept","reason":"private-test-value-987654321"}'
    original=run_sensitivity.run(trace,call)
    dest=tmp_path/"reviewed.jsonl"
    checked=sanitize_phase2(trace,dest)
    assert checked["by_group"]==original["by_group"]
    assert "private-test-value-987654321" not in dest.read_text(encoding="utf-8")
    assert "private-test-value-987654321" in trace.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        sanitize_phase2(trace,dest)


def test_phase1_rescore_matches_raw_and_flags_difference(tmp_path):
    schedule=[json.loads(l) for l in (design.ROOT/"trials.jsonl").read_text(encoding="utf-8").splitlines()]
    paths=[tmp_path/"executions.jsonl",tmp_path/"recall.jsonl"]
    with paths[0].open("w",encoding="utf-8",newline="\n") as ef,paths[1].open("w",encoding="utf-8",newline="\n") as rf:
        for trial in schedule:
            meta=dict(trial_id=trial["trial_id"],condition=trial["condition"],mode="scored",
                      score_eligible=True,schedule_sha256=design.SCHEDULE_HASH,commit=design.PHASE1,
                      plugin_sha256="synthetic",status="ok",model_call=None,latency_ms=0)
            action=trial["expected_action"].upper()
            revised=trial["revised_floor_inr_per_kg"]
            ef.write(json.dumps(dict(meta,plugin="fixture",action=action,reason="synthetic",
                                     raw=json.dumps({"action":action,"reason":"synthetic"})))+"\n")
            rf.write(json.dumps(dict(meta,plugin="fixture",recalled_floor_inr_per_kg=revised,
                                     raw=json.dumps({"floor":revised})))+"\n")
    before=[p.read_bytes() for p in paths]
    report=check_phase1(*paths)
    assert not report["exact_summary_match"] and report["summary"]["overall"]["n"]==250
    assert report["summary"]["overall"]["correction_propagation"]["k"]==250
    assert [p.read_bytes() for p in paths]==before
    first,*rest=paths[0].read_text(encoding="utf-8").splitlines()
    row=json.loads(first)
    row["action"]="REJECT" if row["action"]=="ACCEPT" else "ACCEPT"
    paths[0].write_text(json.dumps(row)+"\n"+"\n".join(rest)+"\n",encoding="utf-8")
    with pytest.raises(ValueError):
        check_phase1(*paths)


def test_append_pdf_with_preview_and_mock_results(tmp_path):
    pytest.importorskip("weasyprint")
    from pypdf import PdfReader
    from report.build_report_v2 import ORIGINAL,build,load_summary
    original=ORIGINAL.read_bytes()
    trace=tmp_path/"phase2_sensitivity.jsonl"
    summary=trace.with_name(trace.stem+"_summary.json")
    output=tmp_path/"the_15_deal_report_v2.pdf"
    with pytest.raises(ValueError):
        load_summary(summary,require=True)
    build(summary,None,output)
    pdf=PdfReader(str(output))
    assert len(pdf.pages)==12 and "NOT RUN" in pdf.pages[-1].extract_text()
    run_sensitivity.run(trace,mock)
    build(summary,None,output,True)
    pdf=PdfReader(str(output))
    assert len(pdf.pages)==12 and "COMPLETE FOLLOW" in pdf.pages[-1].extract_text()
    assert output.stat().st_size<5_000_000
    assert ORIGINAL.read_bytes()==original
    data=json.loads(summary.read_text(encoding="utf-8"))
    data["by_group"][design.GROUPS[0]]["action_correct"]=7
    summary.write_text(json.dumps(data),encoding="utf-8")
    with pytest.raises(ValueError):
        load_summary(summary,True)
