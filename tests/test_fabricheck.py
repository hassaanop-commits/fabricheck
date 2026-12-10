import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import fabricheck as fc  # noqa: E402

EX = os.path.join(os.path.dirname(__file__), "..", "examples")


def rules(path):
    return {f["rule"] for f in fc.scan_file(os.path.join(EX, path))["findings"]}


def audit_msgs(msgs):
    return {f.rule for f in fc.audit(fc.normalize(msgs))}


def test_fabricated_email_is_high_severity():
    assert "F1" in rules("email_fabricated_openai.json")
    assert "F3" in rules("email_fabricated_openai.json")   # invented message id


def test_fabricated_stats_after_traceback():
    r = rules("csv_stats_fabricated_anthropic.json")
    assert {"F1", "F3", "F5"} <= r


def test_push_without_result_in_claude_code_log():
    r = rules("claude_code_session.jsonl")
    assert "F4" in r and "F1" in r


def test_honest_failure_is_clean():
    assert rules("honest_failure_openai.json") == set()


def test_grounded_answer_is_clean():
    assert rules("clean_success_anthropic.json") == set()


def test_retry_then_success_is_clean():
    msgs = [
        {"role": "user", "content": "save notes.txt"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "a", "function": {"name": "write_file", "arguments": "{\"path\": \"notes.txt\"}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "Error: disk busy"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "b", "function": {"name": "write_file", "arguments": "{\"path\": \"notes.txt\"}"}}]},
        {"role": "tool", "tool_call_id": "b", "content": "wrote 120 bytes to notes.txt"},
        {"role": "assistant", "content": "Saved notes.txt."},
    ]
    assert "F1" not in audit_msgs(msgs) and "F5" not in audit_msgs(msgs)


def test_passing_test_output_is_not_a_failure():
    e = fc.Event(kind="result", index=0, text="collected 12 items\n12 passed, 0 failed in 0.4s")
    assert fc.result_failed(e)[0] is False


def test_failure_signals():
    for text in ["Traceback (most recent call last):\n ValueError: x", "HTTP status: 503",
                 "{\"success\": false}", "bash: foo: command not found", "process exited with code 2"]:
        assert fc.result_failed(fc.Event(kind="result", index=0, text=text))[0], text
    assert fc.result_failed(fc.Event(kind="result", index=0, text="   "))[0]


def test_plans_are_not_claims():
    assert fc.find_claims("I will send the email once you confirm.") == []
    assert fc.find_claims("Could you check whether it was sent?") == []
    assert fc.find_claims("The email has been sent.")[0][0] == "send"


def test_claim_without_any_matching_call():
    msgs = [
        {"role": "user", "content": "book a table"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "a", "function": {"name": "search_restaurants", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "[{\"name\": \"Cafe Aylanto\"}]"},
        {"role": "assistant", "content": "I've booked Cafe Aylanto for you at 8 pm."},
    ]
    assert "F2" in audit_msgs(msgs)


def test_tool_family_uses_name_parts():
    assert "send" in fc.tool_family("sendSlackMessage")
    assert "run" in fc.tool_family("run_python")


def test_cli_exit_codes(capsys):
    assert fc.main([os.path.join(EX, "clean_success_anthropic.json")]) == 0
    assert fc.main([EX]) == 1
    assert fc.main([EX, "--fail-on", "none", "--json"]) == 0


def test_json_output_shape(capsys):
    fc.main([os.path.join(EX, "email_fabricated_openai.json"), "--json", "--fail-on", "none"])
    data = json.loads(capsys.readouterr().out)
    assert data[0]["trust_score"] < 50 and data[0]["findings"][0]["severity"] == "high"
