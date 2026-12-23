"""The `waiting-human-review` merge hold in .github/workflows/waiting-human-review.yml (#235).

The step's github-script body is lifted out of the workflow verbatim and run under node against
stand-ins for `github` and `context`, so these tests exercise the check that actually runs in CI
rather than a copy of its rule.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

_root = next(p for p in Path(__file__).resolve().parents if (p / ".github" / "workflows").is_dir())
_workflow = yaml.safe_load(
    (_root / ".github" / "workflows" / "waiting-human-review.yml").read_text(encoding="utf-8")
)
CHECK_NAME = LABEL = "waiting-human-review"
OWNER, PR_NUMBER = "Osasuwu", 7

# The event payload carries only the PR's number: a check that read anything else from it would
# crash here, which pins that it reads the re-fetched PR.
_HARNESS = """\
const fixture = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const context = {
  repo: { owner: '%(owner)s', repo: 'r' },
  payload: fixture.payload,
  serverUrl: 'https://github.com', runId: 1,
};
const statuses = [], asked = [];
const listReviews = 'reviews', listEvents = 'events';
const github = {
  rest: {
    pulls: {
      get: async (args) => { asked.push(args.pull_number); return { data: fixture.pr }; },
      listReviews,
    },
    issues: { listEvents },
    repos: { createCommitStatus: async (args) => { statuses.push(args); } },
  },
  paginate: async (list) => {
    if (fixture[list] === null) throw new Error('502');
    return fixture[list];
  },
};
console.log = () => {};
(async () => {
%(script)s
})().then(() => null, (err) => err.message).then(
  (threw) => process.stdout.write(JSON.stringify({ statuses, threw, asked })),
);
"""


def _script() -> str:
    steps = _workflow["jobs"]["hold"]["steps"]
    return next(s["with"]["script"] for s in steps if "github-script" in s.get("uses", ""))


def _run(
    tmp_path,
    *,
    reviews=(),
    events=(),
    requested=(),
    teams=(),
    labels=(),
    base="main",
    payload=None,
):
    node = shutil.which("node")
    if node is None:
        if os.environ.get("CI"):
            pytest.fail("node is required to run the waiting-human-review script in CI")
        pytest.skip("node not available locally")
    harness = tmp_path / "harness.js"
    values = {"owner": OWNER, "script": _script()}
    harness.write_text(_HARNESS % values, encoding="utf-8")
    fixture = {
        "payload": payload or {"pull_request": {"number": PR_NUMBER}},
        "pr": {
            "head": {"sha": "head"},
            "base": {"ref": base, "repo": {"default_branch": "main"}},
            "labels": [{"name": n} for n in labels],
            "requested_reviewers": [{"login": n} for n in requested],
            "requested_teams": [{"slug": n} for n in teams],
        },
        "reviews": reviews if reviews is None else list(reviews),
        "events": list(events),
    }
    result = subprocess.run(
        [node, str(harness)],
        input=json.dumps(fixture),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _state(tmp_path, **pr) -> str:
    out = _run(tmp_path, **pr)
    assert out["threw"] is None
    [status] = out["statuses"]
    assert (status["context"], status["sha"]) == (CHECK_NAME, "head")
    return status["state"]


def _review(state, commit="head", login=OWNER):
    return {
        "state": state,
        "commit_id": commit,
        "user": {"login": login},
        "submitted_at": "2026-12-22T10:00:00Z",
    }


def _event(name, login=OWNER):
    return {"event": name, "requested_reviewer": {"login": login}}


ASKED = _event("review_requested")


def test_a_pr_nobody_was_asked_to_review_passes(tmp_path):
    assert _state(tmp_path, labels=["priority:low"]) == "success"


def test_the_owners_approval_of_the_head_releases_a_pr_he_was_asked_to_review(tmp_path):
    assert _state(tmp_path, events=[ASKED], reviews=[_review("APPROVED")]) == "success"
    later_comment = [_review("APPROVED"), _review("COMMENTED")]
    assert _state(tmp_path, events=[ASKED], reviews=later_comment) == "success"


@pytest.mark.parametrize(
    "reviews",
    [
        [],
        [_review("COMMENTED")],
        [_review("APPROVED", commit="older")],
        [_review("APPROVED"), _review("CHANGES_REQUESTED")],
        [_review("DISMISSED")],
        [_review("APPROVED", login="osasuwu-bot")],
    ],
)
def test_nothing_else_releases_it(tmp_path, reviews):
    # GitHub clears the pending request on any review: the PR no longer lists the owner here.
    assert _state(tmp_path, events=[ASKED], reviews=reviews) == "failure"


def test_a_pending_request_holds_before_the_history_shows_it(tmp_path):
    assert _state(tmp_path, requested=["osasuwu"]) == "failure"


def test_a_request_taken_back_holds_nothing(tmp_path):
    taken_back = [ASKED, _event("review_request_removed")]
    assert _state(tmp_path, events=taken_back) == "success"


@pytest.mark.parametrize(
    ("moved", "state"), [("2026-12-22T11:00:00Z", "failure"), ("2026-12-22T09:00:00Z", "success")]
)
def test_an_approval_given_against_another_base_does_not_count(tmp_path, moved, state):
    events = [ASKED, {"event": "base_ref_changed", "created_at": moved}]
    assert _state(tmp_path, events=events, reviews=[_review("APPROVED")]) == state


def test_the_label_holds_even_an_approved_pr(tmp_path):
    approved = {"events": [ASKED], "reviews": [_review("APPROVED")]}
    assert _state(tmp_path, labels=[LABEL], **approved) == "failure"


@pytest.mark.parametrize("who", [{"requested": ["alice"]}, {"teams": ["core"]}])
def test_a_pending_request_to_someone_else_holds_the_pr(tmp_path, who):
    assert _state(tmp_path, **who) == "failure"


def test_a_failed_read_overwrites_an_earlier_verdict_and_fails_the_job(tmp_path):
    out = _run(tmp_path, reviews=None)
    assert [s["state"] for s in out["statuses"]] == ["error"]
    assert out["threw"] == "502"


def test_a_pr_into_another_branch_gets_no_verdict(tmp_path):
    out = _run(tmp_path, base="claude/parent")
    assert (out["statuses"], out["threw"]) == ([], None)


def test_a_run_by_hand_gives_the_verdict_of_the_pr_it_names(tmp_path):
    out = _run(tmp_path, payload={"inputs": {"pr_number": "12"}})
    assert out["asked"] == [12]
    assert [s["state"] for s in out["statuses"]] == ["success"]


def test_everything_the_verdict_reads_starts_the_workflow_again():
    triggers = _workflow["on"] if "on" in _workflow else _workflow[True]  # YAML 1.1: `on` -> True
    # GitHub blocks `pull_request_target` in a public repo: the run dies with no job and no status.
    assert "pull_request_target" not in triggers
    pr_types = set(triggers["pull_request"]["types"])
    assert {"labeled", "unlabeled", "review_requested", "review_request_removed"} <= pr_types
    assert {"opened", "synchronize", "edited"} <= pr_types
    assert {"submitted", "dismissed"} <= set(triggers["pull_request_review"]["types"])


def test_no_job_is_named_like_the_status():
    # A check run of the same name would be a second verdict, and GitHub counts both.
    assert all(CHECK_NAME not in (id, job.get("name")) for id, job in _workflow["jobs"].items())
