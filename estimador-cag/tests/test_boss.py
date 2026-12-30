"""Qué decide el boss y cómo se comporta el bucle. Sin modelo: el actor y el crítico son
funciones del test, porque el bucle los recibe como argumentos."""

import pytest

from app import boss
from app.schemas.review import Audit, Issue
from app.services.budget import BudgetExceededError
from app.services.llm_service import Progress, Reviewing
from app.services.llm_wrapper import LLMServiceError
from app.services.review import reviewed
from tests.conftest import DRAFT


def audit(**changed) -> Audit:
    """El cotejo de una estimación sin defectos; un test nombra solo lo que cambia."""
    phases = [
        {"phase": n, "answers_to": "delivery", "usual_hours_min": 20, "usual_hours_max": 120}
        for n in range(len(DRAFT["phases"]))
    ]
    asked = [{"asked": "reservar pista", "covered_by": "Pantallas de reserva"}]
    return Audit(**{"ruled_out": [], "requirements": asked, "phases": phases, **changed})


def lacking(*asked: str) -> Audit:
    """Un cotejo en el que falta lo que se indique, entre otras muchas cosas que sí están."""
    found = [{"asked": f"cosa {n}", "covered_by": "sí"} for n in range(6)]
    return audit(requirements=[*found, *({"asked": text, "covered_by": " "} for text in asked)])


def issues(*severities: str) -> list[Issue]:
    return [
        Issue(category="missing_work", severity=severity, field="phases", problem=f"Falta {n}.")
        for n, severity in enumerate(severities)
    ]


# --- los defectos --------------------------------------------------------------------


def test_an_estimation_that_matches_has_no_defects(draft):
    assert boss.issues_in(audit(), draft()) == []


def test_what_no_phase_covers_is_missing(draft):
    (issue,) = boss.issues_in(lacking("panel web"), draft())

    assert (issue.category, issue.severity) == ("missing_work", "major") and '"panel web"' in issue.problem


def test_when_most_is_missing_it_is_another_project(draft):
    asked = [{"asked": "un blog", "covered_by": ""}, {"asked": "una tienda", "covered_by": ""}]

    assert {i.severity for i in boss.issues_in(audit(requirements=asked), draft())} == {"critical"}


def check(**fields) -> Audit:
    """Un cotejo con una sola fase comprobada: la segunda, que tiene 110 horas."""
    return audit(phases=[
        {"phase": 1, "answers_to": "la app", "usual_hours_min": 80, "usual_hours_max": 120, **fields}
    ])  # fmt: skip


def test_a_phase_nobody_asked_for_is_a_defect(draft):
    (issue,) = boss.issues_in(check(answers_to="", usual_hours_min=0, usual_hours_max=0), draft())

    assert (issue.category, issue.field) == ("unrequested_work", "phases[1]")


@pytest.mark.parametrize(
    ("low", "high", "wrong"),
    [(80, 120, False), (55, 60, False), (30, 54, True), (220, 300, False), (221, 300, True), (300, 221, True)],
)
def test_the_hours_are_wrong_below_half_or_above_double(draft, low, high, wrong):
    found = boss.issues_in(check(usual_hours_min=low, usual_hours_max=high), draft())

    assert [issue.category for issue in found] == ["unrealistic_hours"] * wrong


def test_a_phase_that_does_not_exist_is_ignored(draft):
    assert boss.issues_in(check(phase=9, answers_to=""), draft()) == []


@pytest.mark.parametrize(("hours", "wrong"), [(300, False), (400, True)])
def test_one_phase_with_almost_all_the_hours_is_a_defect(draft, hours, wrong):
    """Las otras tres suman 140: 300 es el 68 % y 400, el 74 %. No hace falta el crítico."""
    phases = [{**p, "hours": hours} if n == 1 else p for n, p in enumerate(DRAFT["phases"])]

    found = boss.issues_in(audit(phases=[]), draft(phases=phases))

    assert [issue.category for issue in found] == ["phase_imbalance"] * wrong


# --- las decisiones ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("found", "left", "decision"),
    [
        (issues(), 2, "accept"),
        (issues("minor", "minor"), 2, "accept"),
        (issues("major"), 2, "iterate"),
        (issues("critical"), 1, "iterate"),
        (issues("major"), 0, "synthesize"),
        (None, 2, "unreviewed"),
    ],
)
def test_the_decision_depends_on_the_severity_and_the_rounds_left(found, left, decision):
    assert boss.decide(found, left) == decision


@pytest.mark.parametrize(
    ("rounds", "place"),
    [
        ([issues("major", "major"), issues("major")], 1),
        ([issues("major"), issues("critical")], 0),  # al corregir trajo algo peor
        ([issues("major"), issues("major")], 1),  # a igualdad, el último
        ([issues("major", "minor"), issues("major"), issues("major", "major")], 1),
    ],
)
def test_the_best_draft_is_the_one_with_the_least_serious_defects(rounds, place):
    assert boss.best(rounds) == place


def test_the_actor_only_hears_of_the_defects_worth_another_draft():
    text = boss.feedback(issues("major", "minor"))

    assert "- phases: Falta 0." in text and "Falta 1." not in text


@pytest.mark.parametrize(("before", "after"), [(80, 40), (50, 30), (30, 30), (10, 10)])
def test_a_doubted_estimation_keeps_its_figures_with_half_the_confidence(draft, before, after):
    estimation = draft(confidence_pct=before)

    assert boss.doubted(estimation) == estimation.model_copy(update={"confidence_pct": after})


# --- el bucle ------------------------------------------------------------------------


@pytest.fixture
def run(draft, make_request):
    """Ejecutar el bucle con un guion: el cotejo de cada borrador, y qué
    borradores fallan. Devuelve los pasos, el resultado y lo que se le envió al actor."""

    def play(*audits: Audit | None, rounds: int = 3, failures: dict[int, Exception] = {}):
        sent, script = [], iter(audits)

        def actor(extra):
            sent.append(extra)
            number = len(sent)
            yield Progress(1, 4)
            if number in failures:
                raise failures[number]
            estimation = draft(title=f"Borrador {number}")
            yield f"texto {number}"
            return {
                "estimation": estimation, "text": f"texto {number}", "warnings": [], "attempts": 1,
                "input_tokens": 100, "output_tokens": 10, "first_token_ms": number,
                "latency_ms": 5, "cost_usd": 0.01, "cache_hit": False,
            }  # fmt: skip

        pipeline, steps = reviewed(make_request(), actor, lambda _: (next(script), 0.001), rounds), []
        while True:
            try:
                steps.append(next(pipeline))
            except StopIteration as done:
                return steps, done.value, sent

    return play


def test_a_good_first_draft_is_returned_as_it_is(run):
    steps, result, sent = run(audit())

    assert steps[:2] == [Progress(1, 4), Reviewing(1)] and len(sent) == 1
    assert (result["review"].decision, result["review"].chosen_round) == ("accept", 1)
    assert result["estimation"].confidence_pct == 75 and result["warnings"] == []


def test_a_rejected_draft_goes_back_to_the_actor_with_its_defects(run):
    steps, result, sent = run(lacking("panel web"), audit())

    first, (written, asked) = sent
    assert first == () and "Borrador 1" in written["content"] and '"panel web"' in asked["content"]
    assert result["estimation"].title == "Borrador 2"
    assert [r.decision for r in result["review"].rounds] == ["iterate", "accept"]


def test_no_draft_is_shown_before_it_is_accepted(run):
    steps, result, _ = run(lacking("panel web"), audit())

    assert [step for step in steps if isinstance(step, str)] == [result["text"]]
    assert "Borrador 2" in result["text"]


def test_when_the_rounds_run_out_the_best_draft_comes_back_with_its_reservations(run):
    _, result, sent = run(lacking("a", "b"), lacking("panel web"), lacking("a", "b", "c"))

    assert len(sent) == 3 and result["estimation"].title == "Borrador 2"
    assert (result["review"].decision, result["review"].chosen_round) == ("synthesize", 2)
    assert result["estimation"].confidence_pct == 37
    assert result["warnings"] == ['phases: No phase covers what the client asked for: "panel web".']


def test_a_critic_that_cannot_be_asked_does_not_stop_the_estimation(run):
    _, result, _ = run(None)

    assert result["review"].decision == "unreviewed" and result["estimation"].confidence_pct == 75


@pytest.mark.parametrize("error", [LLMServiceError("down"), BudgetExceededError(1, 1)])
def test_a_failure_after_the_first_draft_ends_the_loop_with_what_there_is(run, error):
    _, result, _ = run(lacking("panel web"), failures={2: error})

    assert result["estimation"].title == "Borrador 1"
    assert (result["review"].decision, len(result["review"].rounds)) == ("synthesize", 1)


def test_a_failure_in_the_first_draft_is_a_failure_of_the_request(run):
    with pytest.raises(LLMServiceError):
        run(failures={1: LLMServiceError("down")})


def test_the_metrics_add_up_every_draft_and_every_critique(run):
    _, result, _ = run(lacking("panel web"), audit())

    assert (result["attempts"], result["input_tokens"], result["output_tokens"]) == (2, 200, 20)
    assert result["cost_usd"] == pytest.approx(0.022) and result["first_token_ms"] == 1
