"""El estado de una conversación: la ventana, la memoria y el almacén. Sin modelo y sin HTTP."""

from dataclasses import replace

import pytest

from app.sessions import (
    ConversationHistory,
    Document,
    ProjectMetadata,
    ProjectUpdate,
    Session,
    SessionBusyError,
    SessionNotFoundError,
    SessionStore,
)

NOTHING = {
    "project_name": None,
    "assumed_team_size": None,
    "technologies_added": [],
    "technologies_dropped": [],
    "agreed_scope": None,
}
KNOWN = ProjectMetadata(
    project_name="Alcotán",
    assumed_team_size=3,
    mentioned_technologies=["Flutter", "Stripe"],
    agreed_scope="Reservas y pagos.",
)


def change(**fields) -> ProjectUpdate:
    return ProjectUpdate(**{**NOTHING, **fields})


# --- el historial ------------------------------------------------------------------


@pytest.mark.parametrize("turns", [0, 1, 5, 6, 7, 20])
def test_the_window_keeps_the_last_turns_and_always_the_system_prompt(turns):
    history = ConversationHistory(6)
    for n in range(turns):
        history = history.appended(f"q{n}", f"a{n}")

    system, *messages = history.to_messages_list("SYSTEM")

    assert system == {"role": "system", "content": "SYSTEM"}
    assert [m["content"] for m in messages[::2]] == [f"q{n}" for n in range(turns)][-6:]
    assert [m["role"] for m in messages] == ["user", "assistant"] * min(turns, 6)
    assert (len(history), history.total) == (min(turns, 6), turns)


def test_the_system_prompt_is_the_one_of_each_call():
    history = ConversationHistory(1).appended("q", "a")

    first, second = (history.to_messages_list(s) for s in ("before", "after"))

    assert (first[0]["content"], second[0]["content"]) == ("before", "after")
    assert first[1:] == second[1:]


def test_a_turn_that_leaves_the_window_leaves_its_commitments_and_waits_to_be_summarised():
    history = ConversationHistory(1).appended("Hay NDA. Queremos una app.", "a0")
    assert (history.anchors, history.pending) == ((), ())  # sigue en la ventana, entero

    after = history.appended("q1", "a1")

    assert [anchor.text for anchor in after.anchors] == ["Hay NDA."]
    assert [turn.user for turn in after.pending] == ["Hay NDA. Queremos una app."]


def test_a_summary_replaces_the_one_before_and_empties_what_was_pending():
    history = ConversationHistory(1).appended("q0", "a0").appended("q1", "a1").summarised("Uno.")

    after = history.appended("q2", "a2").summarised("Uno y dos.")

    assert (after.summary, after.pending, len(after)) == ("Uno y dos.", (), 1)


def test_turns_that_cannot_be_summarised_do_not_pile_up():
    history = ConversationHistory(2)
    for n in range(9):
        history = history.appended(f"q{n}", f"a{n}")

    assert [turn.user for turn in history.pending] == [f"q{n}" for n in range(1, 7)]


# --- la memoria --------------------------------------------------------------------


def test_the_memory_starts_empty():
    assert ProjectMetadata().is_empty and not KNOWN.is_empty


def test_a_turn_that_says_nothing_new_forgets_nothing():
    assert KNOWN.updated(change()) == KNOWN


def test_a_turn_rewrites_only_the_facts_it_changes():
    after = KNOWN.updated(change(assumed_team_size=5, agreed_scope="Solo reservas."))

    assert after == KNOWN.model_copy(update={"assumed_team_size": 5, "agreed_scope": "Solo reservas."})


def test_technologies_are_added_without_repeating_them_and_can_be_dropped():
    after = KNOWN.updated(
        change(technologies_added=["flutter", " Redsys ", "", "redsys"], technologies_dropped=["STRIPE"])
    )

    assert after.mentioned_technologies == ["Flutter", "Redsys"]


def test_a_technology_dropped_and_added_at_once_is_out():
    after = KNOWN.updated(change(technologies_added=["Stripe"], technologies_dropped=["Stripe"]))

    assert "Stripe" not in after.mentioned_technologies


@pytest.mark.parametrize("nonsense", [{"project_name": "  "}, {"assumed_team_size": 0}, {"assumed_team_size": -2}, {"agreed_scope": ""}])
def test_a_blank_or_impossible_fact_does_not_replace_a_good_one(nonsense):
    assert KNOWN.updated(change(**nonsense)) == KNOWN


def test_the_facts_have_a_size_limit():
    """Viajan en todos los system prompts."""
    after = ProjectMetadata().updated(change(project_name="x" * 500, agreed_scope="y" * 5000))

    assert (len(after.project_name), len(after.agreed_scope)) == (120, 2000)


# --- la conversación y su almacén ----------------------------------------------------


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(clock, monkeypatch, spending):
    monkeypatch.setattr(spending, "session_ttl_seconds", 100)
    return SessionStore(clock)


def test_each_conversation_has_its_own_state(store):
    one, other = store.create(), store.create()
    after = store.save(
        replace(one, history=one.history.appended("q", "a")).with_documents([Document("a.pdf", "texto")])
    )

    assert one.session_id != other.session_id
    assert store.get(one.session_id) is after and not after.is_blank
    assert store.get(other.session_id).is_blank


def test_a_transition_leaves_the_state_it_starts_from_alone():
    before = Session(ConversationHistory(1).appended("q0", "a0"))

    after = replace(
        before.with_documents([Document("a.pdf", "texto")]), history=before.history.appended("q1", "a1")
    )

    assert ([t.user for t in before.history.turns], before.documents) == (["q0"], {})
    assert ([t.user for t in after.history.turns], [*after.documents]) == (["q1"], ["a.pdf"])


def test_the_last_version_of_a_document_wins():
    versions = [Document("a.pdf", "uno"), Document("a.pdf", "dos")]

    assert Session(ConversationHistory(6)).with_documents(versions).documents["a.pdf"].text == "dos"


def test_an_unknown_conversation_is_an_error(store):
    with pytest.raises(SessionNotFoundError, match="nope"):
        store.get("nope")


def test_an_idle_conversation_expires_and_one_in_use_does_not(store, clock):
    idle, used = store.create(), store.create()
    clock.now = 60
    store.get(used.session_id)
    clock.now = 120

    assert store.get(used.session_id) is used
    with pytest.raises(SessionNotFoundError):
        store.get(idle.session_id)
    assert len(store) == 1


def test_creating_conversations_clears_the_expired_ones(store, clock):
    for _ in range(5):
        store.create()
    clock.now = 101

    store.create()

    assert len(store) == 1


def test_a_conversation_answers_one_message_at_a_time(store):
    one, other = store.create().session_id, store.create().session_id

    with store.turn(one), store.turn(other):  # cada una tiene su propio turno
        with pytest.raises(SessionBusyError), store.turn(one):
            pass
        with pytest.raises(SessionBusyError), store.turn(one):  # el rechazado no liberó nada
            pass
    with store.turn(one):  # liberada al terminar
        pass


def test_a_turn_that_does_not_save_changes_nothing(store):
    session = store.create()

    with pytest.raises(RuntimeError), store.turn(session.session_id) as held:
        held.with_documents([Document("a.pdf", "texto")])
        raise RuntimeError

    assert store.get(session.session_id) is session
