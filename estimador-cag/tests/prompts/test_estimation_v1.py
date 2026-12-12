"""The estimation prompt, version 1: what the templates render, never what a model answers."""

import re
from itertools import product

import pytest
from jinja2 import UndefinedError

from app.prompts import loader
from app.prompts.loader import UnknownPromptVersionError, load_examples, render_estimation_prompt
from app.schemas.estimation import DetailLevel, OutputFormat, ProjectType

from tests.conftest import BODY

DESCRIPTION = BODY["description"]

# The instruction each choice adds to the system message, and no other choice does.
LAYOUT_KEYWORD = {layout: f'"{layout.value}" layout' for layout in OutputFormat}
ASSUMPTIONS = "list the assumptions per phase"


def block(text: str, tag: str) -> str:
    """What a prompt holds between <tag> and </tag>."""
    return text.split(f"<{tag}>", 1)[1].split(f"</{tag}>", 1)[0]


@pytest.fixture
def system(make_request):
    """Render the system message of a request built from the given fields."""
    return lambda **fields: render_estimation_prompt(make_request(**fields), "v1")[0]


@pytest.fixture
def user(make_request):
    return lambda **fields: render_estimation_prompt(make_request(**fields), "v1")[1]


# --- the user message ----------------------------------------------------------


def test_the_description_travels_verbatim_inside_its_block(user):
    description = "MARCA-7391: un CRM pequeño para una inmobiliaria,\ncon contactos y operaciones."

    assert block(user(description=description), "project_description").strip() == description


def test_the_user_message_names_the_project_type(user):
    assert "Project type: data pipeline." in user(project_type="data_pipeline")
    assert "Project type: mobile app." in user()


def test_a_description_is_never_read_as_a_template(user):
    description = "Un panel que muestre {{ ventas }} y {% totales %} por tienda."

    assert description in user(description=description)


# --- the system message: one block per choice ----------------------------------


@pytest.mark.parametrize("layout", OutputFormat)
def test_the_system_message_asks_for_the_requested_layout_only(system, layout):
    rendered = system(output_format=layout)

    assert LAYOUT_KEYWORD[layout] in rendered
    assert not any(LAYOUT_KEYWORD[other] in rendered for other in OutputFormat if other != layout)


def test_phases_table_is_named_when_requested_and_not_in_a_narrative(system):
    assert "phases_table" in system(output_format="phases_table")
    assert "phases_table" not in system(output_format="narrative")


def test_only_a_detailed_estimation_lists_the_assumptions_per_phase(system):
    assert ASSUMPTIONS in system(detail_level="detailed")
    assert "assumptions" not in system(detail_level="summary")
    assert "assumptions" not in system(detail_level="medium")


@pytest.mark.parametrize(
    ("project_type", "hint"),
    [
        ("mobile_app", "app stores"),
        ("web_saas", "billing"),
        ("internal_tool", "single sign-on"),
        ("data_pipeline", "orchestration"),
    ],
)
def test_each_project_type_brings_its_own_considerations(system, project_type, hint):
    rendered = block(system(project_type=project_type), "project_type")

    assert hint in rendered
    assert len(rendered.strip().splitlines()) == 1


def test_the_system_message_does_not_depend_on_the_description(system):
    assert system(description="Una tienda online de vinos con club de suscripción.") == system()


@pytest.mark.parametrize(
    ("project_type", "detail_level", "output_format"),
    list(product(ProjectType, DetailLevel, OutputFormat)),
)
def test_every_combination_of_choices_renders_clean(make_request, project_type, detail_level, output_format):
    request = make_request(
        project_type=project_type, detail_level=detail_level, output_format=output_format
    )

    for message in render_estimation_prompt(request, "v1"):
        assert message == message.strip()
        assert not re.search(r"{[{%]|[%}]}", message.replace(DESCRIPTION, ""))
        assert "\n\n\n\n" not in message
    system, _ = render_estimation_prompt(request, "v1")
    assert all(block(system, tag).strip() for tag in ("project_type", "output_format", "detail_level"))


# --- the examples ----------------------------------------------------------------


def test_the_system_message_includes_the_examples(system):
    examples = load_examples("estimation", "v1")

    assert 2 <= len(examples) <= 3
    assert system().count("<example number=") == len(examples)
    assert all(example["description"] in system() for example in examples)


def test_the_examples_come_in_the_requested_layout(system):
    table, items, narrative = (
        block(system(output_format=layout), "examples")
        for layout in ("phases_table", "line_items", "narrative")
    )

    assert "| Fase | Horas | Coste (EUR) |" in table and "1. Diseño UI/UX" not in table
    assert "1. Diseño UI/UX: 40 horas · 1.800 EUR" in items and "|" not in items
    assert "Diseño UI/UX, 40 horas (1.800 EUR);" in narrative
    assert "|" not in narrative and not re.search(r"^\d+\. ", narrative, re.MULTILINE)


def test_the_totals_of_an_example_are_worked_out_from_its_tasks(system):
    inventory = load_examples("estimation", "v1")[0]

    assert (inventory["total_hours"], inventory["total_cost"]) == (175, 8850)
    assert "| **Total** | **175** | **8.850** |" in system(output_format="phases_table")


def test_the_examples_are_priced_at_the_rates_the_prompt_gives(system):
    rates = {int(rate) for rate in re.findall(r"(\d+) EUR/hour", block(system(), "rates"))}
    used = {task["rate"] for example in load_examples("estimation", "v1") for task in example["tasks"]}

    assert used <= rates == {40, 45, 55, 60}


# --- the loader ------------------------------------------------------------------


def test_v1_is_the_default_version(make_request):
    assert render_estimation_prompt(make_request()) == render_estimation_prompt(make_request(), "v1")
    assert "v1" in loader.prompt_versions()


@pytest.mark.parametrize("version", ["v999", "", "..", "../estimation/v1"])
def test_an_unknown_version_is_an_error_that_names_the_known_ones(make_request, version):
    with pytest.raises(UnknownPromptVersionError, match="Known: v1"):
        render_estimation_prompt(make_request(), version)


def test_a_variable_the_render_does_not_get_fails_instead_of_rendering_empty():
    template = loader._environment("estimation", "v1").from_string("Hola, {{ nombre }}")

    with pytest.raises(UndefinedError):
        template.render()


def test_every_render_logs_the_version_and_a_fingerprint_of_each_message(make_request, rendered):
    system, user = render_estimation_prompt(make_request(), "v1")

    (event,) = rendered
    assert event["prompt_version"] == "v1" and event["use_case"] == "estimation"
    assert event["system_sha256"] == loader.fingerprint(system)
    assert event["user_sha256"] == loader.fingerprint(user)
    assert (event["system_chars"], event["user_chars"]) == (len(system), len(user))


def test_the_fingerprints_tell_which_message_changed(make_request, rendered):
    render_estimation_prompt(make_request())
    render_estimation_prompt(make_request(description="Otra cosa: una intranet de vacaciones."))
    render_estimation_prompt(make_request(output_format="narrative"))

    first, other_description, other_layout = rendered
    assert other_description["system_sha256"] == first["system_sha256"]
    assert other_description["user_sha256"] != first["user_sha256"]
    assert other_layout["system_sha256"] != first["system_sha256"]
    assert other_layout["user_sha256"] == first["user_sha256"]
