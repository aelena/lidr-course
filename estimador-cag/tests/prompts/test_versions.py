"""What every version of the estimation prompt must hold, and what tells v2 from v1."""

import re
from itertools import product

import pytest

from app.prompts.loader import PROMPTS_DIR, load_examples, prompt_versions, render_estimation_prompt
from app.schemas.estimation import DetailLevel, OutputFormat, ProjectType

VERSIONS = prompt_versions()
CHOICES = list(product(ProjectType, DetailLevel, OutputFormat))


@pytest.fixture(params=VERSIONS)
def version(request) -> str:
    return request.param


def test_there_are_two_versions_and_v1_comes_first():
    assert VERSIONS == ["v1", "v2"]


def test_a_version_renders_every_combination_of_choices(make_request, version):
    for project_type, detail_level, output_format in CHOICES:
        request = make_request(
            project_type=project_type, detail_level=detail_level, output_format=output_format
        )
        system, user = render_estimation_prompt(request, version)

        assert f'"{output_format.value}" layout' in system
        assert f"<project_description>\n{request.description}\n</project_description>" in user
        assert not re.search(r"{[{%]|[%}]}", system + user)


def test_a_version_carries_two_or_three_examples_at_the_rates_it_gives(make_request, version):
    system, _ = render_estimation_prompt(make_request(), version)
    examples = load_examples(version=version)
    rates = {int(rate) for rate in re.findall(r"(\d+) EUR/hour", system)}

    assert 2 <= len(examples) <= 3
    assert system.count("<example number=") == len(examples)
    assert {task["rate"] for example in examples for task in example["tasks"]} <= rates


def test_the_templates_of_a_version_never_name_a_version(version):
    """So a folder can be copied to make the next version without editing a path."""
    templates = (PROMPTS_DIR / "estimation" / version).glob("*.j2")

    assert not any(re.search(r"\bv\d+\b|estimation/", t.read_text(encoding="utf-8")) for t in templates)


def test_v2_is_the_conservative_variation_with_other_examples(make_request):
    (v1, _), (v2, _) = (render_estimation_prompt(make_request(), v) for v in ("v1", "v2"))
    titles = {v: {example["title"] for example in load_examples(version=v)} for v in VERSIONS}

    assert "conservative estimation" in v2 and "conservative" not in v1
    assert "least sure of" in v2 and "least sure of" not in v1
    assert not titles["v1"] & titles["v2"]


REFERENCES = [
    {"name": "App de reservas del gimnasio", "hours": 320, "cost_eur": 17400, "notes": "Sin pagos."},
    {"name": "Portal de socios", "hours": 180, "cost_eur": 9900},
]


def test_reference_projects_are_listed_in_the_user_message(make_request, version):
    _, user = render_estimation_prompt(make_request(reference_projects=REFERENCES), version)
    listed = user.split("<reference_projects>")[1].split("</reference_projects>")[0]

    assert [line for line in listed.splitlines() if line.startswith("- ")] == [
        "- App de reservas del gimnasio: 320 hours, 17.400 EUR. Sin pagos.",
        "- Portal de socios: 180 hours, 9.900 EUR",
    ]
    assert user.index("</project_description>") < user.index("<reference_projects>")
    assert "\n\n\n" not in user


@pytest.mark.parametrize("none", [None, []])
def test_without_reference_projects_the_block_is_not_rendered(make_request, version, none):
    _, user = render_estimation_prompt(make_request(reference_projects=none), version)

    assert "reference_projects" not in user
    assert user == render_estimation_prompt(make_request(), version)[1]


def test_reference_projects_leave_the_system_message_untouched(make_request, version):
    with_references, _ = render_estimation_prompt(make_request(reference_projects=REFERENCES), version)

    assert with_references == render_estimation_prompt(make_request(), version)[0]


def test_both_versions_wrap_the_description_the_same_way(make_request):
    users = {render_estimation_prompt(make_request(), version)[1] for version in VERSIONS}

    assert len(users) == 1
