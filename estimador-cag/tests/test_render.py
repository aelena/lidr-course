"""El Markdown de una estimación: lo escribe el servicio, así que se comprueba letra por letra."""

import re
from itertools import product

import pytest

from app.render import LABELS, render
from app.schemas.estimation import DetailLevel, OutputFormat
from tests.conftest import ANSWER, DRAFT

DETAILED = {
    "phases": [
        {
            "name": "Backend",
            "covers": "Reservas y cobros.",
            "profile": "development",
            "hours": 20,
            "assumptions": ["Una sola sede.", "Sin facturas"],
        }
    ],
    "risks": [{"risk": "La pasarela tarda.", "mitigation": "Pedirla ya."}],
}


def test_a_phases_table_reads_exactly_like_this(draft, make_request):
    assert render(draft(), make_request()) == ANSWER


def test_line_items_are_a_numbered_list_with_the_totals_below(draft, make_request):
    text = render(draft(), make_request(output_format="line_items", detail_level="summary"))

    assert "1. Diseño UI/UX: 40 horas · 1.800 EUR\n2. App móvil" in text
    assert "- **Total estimado:** 250 horas\n- **Coste total:** 12.900 EUR (sin IVA)" in text
    assert "|" not in text


@pytest.mark.parametrize("level", DetailLevel)
def test_a_narrative_has_neither_tables_nor_lists(draft, make_request, level):
    text = render(draft(**DETAILED), make_request(output_format="narrative", detail_level=level))

    assert "**Backend** (20 horas, 1.100 EUR)." in text
    assert "|" not in text and not re.search(r"^(\d+\.|[-*]) ", text, re.MULTILINE)


@pytest.mark.parametrize("layout", OutputFormat)
def test_the_detail_decides_what_is_explained(draft, make_request, layout):
    summary, medium, detailed = (
        render(draft(**DETAILED), make_request(output_format=layout, detail_level=level))
        for level in DetailLevel
    )

    assert "Reservas y cobros." not in summary
    assert "Reservas y cobros." in medium and "Una sola sede" not in medium
    assert "Supuestos: Una sola sede; Sin facturas." in detailed
    assert "La pasarela tarda." in detailed and "La pasarela tarda." not in medium


@pytest.mark.parametrize(("layout", "level"), list(product(OutputFormat, DetailLevel)))
def test_every_layout_states_the_same_figures(draft, make_request, layout, level):
    text = render(draft(), make_request(output_format=layout, detail_level=level))

    assert "250" in text and "12.900" in text and "8-10 semanas" in text and "75 %" in text
    assert "\n\n\n" not in text and text == text.strip()


def test_an_estimation_in_english_has_english_headings(draft, make_request):
    text = render(draft(language="en"), make_request())

    assert text.startswith("## Estimation: ") and "| Phase | Hours | Cost (EUR) |" in text
    assert not re.search("Estimación|Fase|Coste|semanas|Confianza", text)


def test_every_language_has_the_same_labels():
    assert set(LABELS["es"]) == set(LABELS["en"])


def test_a_name_cannot_break_its_table(draft, make_request):
    phase = {**DRAFT["phases"][0], "name": "Diseño |\n| 0 | 0"}

    assert r"| Diseño \| \| 0 \| 0 | 40 | 1.800 |" in render(draft(phases=[phase]), make_request())


def test_a_project_that_cannot_be_estimated_shows_no_figures(draft, make_request):
    text = render(draft(phases=[], caveat="Falta saber qué hace la web."), make_request())

    assert "No se puede estimar el proyecto" in text and "Falta saber qué hace la web." in text
    assert "EUR" not in text and "|" not in text


def test_a_single_possible_duration_is_not_a_range(draft, make_request):
    assert "**Duración estimada:** 4 semanas" in render(draft(weeks_min=4, weeks_max=4), make_request())
