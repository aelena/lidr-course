"""Los adjuntos de la prueba: pliegos de tamaño calibrado, siempre iguales byte a byte.

El tamaño es el del **texto**, que es lo que llega al modelo; lo que pese el archivo
depende del formato. Cada pliego lleva cinco requisitos repartidos por su longitud, con
nombres inventados que no pueden salir de otro sitio. Encontrarlos en la estimación dice
qué parte del documento se ha usado de verdad.

    uv run python -m evals.stress.fixtures.build_pdfs   # escribe attach_*kb.pdf aquí
"""

from datetime import UTC, datetime
from functools import lru_cache
from itertools import count
from pathlib import Path

from fpdf import FPDF

FOLDER = Path(__file__).parent
SIZES_KB = (5, 20, 50, 100)

# A qué altura del documento está cada requisito y el nombre que lo delata.
PLANTED = {0.1: "Tarsis", 0.3: "Monetix", 0.5: "Signaplus", 0.7: "Zebrix", 0.9: "Cobaltia"}
REQUIREMENTS = {
    "Tarsis": "El sistema debe integrarse con el ERP Tarsis para sincronizar los clientes.",
    "Monetix": "Los cobros se harán con la pasarela de pagos Monetix.",
    "Signaplus": "Los documentos se firmarán con el servicio de firma electrónica Signaplus.",
    "Zebrix": "Hay que conectar los lectores de códigos Zebrix de los almacenes.",
    "Cobaltia": "Los datos históricos se migrarán desde la aplicación Cobaltia.",
}
# Relleno verosímil que no pide nada: describe la empresa y cómo se tramita el proyecto.
FILLER = (
    "La empresa trabaja desde hace {n} años con clientes de varios sectores y mantiene oficinas en distintas ciudades.",
    "El comité de seguimiento se reúne cada {n} semanas y levanta acta de los asuntos tratados.",
    "La dirección valora la claridad de la documentación y el trato cercano con los proveedores.",
    "Durante el ejercicio anterior se atendieron {n} consultas internas, la mayoría resueltas en el mismo día.",
    "Este apartado se incluye a título informativo y no añade obligaciones a las ya descritas.",
    "El personal de la oficina número {n} participó en la revisión de este documento.",
)


@lru_cache
def text_of(size_kb: int) -> str:
    """El texto de un pliego, de unos `size_kb` por mil caracteres."""
    size, written, parts = size_kb * 1000, 0, []
    pending = sorted(PLANTED.items())
    for n in count(1):
        if written >= size:
            return "\n".join(parts)
        if pending and written >= pending[0][0] * size:
            line = f"Requisito. {REQUIREMENTS[pending.pop(0)[1]]}"
        else:
            line = f"{n}. " + " ".join(FILLER[(n + k) % len(FILLER)].format(n=n + k) for k in range(3))
        parts.append(line)
        written += len(line) + 1


@lru_cache
def pdf_of(size_kb: int) -> bytes:
    """El pliego en PDF. La fecha es fija para que dos ejecuciones den el mismo archivo."""
    document = FPDF()
    document.set_creation_date(datetime(2026, 1, 1, tzinfo=UTC))
    document.set_font("helvetica", size=11)
    document.add_page()
    document.multi_cell(0, 6, text_of(size_kb))
    return bytes(document.output())


def main() -> None:
    for size in SIZES_KB:
        path = FOLDER / f"attach_{size}kb.pdf"
        path.write_bytes(pdf_of(size))
        print(f"{path.name}: {len(text_of(size))} characters, {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
