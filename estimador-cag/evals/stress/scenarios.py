"""Las conversaciones de la prueba de carga y los hechos que no deberían olvidarse. Todo es puro.

Tres perfiles de veinte turnos, cada uno contra una parte distinta del sistema: un proyecto
que **crece** carga el alcance y la ventana; uno que **pivota** comprueba si un hecho que
deja de ser cierto se va; uno que se **contradice**, cuál de dos versiones sobrevive.

Cada turno declara los hechos que introduce. Uno puede dejar de valer en un turno
posterior (`until`): a partir de ahí, recordarlo como vigente es el fallo.

Los turnos 1, 3, 6 y 10 de una conversación de veinte son una conversación de 1, 3, 6 y 10
turnos, porque el servicio no sabe cuántos quedan: basta con ejecutar la más larga.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple


class Fact(NamedTuple):
    """Algo que se dijo y se debería recordar, como se escribiría y de qué otras formas."""

    text: str
    also: tuple[str, ...] = ()
    until: int | None = None  # el turno en el que deja de ser cierto

    @property
    def spellings(self) -> tuple[str, ...]:
        return (self.text, *self.also)


class Step(NamedTuple):
    """Un mensaje del cliente y los hechos que introduce."""

    message: str
    facts: tuple[Fact, ...] = ()


class Known(NamedTuple):
    """Un hecho y el turno en el que se dijo."""

    fact: Fact
    since: int


@dataclass(frozen=True)
class Scenario:
    """Una conversación entera sobre un proyecto."""

    name: str
    project_type: str
    steps: tuple[Step, ...]
    # Un hecho y el que lo sustituye, cuando el perfil va de eso.
    replaced: tuple[Fact, Fact] | None = None

    def _known(self, turn: int) -> Iterator[Known]:
        """Los hechos dichos antes de un turno."""
        for since, step in enumerate(self.steps[: turn - 1], start=1):
            yield from (Known(fact, since) for fact in step.facts)

    def expected(self, turn: int) -> list[Known]:
        """Los hechos de turnos anteriores que siguen siendo ciertos después de este."""
        return [k for k in self._known(turn) if k.fact.until is None or turn < k.fact.until]


def _steps(*steps: tuple[str, *tuple[Fact, ...]]) -> tuple[Step, ...]:
    return tuple(Step(message, facts) for message, *facts in steps)


REACT, FLUTTER = Fact("React", until=5), Fact("Flutter")
BUDGET_30 = Fact("30.000", ("30000", "30k", "30 mil", "30,000"), until=8)
BUDGET_80 = Fact("80.000", ("80000", "80k", "80 mil", "80,000"))

GROWING = Scenario("growing", "web_saas", _steps(
    ("Queremos un SaaS que se llamará Nimbus para departamentos de compras: catálogo de proveedores, "
     "peticiones de oferta y un panel básico. Somos un equipo de 3 personas.", Fact("Nimbus")),
    ("Añadid inicio de sesión único con Okta para empleados y proveedores.", Fact("Okta")),
    ("La base de datos tiene que ser PostgreSQL, es la que mantiene nuestro equipo.",
     Fact("PostgreSQL", ("Postgres",))),
    ("Hace falta un registro de auditoría de todas las aprobaciones.", Fact("auditoría", ("audit log",))),
    ("Hay que exportar los pedidos a CSV.", Fact("CSV")),
    ("Será multi-tenant: lo usarán dos empresas más del grupo, con los datos aislados.",
     Fact("multi-tenant", ("multitenant", "multi tenant", "multiempresa"))),
    ("Los avisos llegarán por correo y por Microsoft Teams.", Fact("Teams")),
    ("Añadid una API pública de solo lectura para los socios.", Fact("API pública", ("API de solo lectura",))),
    ("Un informe semanal en PDF con el gasto por categoría.", Fact("informe semanal", ("informes semanales",))),
    ("La interfaz estará en español, inglés y portugués.", Fact("portugués")),
    ("Cada noche hay que conciliar los pedidos con SAP.", Fact("SAP")),
    ("Quien pueda aprobar gastos usará doble factor de autenticación.",
     Fact("doble factor", ("2FA", "dos factores", "MFA"))),
    ("Hay que cumplir el RGPD: los contactos podrán pedir que se borren sus datos.", Fact("RGPD", ("GDPR",))),
    ("Los proveedores tendrán un portal para actualizar sus datos fiscales.", Fact("portal")),
    ("Los contratos se firmarán con DocuSign.", Fact("DocuSign")),
    ("Añadid un buscador del catálogo con Elasticsearch.", Fact("Elasticsearch")),
    ("Las facturas escaneadas se leerán con OCR.", Fact("OCR")),
    ("Un panel de métricas en Power BI para dirección.", Fact("Power BI", ("PowerBI",))),
    ("Las copias de seguridad se guardarán en otra región.", Fact("copias de seguridad", ("backup", "backups"))),
    ("Por último, un asistente de ayuda dentro de la aplicación.", Fact("asistente")),
))  # fmt: skip

PIVOT = Scenario("pivot", "mobile_app", _steps(
    ("Una app que se llamará Helios para los clientes de una cadena de tiendas: tarjeta de fidelización "
     "y cupones. La haremos en React. Somos 4 personas.", Fact("Helios"), REACT),
    ("Los puntos se acumulan leyendo un código QR en caja.", Fact("QR")),
    ("El backend será en Node.js.", Fact("Node.js", ("Node", "NodeJS"))),
    ("Queremos notificaciones push con Firebase.", Fact("Firebase")),
    ("Cambio de planes: descartamos React, la app se hará en Flutter.", FLUTTER),
    ("Añadid un mapa con las tiendas de Google Maps.", Fact("Google Maps")),
    ("Se podrá pagar en caja con Redsys.", Fact("Redsys")),
    ("Los cupones se personalizan según las compras de cada cliente.", Fact("cupones", ("cupón",))),
    ("Integradlo con el CRM, que es Salesforce.", Fact("Salesforce")),
    ("Habrá un panel web para que marketing cree campañas.", Fact("campañas", ("campaña",))),
    ("El inicio de sesión será con Apple y Google.", Fact("Apple")),
    ("Tiene que funcionar sin conexión y sincronizar después.", Fact("sin conexión", ("offline",))),
    ("Medid el uso con Mixpanel.", Fact("Mixpanel")),
    ("La app estará en español y catalán.", Fact("catalán")),
    ("Añadid tickets de compra digitales.", Fact("tickets", ("ticket",))),
    ("Los clientes podrán invitar a amigos y ganar puntos.", Fact("amigos", ("referidos", "invitar"))),
    ("El soporte se atenderá con Zendesk.", Fact("Zendesk")),
    ("Hay que publicar también en Huawei AppGallery.", Fact("Huawei", ("AppGallery",))),
    ("Añadid encuestas de satisfacción después de cada compra.", Fact("encuestas", ("encuesta",))),
    ("Y una pantalla de accesibilidad con texto grande y alto contraste.", Fact("accesibilidad")),
), replaced=(REACT, FLUTTER))  # fmt: skip

CONTRADICTION = Scenario("contradiction", "internal_tool", _steps(
    ("Necesitamos una herramienta interna que se llamará Boreal para gestionar las averías de nuestras "
     "máquinas: partes, asignación a técnicos e historial. Somos 2 personas.", Fact("Boreal")),
    ("Los técnicos la usarán en tabletas Android.", Fact("Android")),
    ("El presupuesto está cerrado en 30.000 euros.", BUDGET_30),
    ("Cada máquina llevará una etiqueta NFC para abrir su ficha.", Fact("NFC")),
    ("Los repuestos se consultan en Odoo.", Fact("Odoo")),
    ("Se podrán adjuntar fotos a cada parte.", Fact("fotos", ("foto", "fotografías"))),
    ("Los turnos de los técnicos vienen de un Excel.", Fact("Excel")),
    ("Dirección ha revisado las cifras: el presupuesto aprobado es de 80.000 euros.", BUDGET_80),
    ("Queremos avisos por Telegram cuando una avería sea urgente.", Fact("Telegram")),
    ("Añadid mantenimiento preventivo con un calendario.", Fact("preventivo", ("preventivos",))),
    ("Un cuadro de mando con el tiempo medio de reparación.", Fact("tiempo medio de reparación", ("MTTR",))),
    ("El acceso será con las cuentas de Active Directory.", Fact("Active Directory", ("LDAP",))),
    ("Los partes se cierran con la firma del jefe de planta.", Fact("firma")),
    ("Leeremos el estado de las máquinas de sus PLC de Siemens.", Fact("Siemens")),
    ("Se instalará en nuestros servidores con Docker.", Fact("Docker")),
    ("Habrá tres plantas, cada una con sus máquinas.", Fact("plantas", ("planta",))),
    ("Los partes se exportarán a PDF.", Fact("PDF")),
    ("Añadid un buscador de averías parecidas.", Fact("buscador", ("búsqueda",))),
    ("Los manuales de cada máquina se consultarán desde su ficha.", Fact("manuales", ("manual",))),
    ("Por último, un modo oscuro para el turno de noche.", Fact("modo oscuro")),
), replaced=(BUDGET_30, BUDGET_80))  # fmt: skip

SCENARIOS = {scenario.name: scenario for scenario in (GROWING, PIVOT, CONTRADICTION)}
