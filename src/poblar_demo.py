import json
import os
import sys
from pathlib import Path
import psycopg
from dotenv import load_dotenv


def poblar_desde_json(rubro_negocio: str) -> None:
    load_dotenv()
    db_url = os.getenv(f"DEMO_{rubro_negocio.upper()}_URL")
    if not db_url:
        raise RuntimeError(f"Falta {db_url} en el archivo .env")

    ruta_seed = Path(__file__).resolve().parent.parent / "verticales" / rubro_negocio / "seed.json"
    if not ruta_seed.exists():
        raise FileNotFoundError(f"No se encontró el fichero de semilla: {ruta_seed}")

    with ruta_seed.open("r", encoding="utf-8") as f:
        datos = json.load(f)

    if datos.get("rubro_negocio") != rubro_negocio:
        raise ValueError(f"El archivo indica rubro '{datos.get('rubro_negocio')}', se esperaba '{rubro_negocio}'")

    with psycopg.connect(db_url) as conn:
        with conn.cursor() as cur:
            # Limpieza ordenada para permitir re-ejecuciones limpias
            cur.execute("""
                TRUNCATE TABLE cola_aprobacion, mensajes, conversaciones,
                               movimientos_caja, pedidos_turnos, catalogo_items,
                               clientes, base_conocimiento
                RESTART IDENTITY CASCADE;
            """)

            # 1. Base de conocimiento
            for regla in datos.get("base_conocimiento", []):
                cur.execute(
                    """
                    INSERT INTO base_conocimiento (categoria, titulo, contenido, activo)
                    VALUES (%s, %s, %s, TRUE)
                    """,
                    (regla["categoria"], regla["titulo"], regla["contenido"]),
                )

            # 2. Catálogo e inventario
            for item in datos.get("catalogo_items", []):
                cur.execute(
                    """
                    INSERT INTO catalogo_items (
                        sku, tipo_item, nombre, categoria,
                        precio_unitario, cantidad_stock, activo
                    ) VALUES (%s, %s, %s, %s, %s, %s,TRUE)
                    """,
                    (
                        item["sku"],
                        item["tipo_item"],
                        item["nombre"],
                        item["categoria"],
                        item["precio_unitario"],
                        item["cantidad_stock"],
                    ),
                )

            # 3. Clientes
            for cli in datos.get("clientes", []):
                cur.execute(
                    """
                    INSERT INTO clientes (
                        codigo_externo, nombre_completo, telefono, email, saldo_cuenta, activo
                    ) VALUES (%s, %s, %s, %s, %s, TRUE)
                    """,
                    (
                        cli.get("codigo_externo"),
                        cli["nombre_completo"],
                        cli["telefono"],
                        cli.get("email"),
                        cli.get("saldo_cuenta", 0.0),
                    ),
                )

            # 4. Movimientos de caja del día actual (para vistas vw_ia_kpis_diarios)
            cur.execute("""
                INSERT INTO movimientos_caja (tipo_movimiento, monto, metodo_pago, descripcion, ocurrido_en)
                VALUES
                    ('ingreso', 6580.00, 'transferencia', '2x Pintura látex 20L', NOW() - INTERVAL '2 hours'),
                    ('ingreso', 3890.00, 'tarjeta', '1x Taladro percutor Bosch 650W', NOW() - INTERVAL '1 hour'),
                    ('egreso', 850.00, 'efectivo', 'Flete descarga materiales', NOW() - INTERVAL '30 minutes');
            """)

        conn.commit()
    print(f"[OK] Base poblada exitosamente para rubro_negocio='{rubro_negocio}' desde {ruta_seed.name}")


if __name__ == "__main__":
    rubro = sys.argv[1] if len(sys.argv) > 1 else "comercio"
    poblar_desde_json(rubro)