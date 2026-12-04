import httpx
import psycopg
import redis
from redis.exceptions import RedisError

from app.core.config import get_settings


def check_postgres() -> bool:
    settings = get_settings()

    try:
        with psycopg.connect(
            host=settings.postgres_host,
            port=settings.postgres_port,
            dbname=settings.postgres_db,
            user=settings.postgres_user,
            password=settings.postgres_password,
            connect_timeout=3,
        ) as connection, connection.cursor() as cursor:
            cursor.execute("SELECT 1")
            return cursor.fetchone() == (1,)

    except psycopg.Error:
        return False


def check_redis() -> bool:
    settings = get_settings()
    client = None

    try:
        client = redis.Redis.from_url(
            settings.redis_url,
            socket_connect_timeout=3,
            socket_timeout=3,
        )
        return client.ping() is True

    except RedisError:
        return False

    finally:
        if client is not None:
            client.close()


def check_qdrant() -> bool:
    settings = get_settings()

    try:
        response = httpx.get(
            f"{settings.qdrant_url.rstrip('/')}/healthz",
            timeout=3,
        )
        return response.status_code == 200

    except httpx.HTTPError:
        return False