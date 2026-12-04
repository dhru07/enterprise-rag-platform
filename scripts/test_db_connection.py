from sqlalchemy import text

from app.database.postgres import engine


def main() -> None:
    with engine.connect() as connection:
        result = connection.execute(text("SELECT current_database(), current_user"))
        database, user = result.one()

    print("Database connection successful!")
    print(f"Database: {database}")
    print(f"User: {user}")


if __name__ == "__main__":
    main()