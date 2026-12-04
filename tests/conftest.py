
import uuid

import pytest
from sqlalchemy import URL, create_engine, delete, select, text
from sqlalchemy.orm import sessionmaker

from app.core.config import get_settings
from app.database.models.audit_log import AuditLog
from app.database.models.document import Document
from app.database.models.document_chunk import DocumentChunkRecord
from app.database.models.document_extraction import DocumentExtraction
from app.database.models.document_permission import DocumentPermission
from app.database.models.document_version import DocumentVersion
from app.database.models.ingestion_job import IngestionJob
from app.database.models.organization import Organization
from app.database.models.user import User


@pytest.fixture(scope="session")
def test_engine():
    settings = get_settings()

    # Never use the configured development database for tests.
    test_url = URL.create(
        drivername="postgresql+psycopg",
        username=settings.postgres_user,
        password=settings.postgres_password,
        host=settings.postgres_host,
        port=settings.postgres_port,
        database="enterprise_knowledge_test",
    )

    engine = create_engine(
        test_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=5,
    )

    with engine.connect() as connection:
        database_name = connection.scalar(text("SELECT current_database()"))

    if database_name != "enterprise_knowledge_test":
        engine.dispose()
        pytest.fail(
            f"Refusing to run tests against unexpected database: {database_name}"
        )

    yield engine
    engine.dispose()


@pytest.fixture(scope="session")
def db_session_factory(test_engine):
    return sessionmaker(
        bind=test_engine,
        autoflush=False,
        expire_on_commit=False,
    )


@pytest.fixture
def db_session(db_session_factory):
    session = db_session_factory()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def sample_document(db_session_factory):
    """Create an isolated organization, user, and document for a test."""
    organization_id = uuid.uuid4()
    user_id = uuid.uuid4()
    document_id = uuid.uuid4()

    with db_session_factory() as session:
        organization = Organization(
            id=organization_id,
            name="Test Organization",
            slug=f"test-org-{uuid.uuid4().hex}",
            status="active",
        )
        user = User(
            id=user_id,
            email=f"test-{uuid.uuid4().hex}@example.com",
            password_hash="test-password-hash",
            is_active=True,
        )
        document = Document(
            id=document_id,
            organization_id=organization_id,
            title="Test Knowledge Document",
            status="active",
            created_by=user_id,
        )

        session.add_all([organization, user, document])
        session.commit()

    yield {
        "organization_id": organization_id,
        "user_id": user_id,
        "document_id": document_id,
    }

    # Clean up only records created by this fixture.
    with db_session_factory() as session:
        version_ids = session.scalars(
            select(DocumentVersion.id).where(
                DocumentVersion.document_id == document_id
            )
        ).all()

        if version_ids:
            session.execute(
                delete(DocumentChunkRecord).where(
                    DocumentChunkRecord.document_version_id.in_(version_ids)
                )
            )
            session.execute(
                delete(DocumentExtraction).where(
                    DocumentExtraction.document_version_id.in_(version_ids)
                )
            )
            session.execute(
                delete(IngestionJob).where(
                    IngestionJob.document_version_id.in_(version_ids)
                )
            )

        session.execute(
            delete(DocumentPermission).where(
                DocumentPermission.document_id == document_id
            )
        )
        session.execute(
            delete(AuditLog).where(
                (AuditLog.organization_id == organization_id)
                | (AuditLog.actor_user_id == user_id)
            )
        )
        session.execute(
            delete(DocumentVersion).where(
                DocumentVersion.document_id == document_id
            )
        )
        session.execute(
            delete(Document).where(Document.id == document_id)
        )
        session.execute(
            delete(User).where(User.id == user_id)
        )
        session.execute(
            delete(Organization).where(
                Organization.id == organization_id
            )
        )
        session.commit()
