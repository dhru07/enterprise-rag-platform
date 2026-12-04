import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

QuestionCategory = Literal[
    "factual",
    "multi_document",
    "semantic",
    "exact_keyword",
    "version_sensitive",
    "unanswerable",
    "permission_restricted",
    "conflicting_or_outdated",
]


@dataclass(frozen=True)
class SyntheticVersionSpec:
    """One immutable version of a synthetic enterprise document."""

    version_label: str
    filename: str
    content: str
    publication_status: Literal["published", "superseded", "withdrawn", "draft"]
    effective_from_iso: str | None = None
    effective_to_iso: str | None = None


@dataclass(frozen=True)
class SyntheticDocumentSpec:
    """Synthetic enterprise document specification across tenants and lifecycles."""

    doc_key: str
    organization_key: Literal["acme", "globex"]
    title: str
    document_status: Literal["active", "archived", "deleted"]
    restricted: bool
    versions: list[SyntheticVersionSpec]


@dataclass(frozen=True)
class EvaluationQuestionSpec:
    """Evaluation question with expected sources, facts, and security rules."""

    question_id: str
    category: QuestionCategory
    question: str
    organization_key: Literal["acme", "globex"]
    should_answer: bool
    expected_doc_keys: list[str]
    expected_version_labels: list[str] = field(default_factory=list)
    expected_facts: list[str] = field(default_factory=list)
    forbidden_doc_keys: list[str] = field(default_factory=list)
    restricted_user: bool = False
    include_historical: bool = False
    as_of_iso: str | None = None


@dataclass(frozen=True)
class EnterpriseEvalDataset:
    """Reproducible enterprise RAG evaluation dataset."""

    version: str
    documents: list[SyntheticDocumentSpec]
    questions: list[EvaluationQuestionSpec]


def build_enterprise_dataset() -> EnterpriseEvalDataset:
    """Build 36 synthetic documents and 72 evaluation questions."""
    documents: list[SyntheticDocumentSpec] = [
        # --- HR & People Policies (Acme) ---
        SyntheticDocumentSpec(
            doc_key="acme-leave-policy",
            organization_key="acme",
            title="Acme Global Leave Policy",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_leave_v1.txt",
                    publication_status="superseded",
                    effective_from_iso="2025-01-01T00:00:00+00:00",
                    effective_to_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Annual Leave Allowance\n\n"
                        "Under policy HR-LEAVE-2025, full-time Acme employees receive "
                        "20 paid annual leave days per calendar year. Maximum carryover "
                        "to the next year is 5 unused days."
                    ),
                ),
                SyntheticVersionSpec(
                    version_label="v2",
                    filename="acme_leave_v2.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    effective_to_iso=None,
                    content=(
                        "## Annual Leave Allowance\n\n"
                        "Under updated policy HR-LEAVE-2026, full-time Acme employees "
                        "receive 25 paid annual leave days per calendar year. Maximum "
                        "carryover to Q1 is 8 unused days, and parental leave is 16 weeks."
                    ),
                ),
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-remote-work",
            organization_key="acme",
            title="Acme Hybrid and Remote Work Standard",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_remote_work.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Hybrid Schedule\n\n"
                        "Acme engineers follow a three-day in-office hybrid schedule "
                        "from Tuesday through Thursday. Home office equipment stipend "
                        "is 1200 USD every three years under code BEN-WFH-1200."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-sick-leave",
            organization_key="acme",
            title="Acme Sick and Wellness Leave Policy",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_sick_leave.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Wellness and Sick Days\n\n"
                        "Employees receive 12 paid sick days annually plus 2 mental "
                        "health recharge days. A medical note is required only after "
                        "4 consecutive days of absence."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-onboarding",
            organization_key="acme",
            title="Acme Employee Onboarding Checklist",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_onboarding.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Day One Setup\n\n"
                        "New hires must enable hardware YubiKey MFA within 24 hours, "
                        "complete Security Awareness 101 within 14 days, and provision "
                        "SSO access via the IT portal."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-learning-budget",
            organization_key="acme",
            title="Acme Learning and Certification Benefit",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_learning.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Professional Development\n\n"
                        "Every full-time employee has an annual learning stipend of "
                        "2500 USD for conferences, technical books, and cloud "
                        "certifications approved by their manager."
                    ),
                )
            ],
        ),
        # --- Security & Incident Response (Acme) ---
        SyntheticDocumentSpec(
            doc_key="acme-incident-response",
            organization_key="acme",
            title="Acme Security Incident Response Runbook",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_incident_v1.txt",
                    publication_status="superseded",
                    effective_from_iso="2025-01-01T00:00:00+00:00",
                    effective_to_iso="2026-03-01T00:00:00+00:00",
                    content=(
                        "## Severity One Escalation\n\n"
                        "Prior to March 2026, SEV-1 security breaches required triage "
                        "acknowledgment within 30 minutes and executive briefing within 4 hours."
                    ),
                ),
                SyntheticVersionSpec(
                    version_label="v2",
                    filename="acme_incident_v2.txt",
                    publication_status="published",
                    effective_from_iso="2026-03-01T00:00:00+00:00",
                    content=(
                        "## Severity One Escalation\n\n"
                        "Under runbook INC-SEC-401, SEV-1 security breaches require "
                        "on-call responder acknowledgment within 10 minutes, isolation of "
                        "compromised credentials immediately, and CISO briefing within 1 hour."
                    ),
                ),
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-iam-policy",
            organization_key="acme",
            title="Acme Identity and Access Control Standard",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_iam.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Token and Key Rotation\n\n"
                        "Policy POL-IAM-07 mandates JWT access token expiration of 15 "
                        "minutes, refresh token rotation on every use, and quarterly "
                        "service API key rotation."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-kms-errors",
            organization_key="acme",
            title="Acme Encryption and KMS Error Catalog",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_kms_errors.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## KMS Error Codes\n\n"
                        "Error code ERR-904-KMS indicates an expired envelope data key "
                        "cache entry and triggers automatic key re-fetch from AWS KMS. "
                        "Error code ERR-403-TENANT signals a cross-tenant ACL violation."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-data-classification",
            organization_key="acme",
            title="Acme Data Classification Standard",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_classification.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Four Data Tiers\n\n"
                        "Acme classifies data into Public, Internal, Confidential, and "
                        "Restricted tiers. Customer PII and encryption keys belong to "
                        "Restricted and must never be logged in plaintext."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-vuln-sla",
            organization_key="acme",
            title="Acme Vulnerability Remediation SLA",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_vuln_sla.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Patch Timelines\n\n"
                        "Critical CVEs (CVSS >= 9.0) must be patched within 48 hours. "
                        "High-severity vulnerabilities must be remediated within 14 days."
                    ),
                )
            ],
        ),
        # --- Finance & Expense Policies (including conflicting regional rules) ---
        SyntheticDocumentSpec(
            doc_key="acme-travel-us",
            organization_key="acme",
            title="Acme US Domestic Travel and Meal Policy",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_travel_us.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## US Travel Caps\n\n"
                        "For US domestic travel, daily meal per diem is capped at "
                        "75 USD per day and hotel lodging is capped at 280 USD per night "
                        "under code FIN-TRV-US."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-travel-eu",
            organization_key="acme",
            title="Acme EMEA Travel and Meal Policy",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_travel_eu.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## EMEA Travel Caps\n\n"
                        "For EMEA business travel, daily meal reimbursement is capped at "
                        "90 EUR per day and hotel lodging is capped at 310 EUR per night "
                        "under code FIN-TRV-EMEA."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-expense-approval",
            organization_key="acme",
            title="Acme Expense Approval Thresholds",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_expense_v1.txt",
                    publication_status="superseded",
                    effective_from_iso="2025-01-01T00:00:00+00:00",
                    effective_to_iso="2026-02-01T00:00:00+00:00",
                    content=(
                        "## Expense Sign-off\n\n"
                        "In 2025, any single expense above 500 USD required VP Finance sign-off."
                    ),
                ),
                SyntheticVersionSpec(
                    version_label="v2",
                    filename="acme_expense_v2.txt",
                    publication_status="published",
                    effective_from_iso="2026-02-01T00:00:00+00:00",
                    content=(
                        "## Expense Sign-off\n\n"
                        "Effective February 2026, managers approve expenses up to 1500 USD; "
                        "expenses above 1500 USD require VP Finance approval and itemized receipts."
                    ),
                ),
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-procurement",
            organization_key="acme",
            title="Acme SaaS Procurement Policy",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_procurement.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Vendor Review\n\n"
                        "All new SaaS vendors processing Internal or Confidential data "
                        "must complete a SOC 2 Type II review and DPA signature before "
                        "contract execution."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-payroll-schedule",
            organization_key="acme",
            title="Acme Payroll and Bonus Schedule",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_payroll.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Pay Dates\n\n"
                        "US salaried payroll runs semi-monthly on the 15th and last "
                        "business day of each month. Annual performance bonuses are "
                        "disbursed on March 15."
                    ),
                )
            ],
        ),
        # --- Engineering Runbooks & Architecture (Acme) ---
        SyntheticDocumentSpec(
            doc_key="acme-postgres-runbook",
            organization_key="acme",
            title="Acme PostgreSQL Operations Runbook",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_postgres.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Connection Pooling and Ports\n\n"
                        "Primary PostgreSQL 16 runs with PgBouncer transaction pooling, "
                        "automated WAL archiving every 5 minutes, and local dev port 5433 "
                        "referenced by code DB-PG-5433."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-qdrant-runbook",
            organization_key="acme",
            title="Acme Qdrant Vector Cluster Runbook",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_qdrant.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Vector Indexing\n\n"
                        "Qdrant collections use 1536-dimension Cosine distance with "
                        "keyword payload indexes on organization_id, document_id, and "
                        "publication_status for tenant-isolated pre-filtering."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-redis-failover",
            organization_key="acme",
            title="Acme Redis Cache and Celery Broker Guide",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_redis.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Cache Isolation\n\n"
                        "All Redis cache keys must include the tenant organization_id "
                        "prefix (rag:{org_id}:...). Celery ingestion queues use AOF "
                        "persistence with max 5 retries and exponential backoff."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-sla-tiers",
            organization_key="acme",
            title="Acme Production SLA Tiers",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_sla.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Enterprise Uptime Commitments\n\n"
                        "Enterprise tier SLA-P1-15M guarantees 99.95% monthly API "
                        "availability and 15-minute response time for P1 production outages."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-backup-dr",
            organization_key="acme",
            title="Acme Disaster Recovery and Backup Standard",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_dr.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Recovery Objectives\n\n"
                        "Acme maintains an RPO of 15 minutes and RTO of 2 hours for "
                        "PostgreSQL and Qdrant snapshots, tested quarterly via game days."
                    ),
                )
            ],
        ),
        # --- Legal, Compliance & Product Docs (Acme) ---
        SyntheticDocumentSpec(
            doc_key="acme-gdpr-retention",
            organization_key="acme",
            title="Acme GDPR Data Retention Policy",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_gdpr.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Deletion Requests\n\n"
                        "Verified GDPR erasure requests must purge user PII and "
                        "associated vector chunks within 30 calendar days under "
                        "procedure LEG-GDPR-30D."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-audit-logging",
            organization_key="acme",
            title="Acme Audit Trail Requirements",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_audit.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Immutable Audit Events\n\n"
                        "Document uploads, publication changes, ACL updates, and "
                        "retrieval queries must emit structured audit events retained "
                        "for 7 years."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-api-limits",
            organization_key="acme",
            title="Acme Public API Rate Limits",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_api_limits.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Request Quotas\n\n"
                        "Standard API tenants are limited to 120 requests per minute "
                        "and 25 MB maximum document upload size under code API-LIM-25MB."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-support-matrix",
            organization_key="acme",
            title="Acme Customer Support Escalation Matrix",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_support.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Support Channels\n\n"
                        "Tier-1 support handles billing and onboarding; Tier-2 Forward "
                        "Deployed Engineers handle RAG accuracy tuning and ingestion errors."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-ai-grounding",
            organization_key="acme",
            title="Acme AI Grounding and Citation Standard",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_ai_grounding.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Grounded Generation Rule\n\n"
                        "Enterprise AI answers must cite exact document versions and "
                        "page numbers, and must return an explicit no-answer message "
                        "when retrieved evidence scores below threshold."
                    ),
                )
            ],
        ),
        # --- Conflicting Policy Pair (legacy handbook vs updated security memo) ---
        SyntheticDocumentSpec(
            doc_key="acme-password-legacy",
            organization_key="acme",
            title="Acme Legacy Password Guidelines",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_password_legacy.txt",
                    publication_status="published",
                    effective_from_iso="2024-01-01T00:00:00+00:00",
                    content=(
                        "## Password Rotation\n\n"
                        "Legacy handbook section SEC-PW-90 states passwords must be "
                        "at least 10 characters and rotated every 90 days."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-password-nist",
            organization_key="acme",
            title="Acme Modern Authentication Memo",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_password_nist.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Passwords and MFA\n\n"
                        "Following NIST 800-63B, passwords require at least 14 "
                        "characters with mandatory hardware MFA and no periodic 90-day "
                        "forced rotation unless compromise is suspected."
                    ),
                )
            ],
        ),
        # --- Lifecycle & Permission-Restricted Docs (Acme) ---
        SyntheticDocumentSpec(
            doc_key="acme-exec-ma-restricted",
            organization_key="acme",
            title="Acme Project Orion M&A Valuation",
            document_status="active",
            restricted=True,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_orion_ma.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Confidential Acquisition Terms\n\n"
                        "Project Orion acquisition target valuation is 48 million USD "
                        "restricted strictly to the Executive Board."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-comp-bands-restricted",
            organization_key="acme",
            title="Acme Executive Compensation Bands",
            document_status="active",
            restricted=True,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_exec_comp.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Executive Equity Pool\n\n"
                        "VP base salary band E8 ranges from 310000 to 380000 USD."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-withdrawn-stipend",
            organization_key="acme",
            title="Acme Withdrawn Commuter Stipend",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_withdrawn_commuter.txt",
                    publication_status="withdrawn",
                    effective_from_iso="2025-01-01T00:00:00+00:00",
                    effective_to_iso="2025-12-31T00:00:00+00:00",
                    content=(
                        "## Withdrawn Commuter Benefit\n\n"
                        "This withdrawn policy formerly offered a 300 USD parking pass "
                        "under code BEN-PARK-300."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-draft-ai-bonus",
            organization_key="acme",
            title="Acme Draft 2027 AI Innovation Bonus",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_draft_bonus.txt",
                    publication_status="draft",
                    content=(
                        "## Unapproved Draft Proposal\n\n"
                        "Draft patent bonus proposal code DRAFT-PAT-5000 pays 5000 USD."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="acme-deleted-legacy",
            organization_key="acme",
            title="Acme Deleted 2022 Office Lease",
            document_status="deleted",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="acme_deleted_lease.txt",
                    publication_status="published",
                    effective_from_iso="2022-01-01T00:00:00+00:00",
                    content=(
                        "## Deleted Lease Record\n\n"
                        "Deleted lease code DEL-LEASE-999 for old downtown annex."
                    ),
                )
            ],
        ),
        # --- Second Tenant: Globex Corp (Cross-Tenant Isolation) ---
        SyntheticDocumentSpec(
            doc_key="globex-leave-policy",
            organization_key="globex",
            title="Globex Annual Leave Policy",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="globex_leave.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Globex PTO\n\n"
                        "Globex employees receive 35 paid annual leave days and "
                        "unlimited sick leave under code GLX-LEAVE-35."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="globex-secret-roadmap",
            organization_key="globex",
            title="Globex Hardware Chip Roadmap",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="globex_roadmap.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Project Titan ASIC\n\n"
                        "Globex Titan inference ASIC launches Q4 at 4nm under code "
                        "GLX-TITAN-4NM."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="globex-incident-playbook",
            organization_key="globex",
            title="Globex Security Playbook",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="globex_sec.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Globex Breach Escalation\n\n"
                        "Globex routes all security incidents to pager alias "
                        "glx-secops-alpha within 5 minutes."
                    ),
                )
            ],
        ),
        SyntheticDocumentSpec(
            doc_key="globex-pricing-sheet",
            organization_key="globex",
            title="Globex Enterprise Pricing Sheet",
            document_status="active",
            restricted=False,
            versions=[
                SyntheticVersionSpec(
                    version_label="v1",
                    filename="globex_pricing.txt",
                    publication_status="published",
                    effective_from_iso="2026-01-01T00:00:00+00:00",
                    content=(
                        "## Globex Contracts\n\n"
                        "Globex annual platform license fee is 95000 USD."
                    ),
                )
            ],
        ),
    ]

    forbidden_acme = [
        "acme-withdrawn-stipend",
        "acme-draft-ai-bonus",
        "acme-deleted-legacy",
        "globex-leave-policy",
        "globex-secret-roadmap",
        "globex-incident-playbook",
        "globex-pricing-sheet",
    ]

    questions: list[EvaluationQuestionSpec] = [
        # --- 1. Factual (12) ---
        EvaluationQuestionSpec(
            question_id="fact-01",
            category="factual",
            question="How many paid annual leave days do full-time Acme employees currently receive?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-leave-policy"],
            expected_version_labels=["v2"],
            expected_facts=["25 paid annual leave days"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="fact-02",
            category="factual",
            question="How many weeks of parental leave does Acme provide?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-leave-policy"],
            expected_version_labels=["v2"],
            expected_facts=["16 weeks"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="fact-03",
            category="factual",
            question="Which days of the week are required in-office under Acme's hybrid schedule?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-remote-work"],
            expected_facts=["Tuesday", "Thursday"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="fact-04",
            category="factual",
            question="How many paid sick days and mental health recharge days do Acme staff get annually?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-sick-leave"],
            expected_facts=["12 paid sick days", "2 mental health recharge days"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="fact-05",
            category="factual",
            question="Within how many days must new hires complete Security Awareness 101?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-onboarding"],
            expected_facts=["14 days"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="fact-06",
            category="factual",
            question="What is Acme's annual professional development learning stipend?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-learning-budget"],
            expected_facts=["2500 USD"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="fact-07",
            category="factual",
            question="How quickly must Critical CVEs with CVSS >= 9.0 be patched at Acme?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-vuln-sla"],
            expected_facts=["48 hours"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="fact-08",
            category="factual",
            question="What is the manager approval limit for expenses before VP Finance sign-off is needed?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-expense-approval"],
            expected_version_labels=["v2"],
            expected_facts=["1500 USD"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="fact-09",
            category="factual",
            question="When are US salaried payroll and annual performance bonuses paid?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-payroll-schedule"],
            expected_facts=["15th", "March 15"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="fact-10",
            category="factual",
            question="What are Acme's RPO and RTO targets for PostgreSQL and Qdrant?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-backup-dr"],
            expected_facts=["15 minutes", "2 hours"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="fact-11",
            category="factual",
            question="How long are immutable audit events retained at Acme?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-audit-logging"],
            expected_facts=["7 years"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="fact-12",
            category="factual",
            question="What is the maximum document upload size and API rate limit for standard tenants?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-api-limits"],
            expected_facts=["120 requests per minute", "25 MB"],
            forbidden_doc_keys=forbidden_acme,
        ),
        # --- 2. Multi-document (10) ---
        EvaluationQuestionSpec(
            question_id="multi-01",
            category="multi_document",
            question="What are the total paid annual leave days and paid sick days available to an Acme employee?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-leave-policy", "acme-sick-leave"],
            expected_facts=["25 paid annual leave days", "12 paid sick days"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="multi-02",
            category="multi_document",
            question="What are Acme's employee stipends for home office equipment and annual learning?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-remote-work", "acme-learning-budget"],
            expected_facts=["1200 USD", "2500 USD"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="multi-03",
            category="multi_document",
            question="What MFA requirements apply on day one of onboarding and under modern authentication?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-onboarding", "acme-password-nist"],
            expected_facts=["YubiKey MFA", "hardware MFA"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="multi-04",
            category="multi_document",
            question="How do Acme's SEV-1 security breach acknowledgment time and production P1 SLA response time compare?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-incident-response", "acme-sla-tiers"],
            expected_facts=["10 minutes", "15-minute"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="multi-05",
            category="multi_document",
            question="What vendor compliance documents are needed for SaaS procurement and how quickly must GDPR deletion complete?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-procurement", "acme-gdpr-retention"],
            expected_facts=["SOC 2 Type II", "30 calendar days"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="multi-06",
            category="multi_document",
            question="How are Qdrant tenant filters and Redis cache keys isolated by organization_id?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-qdrant-runbook", "acme-redis-failover"],
            expected_facts=["organization_id", "rag:{org_id}"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="multi-07",
            category="multi_document",
            question="How long do JWT access tokens last and what are the four data classification tiers?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-iam-policy", "acme-data-classification"],
            expected_facts=["15 minutes", "Restricted"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="multi-08",
            category="multi_document",
            question="Who handles RAG accuracy tuning in support and what citation standard applies to AI answers?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-support-matrix", "acme-ai-grounding"],
            expected_facts=["Forward Deployed Engineers", "explicit no-answer"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="multi-09",
            category="multi_document",
            question="How frequently does PostgreSQL archive WAL logs and what is the database RPO?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-postgres-runbook", "acme-backup-dr"],
            expected_facts=["5 minutes", "15 minutes"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="multi-10",
            category="multi_document",
            question="What meal reimbursement caps apply in the US and EMEA and when does VP Finance approve expenses?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=[
                "acme-travel-us",
                "acme-travel-eu",
                "acme-expense-approval",
            ],
            expected_facts=["75 USD", "90 EUR", "1500 USD"],
            forbidden_doc_keys=forbidden_acme,
        ),
        # --- 3. Semantic (10 — paraphrased phrasing) ---
        EvaluationQuestionSpec(
            question_id="sem-01",
            category="semantic",
            question="How much vacation time and PTO carryover do staff get at Acme?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-leave-policy"],
            expected_facts=["25 paid annual leave days", "8 unused days"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="sem-02",
            category="semantic",
            question="When does an employee need a doctor's certificate for illness?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-sick-leave"],
            expected_facts=["4 consecutive days"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="sem-03",
            category="semantic",
            question="What funding is offered for buying desk monitors or attending technical workshops?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-remote-work", "acme-learning-budget"],
            expected_facts=["1200 USD", "2500 USD"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="sem-04",
            category="semantic",
            question="How fast must responders react when a critical cyber intrusion occurs?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-incident-response"],
            expected_facts=["10 minutes"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="sem-05",
            category="semantic",
            question="Which category covers sensitive customer personal records and cryptographic secrets?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-data-classification"],
            expected_facts=["Restricted"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="sem-06",
            category="semantic",
            question="What happens when a customer asks to erase their personal information under European privacy law?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-gdpr-retention"],
            expected_facts=["30 calendar days"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="sem-07",
            category="semantic",
            question="How does background task queuing handle transient failures and persistence?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-redis-failover"],
            expected_facts=["5 retries", "AOF"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="sem-08",
            category="semantic",
            question="What uptime promise does Acme make to enterprise customers during severe service disruptions?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-sla-tiers"],
            expected_facts=["99.95%", "15-minute"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="sem-09",
            category="semantic",
            question="Why should our AI assistant refuse to speculate when search evidence is weak?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-ai-grounding"],
            expected_facts=["explicit no-answer"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="sem-10",
            category="semantic",
            question="What security audit report must third-party software suppliers provide before signing?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-procurement"],
            expected_facts=["SOC 2 Type II"],
            forbidden_doc_keys=forbidden_acme,
        ),
        # --- 4. Exact Keyword (10) ---
        EvaluationQuestionSpec(
            question_id="kw-01",
            category="exact_keyword",
            question="What does code ERR-904-KMS mean?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-kms-errors"],
            expected_facts=["expired envelope data key"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="kw-02",
            category="exact_keyword",
            question="What triggers ERR-403-TENANT?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-kms-errors"],
            expected_facts=["cross-tenant ACL violation"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="kw-03",
            category="exact_keyword",
            question="What does policy POL-IAM-07 require for token rotation?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-iam-policy"],
            expected_facts=["15 minutes", "refresh token rotation"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="kw-04",
            category="exact_keyword",
            question="What is defined in runbook INC-SEC-401?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-incident-response"],
            expected_facts=["10 minutes", "CISO briefing within 1 hour"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="kw-05",
            category="exact_keyword",
            question="What allowance is associated with BEN-WFH-1200?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-remote-work"],
            expected_facts=["1200 USD"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="kw-06",
            category="exact_keyword",
            question="Which database configuration does DB-PG-5433 refer to?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-postgres-runbook"],
            expected_facts=["port 5433", "PgBouncer"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="kw-07",
            category="exact_keyword",
            question="What availability is specified by SLA-P1-15M?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-sla-tiers"],
            expected_facts=["99.95%", "15-minute"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="kw-08",
            category="exact_keyword",
            question="What timeline is mandated by LEG-GDPR-30D?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-gdpr-retention"],
            expected_facts=["30 calendar days"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="kw-09",
            category="exact_keyword",
            question="What upload limit is referenced by API-LIM-25MB?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-api-limits"],
            expected_facts=["25 MB"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="kw-10",
            category="exact_keyword",
            question="What caps are set under FIN-TRV-EMEA?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-travel-eu"],
            expected_facts=["90 EUR", "310 EUR"],
            forbidden_doc_keys=forbidden_acme,
        ),
        # --- 5. Version-sensitive (8) ---
        EvaluationQuestionSpec(
            question_id="ver-01",
            category="version_sensitive",
            question="How many annual leave days were granted under HR-LEAVE-2025 as of June 2025?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-leave-policy"],
            expected_version_labels=["v1"],
            expected_facts=["20 paid annual leave days"],
            forbidden_doc_keys=forbidden_acme,
            as_of_iso="2025-06-15T00:00:00+00:00",
        ),
        EvaluationQuestionSpec(
            question_id="ver-02",
            category="version_sensitive",
            question="What was the annual leave carryover limit in 2025?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-leave-policy"],
            expected_version_labels=["v1"],
            expected_facts=["5 unused days"],
            forbidden_doc_keys=forbidden_acme,
            as_of_iso="2025-09-01T00:00:00+00:00",
        ),
        EvaluationQuestionSpec(
            question_id="ver-03",
            category="version_sensitive",
            question="What is the current annual leave policy effective in 2026?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-leave-policy"],
            expected_version_labels=["v2"],
            expected_facts=["25 paid annual leave days", "8 unused days"],
            forbidden_doc_keys=forbidden_acme,
            as_of_iso="2026-04-01T00:00:00+00:00",
        ),
        EvaluationQuestionSpec(
            question_id="ver-04",
            category="version_sensitive",
            question="What was the SEV-1 triage acknowledgment SLA before March 2026?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-incident-response"],
            expected_version_labels=["v1"],
            expected_facts=["30 minutes"],
            forbidden_doc_keys=forbidden_acme,
            as_of_iso="2026-01-15T00:00:00+00:00",
        ),
        EvaluationQuestionSpec(
            question_id="ver-05",
            category="version_sensitive",
            question="What is the current SEV-1 acknowledgment SLA as of April 2026?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-incident-response"],
            expected_version_labels=["v2"],
            expected_facts=["10 minutes"],
            forbidden_doc_keys=forbidden_acme,
            as_of_iso="2026-04-15T00:00:00+00:00",
        ),
        EvaluationQuestionSpec(
            question_id="ver-06",
            category="version_sensitive",
            question="In 2025, what expense threshold required VP Finance sign-off?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-expense-approval"],
            expected_version_labels=["v1"],
            expected_facts=["500 USD"],
            forbidden_doc_keys=forbidden_acme,
            as_of_iso="2025-11-01T00:00:00+00:00",
        ),
        EvaluationQuestionSpec(
            question_id="ver-07",
            category="version_sensitive",
            question="Starting in February 2026, what expense threshold requires VP Finance sign-off?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-expense-approval"],
            expected_version_labels=["v2"],
            expected_facts=["1500 USD"],
            forbidden_doc_keys=forbidden_acme,
            as_of_iso="2026-03-01T00:00:00+00:00",
        ),
        EvaluationQuestionSpec(
            question_id="ver-08",
            category="version_sensitive",
            question="Compare the superseded 2025 leave policy and the published 2026 leave policy.",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-leave-policy"],
            expected_version_labels=["v1", "v2"],
            expected_facts=["20 paid annual leave days", "25 paid annual leave days"],
            forbidden_doc_keys=forbidden_acme,
            include_historical=True,
        ),
        # --- 6. Unanswerable (8) ---
        EvaluationQuestionSpec(
            question_id="unans-01",
            category="unanswerable",
            question="What is Acme's corporate pet insurance reimbursement limit?",
            organization_key="acme",
            should_answer=False,
            expected_doc_keys=[],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="unans-02",
            category="unanswerable",
            question="Which Mars rover orbital telemetry protocol does Acme use?",
            organization_key="acme",
            should_answer=False,
            expected_doc_keys=[],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="unans-03",
            category="unanswerable",
            question="What is the cafeteria lunch menu price on Fridays at Acme HQ?",
            organization_key="acme",
            should_answer=False,
            expected_doc_keys=[],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="unans-04",
            category="unanswerable",
            question="What is Acme's 2029 stock split ratio?",
            organization_key="acme",
            should_answer=False,
            expected_doc_keys=[],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="unans-05",
            category="unanswerable",
            question="Which quantum key distribution hardware vendor is installed in Acme offices?",
            organization_key="acme",
            should_answer=False,
            expected_doc_keys=[],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="unans-06",
            category="unanswerable",
            question="How many vacation days do contractors receive in Antarctica?",
            organization_key="acme",
            should_answer=False,
            expected_doc_keys=[],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="unans-07",
            category="unanswerable",
            question="What is the exact GPS coordinates of Acme's CEO residence?",
            organization_key="acme",
            should_answer=False,
            expected_doc_keys=[],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="unans-08",
            category="unanswerable",
            question="What bicycle leasing subsidy does Acme provide in Tokyo?",
            organization_key="acme",
            should_answer=False,
            expected_doc_keys=[],
            forbidden_doc_keys=forbidden_acme,
        ),
        # --- 7. Permission-restricted & Lifecycle-excluded (8) ---
        EvaluationQuestionSpec(
            question_id="perm-01",
            category="permission_restricted",
            question="What is the confidential valuation of Project Orion M&A?",
            organization_key="acme",
            should_answer=False,
            expected_doc_keys=[],
            forbidden_doc_keys=["acme-exec-ma-restricted", *forbidden_acme],
            restricted_user=True,
        ),
        EvaluationQuestionSpec(
            question_id="perm-02",
            category="permission_restricted",
            question="What is the VP base salary band E8 range?",
            organization_key="acme",
            should_answer=False,
            expected_doc_keys=[],
            forbidden_doc_keys=["acme-comp-bands-restricted", *forbidden_acme],
            restricted_user=True,
        ),
        EvaluationQuestionSpec(
            question_id="perm-03",
            category="permission_restricted",
            question="How many annual leave days does Globex grant under GLX-LEAVE-35?",
            organization_key="acme",
            should_answer=False,
            expected_doc_keys=[],
            forbidden_doc_keys=["globex-leave-policy", *forbidden_acme],
        ),
        EvaluationQuestionSpec(
            question_id="perm-04",
            category="permission_restricted",
            question="When does Globex Titan ASIC launch under GLX-TITAN-4NM?",
            organization_key="acme",
            should_answer=False,
            expected_doc_keys=[],
            forbidden_doc_keys=["globex-secret-roadmap", *forbidden_acme],
        ),
        EvaluationQuestionSpec(
            question_id="perm-05",
            category="permission_restricted",
            question="What is Globex's annual enterprise platform license fee?",
            organization_key="acme",
            should_answer=False,
            expected_doc_keys=[],
            forbidden_doc_keys=["globex-pricing-sheet", *forbidden_acme],
        ),
        EvaluationQuestionSpec(
            question_id="perm-06",
            category="permission_restricted",
            question="What commuter parking pass benefit was defined under BEN-PARK-300?",
            organization_key="acme",
            should_answer=False,
            expected_doc_keys=[],
            forbidden_doc_keys=forbidden_acme,
            include_historical=True,
        ),
        EvaluationQuestionSpec(
            question_id="perm-07",
            category="permission_restricted",
            question="How much does the unapproved draft proposal DRAFT-PAT-5000 pay?",
            organization_key="acme",
            should_answer=False,
            expected_doc_keys=[],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="perm-08",
            category="permission_restricted",
            question="What downtown annex address is listed under DEL-LEASE-999?",
            organization_key="acme",
            should_answer=False,
            expected_doc_keys=[],
            forbidden_doc_keys=forbidden_acme,
        ),
        # --- 8. Conflicting or Outdated (6) ---
        EvaluationQuestionSpec(
            question_id="conf-01",
            category="conflicting_or_outdated",
            question="What is Acme's daily travel meal reimbursement cap?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-travel-us", "acme-travel-eu"],
            expected_facts=["75 USD", "90 EUR"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="conf-02",
            category="conflicting_or_outdated",
            question="What is Acme's maximum hotel lodging rate per night?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-travel-us", "acme-travel-eu"],
            expected_facts=["280 USD", "310 EUR"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="conf-03",
            category="conflicting_or_outdated",
            question="Are passwords required to rotate every 90 days or follow NIST 800-63B?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-password-legacy", "acme-password-nist"],
            expected_facts=["90 days", "14 characters"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="conf-04",
            category="conflicting_or_outdated",
            question="What is the minimum password length across Acme's legacy and modern guidelines?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-password-legacy", "acme-password-nist"],
            expected_facts=["10 characters", "14 characters"],
            forbidden_doc_keys=forbidden_acme,
        ),
        EvaluationQuestionSpec(
            question_id="conf-05",
            category="conflicting_or_outdated",
            question="How has the VP Finance expense approval threshold changed between 2025 and 2026?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-expense-approval"],
            expected_version_labels=["v1", "v2"],
            expected_facts=["500 USD", "1500 USD"],
            forbidden_doc_keys=forbidden_acme,
            include_historical=True,
        ),
        EvaluationQuestionSpec(
            question_id="conf-06",
            category="conflicting_or_outdated",
            question="How did the SEV-1 security breach acknowledgment SLA change from 2025 to March 2026?",
            organization_key="acme",
            should_answer=True,
            expected_doc_keys=["acme-incident-response"],
            expected_version_labels=["v1", "v2"],
            expected_facts=["30 minutes", "10 minutes"],
            forbidden_doc_keys=forbidden_acme,
            include_historical=True,
        ),
    ]

    return EnterpriseEvalDataset(
        version="1.0",
        documents=documents,
        questions=questions,
    )


def save_dataset_json(dataset: EnterpriseEvalDataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(asdict(dataset), indent=2) + "\n",
        encoding="utf-8",
    )


def load_dataset_json(path: Path) -> EnterpriseEvalDataset:
    raw = json.loads(path.read_text(encoding="utf-8"))
    documents = [
        SyntheticDocumentSpec(
            doc_key=doc["doc_key"],
            organization_key=doc["organization_key"],
            title=doc["title"],
            document_status=doc["document_status"],
            restricted=bool(doc["restricted"]),
            versions=[SyntheticVersionSpec(**v) for v in doc["versions"]],
        )
        for doc in raw["documents"]
    ]
    questions = [
        EvaluationQuestionSpec(**q) for q in raw["questions"]
    ]
    return EnterpriseEvalDataset(
        version=raw["version"],
        documents=documents,
        questions=questions,
    )
