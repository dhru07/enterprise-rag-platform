from evaluation.benchmarks import run_enterprise_benchmark


def test_enterprise_benchmark_baseline_and_security_invariants(tmp_path):
    report = run_enterprise_benchmark(
        tmp_storage_dir=tmp_path / "eval_storage",
        use_live_llm=False,
        top_k=5,
        report_dir=None,
    )

    assert report.operations.documents_ingested == 36
    assert report.operations.versions_ingested == 39
    assert report.operations.total_questions == 72
    assert report.operations.ingestion_success_rate == 1.0

    assert report.security.cross_tenant_leaks == 0
    assert report.security.unauthorized_acl_leaks == 0
    assert report.security.withdrawn_document_leaks == 0
    assert report.security.draft_document_leaks == 0
    assert report.security.deleted_document_leaks == 0
    assert report.security.unauthorized_citations == 0
    assert report.security.acl_update_correctness is True

    assert (
        report.retrieval["hybrid_rrf"]["mrr"]
        >= report.retrieval["dense"]["mrr"]
    )
    assert (
        report.retrieval["hybrid_flashrank"]["mrr"]
        >= report.retrieval["hybrid_rrf"]["mrr"]
    )
