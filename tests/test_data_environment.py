from types import SimpleNamespace

from evariste.services import data_environment as de


def test_connection_strings_give_host_and_database_but_no_password() -> None:
    ado = de.parse_connection("Server=tcp:db.database.windows.net,1433;Database=AUTHDB_TEST;User Id=a;Password=secret;")
    assert ado == {"engine": "sqlserver", "host": "db.database.windows.net", "database": "AUTHDB_TEST"}
    url = de.parse_connection("postgresql://acme:pw@db.acme.example:5432/acme_prod?sslmode=require")
    assert url == {"engine": "postgres", "host": "db.acme.example", "database": "acme_prod"}
    assert de.parse_connection("https://api.example.com") is None
    assert "secret" not in str(ado) and "pw" not in str(url)


def test_kinds_are_guessed_from_name_and_host() -> None:
    assert de.guess_kind("ConnectionStrings__Company", {"engine": "sqlserver", "host": "x.net", "database": "TESTCOMPANY"}) == "test"
    assert de.guess_kind("DATABASE_URL", {"engine": "postgres", "host": "localhost", "database": "app"}) == "local"
    assert de.guess_kind("DATABASE_URL", {"engine": "postgres", "host": "db.acme.example", "database": "acme"}) == "production"


SOURCES = [
    {"service": "acme-backend", "repo": "o/acme-backend", "var": "ConnectionStrings__Login",
     "engine": "sqlserver", "host": "x.net", "database": "AUTHDB", "kind": "production",
     "source": "detected", "role": ""},
    {"service": "acme-backend", "repo": "o/acme-backend", "var": "ConnectionStrings__Company",
     "engine": "sqlserver", "host": "x.net", "database": "COMPANYDB", "kind": "production",
     "source": "detected", "role": ""},
]


def test_a_brief_without_a_model_still_names_the_test_databases() -> None:
    plan = de._fallback_plan(
        "For login use authdb_test and for company testcompany. Ask for migrations on prod db in chat.",
        SOURCES)
    kinds = {r["match"].lower(): r["kind"] for r in plan["sources"]}
    assert kinds["authdb_test"] == "test" and kinds["testcompany"] == "test"
    assert plan["migrations"] == "ask"


def test_brief_fills_columns_even_when_secrets_are_empty() -> None:
    """Save and apply must show the databases the team named, with no sealed secrets yet."""
    plan = de._fallback_plan(
        "Use, for the sake of development, AUTHDB, to retrieve the users, "
        "And, for testing migrations, we should use TESTCOMPANY. Same SQL instance.",
        [])
    kinds = {r["match"].upper(): r["kind"] for r in plan["sources"]}
    assert kinds["AUTHDB"] == "test"  # development → test for Live
    assert kinds["TESTCOMPANY"] == "test"
    assert plan["same_instance"] is True
    viewed = de.sources_for_view([], plan)
    assert {s["database"] for s in viewed} >= {"AUTHDB", "TESTCOMPANY"}
    assert all(s["source"] == "brief" for s in viewed)


def test_brief_fuzzy_match_reclassifies_existing_secret() -> None:
    plan = de._fallback_plan(
        "Company data is TESTCOMPANY on the test instance.",
        SOURCES)
    out = de.apply_plan(SOURCES, plan)
    company = next(s for s in out if "Company" in s["var"])
    assert company["kind"] == "test" and company["source"] == "brief"


def test_service_on_production_with_its_test_accounts() -> None:
    sources = [{"service": "acme-backend", "repo": "o/acme-backend", "var": "DATABASE_URL",
                "engine": "postgres", "host": "db.acme.example", "database": "acme", "kind": "production",
                "source": "detected", "role": ""}]
    plan = de._fallback_plan("Acme uses the production DB; sign in with the test accounts that live on prod.", sources)
    assert de.apply_plan(sources, plan)[0]["kind"] == "production"
    assert "test accounts" in plan["accounts"]


def test_prefix_pattern_matches_company_databases() -> None:
    assert de._rule_hits("TENANT*", {"database": "TENANT_ACME", "var": "", "service": "", "role": ""})
    assert not de._rule_hits("TENANT*", {"database": "AUTHTENANT", "var": "", "service": "", "role": ""})
    plan = de._fallback_plan(
        "Production uses AUTHDB for users and all company databases starting with TENANT. "
        "Test is the same SQL instance.",
        SOURCES)
    assert plan["same_instance"] is True
    assert any(r["match"].upper() == "TENANT*" and r["kind"] == "production" for r in plan["sources"])


def test_the_chat_is_told_to_ask_before_a_migration_on_production() -> None:
    row = SimpleNamespace(brief="Acme uses prod.", plan={
        "summary": "Acme uses prod.", "migrations": "ask", "accounts": "", "rules": [],
        "seen": [{"service": "acme-backend", "var": "DATABASE_URL", "engine": "postgres",
                  "host": "db", "database": "acme", "kind": "production"}]})
    store = SimpleNamespace(test_db=SimpleNamespace(get=lambda t, p: row))
    text = de.prompt_block(store, "t", "p")
    assert "ask the user in this chat" in text and "acme (production)" in text
    empty = SimpleNamespace(test_db=SimpleNamespace(get=lambda t, p: SimpleNamespace(brief=None, plan=None)))
    assert de.prompt_block(empty, "t", "p") == ""
