"""
test_bug_fixes.py
=================
Regression tests for the three bugs fixed in this session.

Layer 1 - Static analysis (no server needed, uses AST + source text)
Layer 2 - HTTP integration tests (auto-skipped if server is offline)

Usage:
  .venv\\Scripts\\python.exe test_bug_fixes.py
"""

import ast
import io
import os
import sys
import tokenize
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))

passed = 0
failed = 0
skipped = 0
failures = []


def ok(name):
    global passed
    passed += 1
    print(f"  [PASS] {name}")


def fail(name, reason):
    global failed
    failed += 1
    failures.append((name, reason))
    print(f"  [FAIL] {name}")
    print(f"         {str(reason)[:300]}")


def skip(name, reason=""):
    global skipped
    skipped += 1
    print(f"  [SKIP] {name}" + (f" -- {reason}" if reason else ""))


def read_source(rel_path):
    with open(os.path.join(ROOT, rel_path), "r", encoding="utf-8") as f:
        # Normalize line endings so \r\n doesn't break string searches
        return f.read().replace("\r\n", "\n").replace("\r", "\n")


# =============================================================================
# Layer 1 : Static Analysis
# =============================================================================

print()
print("=" * 65)
print("Layer 1 -- Static Analysis (no server required)")
print("=" * 65)

# ---------------------------------------------------------------------------
# BUG 1 - database.text() must be gone from check_class_usage
# ---------------------------------------------------------------------------
def static_bug1_database_text_removed():
    src = read_source("app.py")
    func_start = src.find("def check_class_usage()")
    assert func_start != -1, "check_class_usage() not found in app.py"
    func_body = src[func_start: func_start + 800]
    assert "database.text(" not in func_body, (
        "database.text() still present in check_class_usage -- "
        "database.text is not exported; this raises AttributeError at runtime."
    )

try:
    static_bug1_database_text_removed()
    ok("BUG1 -- database.text() removed from check_class_usage")
except Exception as e:
    fail("BUG1 -- database.text() removed from check_class_usage", e)


# BUG 1b - replacement must use a valid text() call
def static_bug1_replacement_present():
    src = read_source("app.py")
    func_start = src.find("def check_class_usage()")
    assert func_start != -1
    func_body = src[func_start: func_start + 800]
    assert "sa_text(" in func_body or "text(" in func_body, (
        "Neither sa_text() nor text() found inside check_class_usage -- "
        "the SQL query replacement seems absent."
    )

try:
    static_bug1_replacement_present()
    ok("BUG1 -- sa_text() / text() present as replacement")
except Exception as e:
    fail("BUG1 -- sa_text() / text() present as replacement", e)


# app.py AST parse check (catches SyntaxErrors introduced by any fix)
def static_app_parseable():
    src = read_source("app.py")
    ast.parse(src)

try:
    static_app_parseable()
    ok("BUG1/BUG2 -- app.py AST parse OK")
except SyntaxError as e:
    fail("BUG1/BUG2 -- app.py AST parse OK", f"SyntaxError: {e}")
except Exception as e:
    fail("BUG1/BUG2 -- app.py AST parse OK", e)


# ---------------------------------------------------------------------------
# BUG 2 - indentation of point_coords=coords_tuple
# ---------------------------------------------------------------------------
def static_bug2_bad_indent_gone():
    src = read_source("app.py")
    # The buggy form had exactly 1 leading space on that line
    assert "\n point_coords=coords_tuple" not in src, (
        "BUG2 still present: point_coords=coords_tuple has only 1 leading space; "
        "Python will raise IndentationError when this code runs."
    )

try:
    static_bug2_bad_indent_gone()
    ok("BUG2 -- bad 1-space indent on point_coords is gone")
except Exception as e:
    fail("BUG2 -- bad 1-space indent on point_coords is gone", e)


def static_bug2_correct_indent():
    src = read_source("app.py")
    # After the fix it should have 12 spaces (matching the other kwargs)
    assert "\n            point_coords=coords_tuple" in src, (
        "point_coords=coords_tuple not found with correct 12-space indent."
    )

try:
    static_bug2_correct_indent()
    ok("BUG2 -- point_coords=coords_tuple has correct 12-space indent")
except Exception as e:
    fail("BUG2 -- point_coords=coords_tuple has correct 12-space indent", e)


def static_bug2_tokenize():
    src = read_source("app.py")
    list(tokenize.generate_tokens(io.StringIO(src).readline))

try:
    static_bug2_tokenize()
    ok("BUG2 -- app.py tokenizes without IndentationError")
except (tokenize.TokenizeError, IndentationError) as e:
    fail("BUG2 -- app.py tokenizes without IndentationError", e)
except Exception as e:
    fail("BUG2 -- app.py tokenizes without IndentationError", e)


# ---------------------------------------------------------------------------
# BUG 3 - sug_rows initialized before the inner try block in migrate_db
# ---------------------------------------------------------------------------
def static_bug3_sug_rows_guard():
    src = read_source("database.py")
    func_start = src.find("def migrate_db():")
    assert func_start != -1, "migrate_db() not found in database.py"
    func_body = src[func_start: func_start + 15000]

    init_pos = func_body.find("sug_rows = []")
    try_assign_pos = func_body.find("sug_rows = conn.execute(")

    assert init_pos != -1, (
        "`sug_rows = []` initializer not found inside migrate_db() -- "
        "NameError risk if the inner try raises before assignment."
    )
    assert try_assign_pos == -1 or init_pos < try_assign_pos, (
        "`sug_rows = []` appears AFTER the conn.execute assignment -- "
        "guard is in the wrong order."
    )

try:
    static_bug3_sug_rows_guard()
    ok("BUG3 -- sug_rows = [] guard is present and before try block")
except Exception as e:
    fail("BUG3 -- sug_rows = [] guard is present and before try block", e)


def static_db_parseable():
    src = read_source("database.py")
    ast.parse(src)

try:
    static_db_parseable()
    ok("BUG3 -- database.py AST parse OK")
except SyntaxError as e:
    fail("BUG3 -- database.py AST parse OK", f"SyntaxError: {e}")
except Exception as e:
    fail("BUG3 -- database.py AST parse OK", e)


# =============================================================================
# Layer 2 : HTTP Integration Tests
# =============================================================================

print()
print("=" * 65)
print("Layer 2 -- HTTP Integration Tests (server must be running)")
print("=" * 65)

BASE_URL = "http://127.0.0.1:5000"


def server_online():
    try:
        import requests as _req
        return _req.get(f"{BASE_URL}/api/settings", timeout=2).status_code == 200
    except Exception:
        return False


try:
    import requests
    _has_requests = True
except ImportError:
    _has_requests = False

if not _has_requests or not server_online():
    reason = "requests not installed" if not _has_requests else "server offline"
    for t in [
        "BUG1 -- /api/checkClassUsage unknown label -> count=0",
        "BUG1 -- /api/checkClassUsage empty label -> success=False",
        "BUG1 -- /api/checkClassUsage no Content-Type -> no 500",
        "BUG1 -- /api/checkClassUsage existing label -> success=True",
    ]:
        skip(t, reason)
else:
    # ---- unknown label ----
    def http_unknown_label():
        r = requests.post(
            f"{BASE_URL}/api/checkClassUsage",
            json={"label_name": "__nonexistent_label_xyz_9999__"},
            timeout=5,
        )
        assert r.status_code == 200, f"HTTP {r.status_code}"
        d = r.json()
        assert d.get("success") is True, f"Got: {d}"
        assert isinstance(d.get("usage_count"), int), f"usage_count not int: {d}"
        assert d["usage_count"] == 0, f"Expected 0, got {d['usage_count']}"

    try:
        http_unknown_label()
        ok("BUG1 -- /api/checkClassUsage unknown label -> count=0")
    except Exception:
        fail("BUG1 -- /api/checkClassUsage unknown label -> count=0", traceback.format_exc())

    # ---- empty label ----
    def http_empty_label():
        r = requests.post(
            f"{BASE_URL}/api/checkClassUsage",
            json={"label_name": ""},
            timeout=5,
        )
        assert r.status_code == 200, f"HTTP {r.status_code}"
        assert r.json().get("success") is False, f"Expected success=False: {r.json()}"

    try:
        http_empty_label()
        ok("BUG1 -- /api/checkClassUsage empty label -> success=False")
    except Exception:
        fail("BUG1 -- /api/checkClassUsage empty label -> success=False", traceback.format_exc())

    # ---- no Content-Type (raw POST, no JSON) ----
    def http_no_content_type():
        r = requests.post(f"{BASE_URL}/api/checkClassUsage", timeout=5)
        # Flask returns 415 when Content-Type is not application/json.
        # 400/415 are both fine. 500 means the server crashed -- that's the bug.
        assert r.status_code != 500, (
            f"Server returned 500 for missing Content-Type -- "
            f"likely an unhandled AttributeError or crash. Body: {r.text[:200]}"
        )
        assert r.status_code in (200, 400, 415), f"Unexpected HTTP {r.status_code}"

    try:
        http_no_content_type()
        ok("BUG1 -- /api/checkClassUsage no Content-Type -> no 500")
    except Exception:
        fail("BUG1 -- /api/checkClassUsage no Content-Type -> no 500", traceback.format_exc())

    # ---- existing class label ----
    def http_existing_label():
        classes = requests.get(f"{BASE_URL}/listClasses", timeout=5).json().get("labels", [])
        if not classes:
            skip("BUG1 -- /api/checkClassUsage existing label -> success=True", "no classes in DB")
            return
        # labels is a plain list of strings
        label_name = classes[0] if isinstance(classes[0], str) else classes[0].get("label_name")
        r = requests.post(
            f"{BASE_URL}/api/checkClassUsage",
            json={"label_name": label_name},
            timeout=5,
        )
        assert r.status_code == 200, f"HTTP {r.status_code}"
        d = r.json()
        assert d.get("success") is True, f"success=False for '{label_name}': {d}"
        assert isinstance(d.get("usage_count"), int)

    try:
        http_existing_label()
        ok("BUG1 -- /api/checkClassUsage existing label -> success=True")
    except Exception:
        fail("BUG1 -- /api/checkClassUsage existing label -> success=True", traceback.format_exc())


# =============================================================================
# Summary
# =============================================================================

print()
print("=" * 65)
print(f"RESULT: {passed} PASSED  |  {failed} FAILED  |  {skipped} SKIPPED")
print("=" * 65)

if failures:
    print()
    print("Failed tests:")
    for name, reason in failures:
        print(f"  [X] {name}")
        short = str(reason).splitlines()
        for line in short[:5]:
            print(f"      {line}")

sys.exit(0 if failed == 0 else 1)
