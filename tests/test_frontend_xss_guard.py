from pathlib import Path
import re
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parent.parent
INDEX_HTML = ROOT / "frontend" / "index.html"
SCRIPT_JS = ROOT / "frontend" / "script.js"
PURIFY_JS = ROOT / "frontend" / "vendor" / "purify.min.js"


def _extract_js_function(source: str, name: str) -> str:
    """Extract a top-level JS function declaration by matching braces."""
    match = re.search(rf"\bfunction\s+{re.escape(name)}\s*\([^)]*\)\s*\{{", source)
    assert match is not None, f"Function {name}() not found in frontend/script.js"

    start = match.start()
    brace_start = source.index("{", start)
    depth = 0
    in_single = False
    in_double = False
    in_template = False
    in_line_comment = False
    in_block_comment = False
    in_regex = False
    in_regex_class = False
    template_expr_depths: list[int] = []
    escaped = False

    def _prev_non_ws(idx: int) -> str:
        j = idx - 1
        while j >= 0 and source[j] in " \t\r\n":
            j -= 1
        return source[j] if j >= 0 else ""

    i = brace_start
    while i < len(source):
        ch = source[i]
        nxt = source[i + 1] if i + 1 < len(source) else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
        elif in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 1
        elif in_regex:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == "[":
                in_regex_class = True
            elif ch == "]":
                in_regex_class = False
            elif ch == "/" and not in_regex_class:
                in_regex = False
        elif in_single:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == "'":
                in_single = False
        elif in_double:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
        elif in_template:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == "$" and nxt == "{":
                template_expr_depths.append(depth)
                depth += 1
                in_template = False
                i += 1
            elif ch == "`":
                in_template = False
        else:
            if ch == "/" and nxt == "/":
                in_line_comment = True
                i += 1
            elif ch == "/" and nxt == "*":
                in_block_comment = True
                i += 1
            elif ch == "/" and _prev_non_ws(i) in "(,=:[!&|?;{}+-*~^%<>":
                in_regex = True
            elif ch == "'":
                in_single = True
            elif ch == '"':
                in_double = True
            elif ch == "`":
                in_template = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if template_expr_depths and depth == template_expr_depths[-1]:
                    template_expr_depths.pop()
                    in_template = True
                elif depth == 0:
                    return source[start : i + 1]
        i += 1

    raise AssertionError(f"Unclosed braces for function {name}()")


def _extract_const(source: str, name: str) -> str:
    match = re.search(rf"^\s*const\s+{re.escape(name)}\s*=\s*[^;]+;", source, re.MULTILINE)
    assert match is not None, f"Constant {name} not found in frontend/script.js"
    return match.group(0)


def _run_node(js_code: str) -> str:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed in this environment")
    proc = subprocess.run(
        [node, "-e", js_code],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"node failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
    return proc.stdout.strip()


def test_dompurify_vendored_and_loaded_before_script():
    assert PURIFY_JS.is_file(), "frontend/vendor/purify.min.js is missing"
    purify_src = PURIFY_JS.read_text(encoding="utf-8")
    assert len(purify_src) > 10_000, "Vendored DOMPurify bundle is unexpectedly small"
    assert "DOMPurify 3.2.6" in purify_src, "Expected pinned DOMPurify 3.2.6 license header"

    html = INDEX_HTML.read_text(encoding="utf-8")
    purify_tag = '<script src="/static/vendor/purify.min.js"></script>'
    script_tag = '<script src="/static/script.js"></script>'
    assert purify_tag in html, "DOMPurify script tag missing in frontend/index.html"
    assert script_tag in html, "script.js tag missing in frontend/index.html"
    assert html.index(purify_tag) < html.index(script_tag), (
        "DOMPurify must load before script.js"
    )


def test_no_inline_delete_file_workspace_handler():
    js = SCRIPT_JS.read_text(encoding="utf-8")
    assert 'onclick="deleteFileWorkspace(' not in js
    assert "onclick='deleteFileWorkspace(" not in js
    add_file_card = _extract_js_function(js, "addFileCard")
    assert "addEventListener" in add_file_card
    assert "deleteFileWorkspace(e, filename, card)" in add_file_card


def test_marked_parse_only_inside_sanitized_render_markdown_with_tables():
    js = SCRIPT_JS.read_text(encoding="utf-8")
    total_calls = len(re.findall(r"\bmarked\.parse\s*\(", js))
    assert total_calls == 1, f"Expected exactly 1 marked.parse() call, found {total_calls}"

    render_fn = _extract_js_function(js, "renderMarkdownWithTables")
    assert "marked.parse(" in render_fn
    assert re.search(r"return\s+sanitizeHtml\s*\(\s*html\s*\)\s*;", render_fn), (
        "renderMarkdownWithTables must return sanitizeHtml(html)"
    )


def test_all_identified_dom_sinks_escape_untrusted_values():
    js = SCRIPT_JS.read_text(encoding="utf-8")

    show_toast = _extract_js_function(js, "showToast")
    assert "toast.innerHTML" not in show_toast
    assert ".textContent = message" in show_toast

    add_file_card = _extract_js_function(js, "addFileCard")
    assert "${escapeHtml(filename)}" in add_file_card
    assert "${escapeHtml(meta.cleanName)}" in add_file_card

    delete_file_ws = _extract_js_function(js, "deleteFileWorkspace")
    assert "${escapeHtml(cleanName)}" in delete_file_ws
    assert "${escapeHtml(filename)}" in delete_file_ws

    track_fn = _extract_js_function(js, "trackIngestionProgress")
    assert "${escapeHtml(filename)}" in track_fn
    assert "${escapeHtml(meta.cleanName)}" in track_fn

    live_stepper = _extract_js_function(js, "renderLiveStepper")
    assert "${escapeHtml(step.title)}" in live_stepper
    assert "${escapeHtml(step.detail)}" in live_stepper

    finalize_stepper = _extract_js_function(js, "finalizeResearchStepper")
    assert "${escapeHtml(step.title)}" in finalize_stepper
    assert "${escapeHtml(step.detail)}" in finalize_stepper

    append_msg = _extract_js_function(js, "appendMessage")
    assert "escapeHtml(text).replace(/\\n/g, '<br>')" in append_msg

    prepare_md = _extract_js_function(js, "prepareMarkdownText")
    assert "sanitizeUrl(cleanUrl)" in prepare_md

    node_insp = _extract_js_function(js, "openKgNodeInspector")
    for expr in (
        "${escapeHtml(node.group)}",
        "${escapeHtml(node.label)}",
        "${escapeHtml(s)}",
        "${escapeHtml(e.predicate)}",
        "${escapeHtml(e.to)}",
        "${escapeHtml(e.from)}",
    ):
        assert expr in node_insp, f"Missing {expr} in openKgNodeInspector"

    edge_insp = _extract_js_function(js, "openKgEdgeInspector")
    for expr in (
        "${escapeHtml(edge.from)}",
        "${escapeHtml(edge.predicate)}",
        "${escapeHtml(edge.to)}",
        "${escapeHtml(edge.source_doc)}",
        "${escapeHtml(edge.snippet)}",
    ):
        assert expr in edge_insp, f"Missing {expr} in openKgEdgeInspector"


def test_escape_html_and_sanitize_url_and_sanitize_html_runtime():
    js = SCRIPT_JS.read_text(encoding="utf-8")
    snippet = "\n".join(
        [
            _extract_const(js, "ALLOWED_SANITIZE_URI_REGEXP"),
            _extract_const(js, "BLOCKED_DATA_URI_ATTRS"),
            _extract_const(js, "_domPurifyHookedInstances"),
            _extract_js_function(js, "escapeHtml"),
            _extract_js_function(js, "sanitizeUrl"),
            _extract_js_function(js, "ensureDomPurifyHooks"),
            _extract_js_function(js, "sanitizeHtml"),
            _extract_js_function(js, "prepareMarkdownText"),
        ]
    )
    runner = f"""
const assert = require('node:assert/strict');
{snippet}

// escapeHtml
assert.equal(
    escapeHtml('<img src=x onerror="alert(1)">'),
    '&lt;img src=x onerror=&quot;alert(1)&quot;&gt;'
);
assert.equal(escapeHtml("a'b&c"), "a&#39;b&amp;c");
assert.equal(escapeHtml(null), "");
assert.equal(escapeHtml(undefined), "");

// sanitizeUrl
assert.equal(sanitizeUrl("javascript:alert(1)"), "");
assert.equal(sanitizeUrl("  JaVa\\tScRiPt:alert(1)"), "");
assert.equal(sanitizeUrl("vbscript:msgbox(1)"), "");
assert.equal(sanitizeUrl("data:text/html,<script>alert(1)</script>"), "");
assert.equal(sanitizeUrl("//evil.com/x.png"), "");
assert.equal(sanitizeUrl("/\\\\evil.com/x.png"), "");
assert.equal(sanitizeUrl("  /\\\\evil.com/x.png"), "");
assert.equal(sanitizeUrl("/storage/uploads/ws_1/a/img.png"), "/storage/uploads/ws_1/a/img.png");
assert.equal(sanitizeUrl("https://example.com"), "https://example.com");
assert.equal(sanitizeUrl("http://example.com/a.png"), "http://example.com/a.png");
assert.equal(sanitizeUrl("media://clip/1"), "media://clip/1");

// prepareMarkdownText neutralizes unsafe image URLs and preserves safe ones
assert.equal(prepareMarkdownText("![x](javascript:alert(1))"), "");
assert.equal(prepareMarkdownText("![x](data:text/html,<script>alert(1)</script>)"), "");
assert.equal(prepareMarkdownText("![x](vbscript:msgbox(1))"), "");
assert.equal(prepareMarkdownText("![x](//evil.com/a.png)"), "");
assert.equal(prepareMarkdownText("![x](/\\\\evil.com/a.png)"), "");
assert.equal(
    prepareMarkdownText("![ok](/storage/uploads/ws_1/a/img.png)"),
    "![ok](/storage/uploads/ws_1/a/img.png)"
);
assert.equal(
    prepareMarkdownText("![ok](https://example.com/a.png)"),
    "![ok](https://example.com/a.png)"
);
assert.equal(
    prepareMarkdownText("![rel](uploads/ws_1/a/img.png)"),
    "![rel](/storage/uploads/ws_1/a/img.png)"
);

// sanitizeHtml registers one-time uponSanitizeAttribute hook and passes strict config
let captured = null;
const registeredHooks = [];
global.DOMPurify = {{
    addHook(name, fn) {{
        registeredHooks.push({{ name, fn }});
    }},
    sanitize(html, cfg) {{
        captured = {{ html, cfg }};
        return "CLEANED";
    }}
}};
assert.equal(sanitizeHtml("<script>alert(1)</script><p>ok</p>"), "CLEANED");
assert.equal(sanitizeHtml("<p>second call</p>"), "CLEANED");
assert.equal(registeredHooks.length, 1);
assert.equal(registeredHooks[0].name, "uponSanitizeAttribute");
const hook = registeredHooks[0].fn;
for (const attrName of ['src', 'href', 'xlink:href', 'action', 'formaction', 'poster']) {{
    for (const badVal of [
        'data:image/svg+xml,<svg onload=alert(1)>',
        '  DaTa\\t:text/html,hi',
        '\\x00data:image/png;base64,AAAA',
    ]) {{
        const data = {{ attrName, attrValue: badVal, keepAttr: true }};
        hook(null, data);
        assert.equal(data.keepAttr, false, `Expected ${{attrName}}=${{badVal}} to be stripped`);
    }}
    const safeData = {{ attrName, attrValue: 'https://example.com/ok.png', keepAttr: true }};
    hook(null, safeData);
    assert.equal(safeData.keepAttr, true);
}}
const relData = {{ attrName: 'src', attrValue: '/storage/uploads/ws_1/a.png', keepAttr: true }};
hook(null, relData);
assert.equal(relData.keepAttr, true);
const nonUriData = {{ attrName: 'alt', attrValue: 'data: caption text', keepAttr: true }};
hook(null, nonUriData);
assert.equal(nonUriData.keepAttr, true);

assert.equal(captured.html, "<p>second call</p>");
assert.ok(captured.cfg.ALLOWED_URI_REGEXP instanceof RegExp);
assert.ok(captured.cfg.ALLOWED_URI_REGEXP.test("https://example.com"));
assert.ok(captured.cfg.ALLOWED_URI_REGEXP.test("http://example.com"));
assert.ok(captured.cfg.ALLOWED_URI_REGEXP.test("media://item/1"));
assert.ok(captured.cfg.ALLOWED_URI_REGEXP.test("/storage/a.png"));
assert.ok(!captured.cfg.ALLOWED_URI_REGEXP.test("//evil.com/a.png"));
assert.ok(!captured.cfg.ALLOWED_URI_REGEXP.test("/\\\\evil.com/a.png"));
assert.ok(!captured.cfg.ALLOWED_URI_REGEXP.test("javascript:alert(1)"));
assert.ok(!captured.cfg.ALLOWED_URI_REGEXP.test("data:text/html,hi"));
assert.deepEqual(captured.cfg.FORBID_TAGS, ['script', 'style', 'iframe', 'object', 'embed', 'form']);
assert.deepEqual(captured.cfg.FORBID_ATTR, ['onerror', 'onload', 'onclick', 'onmouseover', 'onfocus', 'onanimationstart']);

// sanitizeHtml fails closed when DOMPurify is unavailable
delete global.DOMPurify;
assert.equal(sanitizeHtml("<script>x</script>"), "&lt;script&gt;x&lt;/script&gt;");

console.log("OK");
"""
    assert _run_node(runner) == "OK"
