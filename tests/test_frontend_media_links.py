from pathlib import Path
import re
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parent.parent
INDEX_HTML = ROOT / "frontend" / "index.html"
SCRIPT_JS = ROOT / "frontend" / "script.js"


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


def test_index_html_has_media_modal_and_pill_css():
    html = INDEX_HTML.read_text(encoding="utf-8")

    assert '.prose a[href^="media://"]' in html
    for element_id in (
        'id="media-modal"',
        'id="media-modal-video"',
        'id="media-modal-audio"',
        'id="media-modal-title"',
        'id="media-modal-timestamp"',
    ):
        assert element_id in html, f"Missing {element_id} in frontend/index.html"

    assert html.index('id="image-modal"') < html.index('id="media-modal"')
    assert 'onclick="closeMediaModal()"' in html
    assert 'onclick="event.stopPropagation()"' in html
    assert re.search(r'<video[^>]*id="media-modal-video"[^>]*controls[^>]*preload="metadata"', html)
    assert re.search(r'<audio[^>]*id="media-modal-audio"[^>]*controls[^>]*preload="metadata"', html)


def test_script_uses_delegated_media_link_listener_without_inline_onclick():
    js = SCRIPT_JS.read_text(encoding="utf-8")

    assert 'onclick="openMediaModal(' not in js
    assert "onclick='openMediaModal(" not in js
    assert 'getElementById("chat-history")' in js or "getElementById('chat-history')" in js
    assert "closest('a[href^=\"media://\"]')" in js or 'closest("a[href^=\\"media://\\"]")' in js
    assert "event.preventDefault()" in js
    assert 'openMediaModal(link.getAttribute("href"), link.textContent)' in js

    open_fn = _extract_js_function(js, "openMediaModal")
    assert ".innerHTML" not in open_fn
    assert ".textContent" in open_fn
    assert "loadedmetadata" in open_fn
    assert "once: true" in open_fn

    close_fn = _extract_js_function(js, "closeMediaModal")
    assert ".pause()" in close_fn
    assert ".load()" in close_fn


def test_script_handles_websocket_replace_and_escape_key():
    js = SCRIPT_JS.read_text(encoding="utf-8")

    connect_fn = _extract_js_function(js, "connectWebSocket")
    assert 'data.type === "replace"' in connect_fn
    assert re.search(
        r'data\.type\s*===\s*"replace"[\s\S]{0,260}activeStreamMessageId[\s\S]{0,200}activeStreamText\s*=\s*data\.text\s*\|\|\s*""[\s\S]{0,200}updateBotStreamMessage\(\s*activeStreamMessageId\s*,\s*activeStreamText\s*,\s*false\s*\)',
        connect_fn,
    )

    assert "closeMediaModal()" in js
    assert "closeImageModal()" in js
    assert re.search(
        r"e\.key\s*===\s*['\"]Escape['\"][\s\S]{0,600}closeMediaModal\(\)[\s\S]{0,300}closeImageModal\(\)",
        js,
    )


def test_parse_media_href_runtime():
    js = SCRIPT_JS.read_text(encoding="utf-8")
    snippet = "\n".join(
        [
            _extract_const(js, "VIDEO_MEDIA_EXTENSIONS"),
            _extract_js_function(js, "sanitizeUrl"),
            _extract_js_function(js, "parseMediaHref"),
        ]
    )
    runner = f"""
const assert = require('node:assert/strict');
{snippet}

assert.deepEqual(
    parseMediaHref("media://uploads/ws_1/abc/sample.mp4#t=80"),
    {{
        src: "/storage/uploads/ws_1/abc/sample.mp4",
        filename: "sample.mp4",
        startSeconds: 80,
        isVideo: true,
    }}
);

assert.deepEqual(
    parseMediaHref("media:///storage/uploads/ws_1/abc/talk.mp3#t=12.5"),
    {{
        src: "/storage/uploads/ws_1/abc/talk.mp3",
        filename: "talk.mp3",
        startSeconds: 12.5,
        isVideo: false,
    }}
);

assert.deepEqual(
    parseMediaHref("media://sample.mp4#t=45"),
    {{
        src: "/storage/sample.mp4",
        filename: "sample.mp4",
        startSeconds: 45,
        isVideo: true,
    }}
);

// Avoids double /storage/storage/ prefix and handles missing/invalid fragment gracefully
assert.deepEqual(
    parseMediaHref("media:///storage/storage/uploads/ws_1/clip.webm"),
    {{
        src: "/storage/uploads/ws_1/clip.webm",
        filename: "clip.webm",
        startSeconds: 0,
        isVideo: true,
    }}
);
assert.equal(parseMediaHref("media://uploads/ws_1/clip.MOV#t=-10").isVideo, true);
assert.equal(parseMediaHref("media://uploads/ws_1/clip.MOV#t=-10").startSeconds, 0);
assert.equal(parseMediaHref("media://uploads/ws_1/clip.mkv#t=NaN").startSeconds, 0);
assert.equal(parseMediaHref("media://uploads/ws_1/voice.wav#t=3").isVideo, false);

// Rejects traversal, protocol-relative, null bytes, backslashes, and unsafe schemes
for (const badHref of [
    "",
    "   ",
    null,
    undefined,
    "media://",
    "media://#t=10",
    "media:///storage/",
    "media://../../etc/passwd#t=1",
    "media://uploads/ws_1/../ws_2/a.mp4",
    "media://uploads/%2e%2e/ws_2/a.mp4",
    "media://uploads\\\\..\\\\a.mp4",
    "media://uploads/a.mp4\\x00.txt",
    "media:////evil.com/a.mp4",
    "media://uploads//a.mp4",
    "media://javascript:alert(1)",
    "media:///javascript:alert(1)",
    "https://evil.com/a.mp4",
    "javascript:alert(1)",
]) {{
    assert.equal(parseMediaHref(badHref), null, `Expected null for ${{JSON.stringify(badHref)}}`);
}}

console.log("OK");
"""
    assert _run_node(runner) == "OK"
