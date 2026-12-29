from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent.parent


def test_active_stream_stepper_steps_is_top_level_and_not_shadowed():
    script = (ROOT / "frontend" / "script.js").read_text(encoding="utf-8")
    declarations = re.findall(r"^\s*(?:let|var|const)\s+activeStreamStepperSteps\b.*$", script, re.MULTILINE)
    assert len(declarations) == 1, f"Expected single top-level declaration, got: {declarations}"
    # Top-level declaration has zero indentation
    assert declarations[0].startswith("let activeStreamStepperSteps = [];")

    # Confirm connectWebSocket() does not declare it locally
    ws_start = script.index("function connectWebSocket()")
    ws_end = script.index("// 1. INITIALIZATION & AUTO-RESET")
    ws_body = script[ws_start:ws_end]
    assert "let activeStreamStepperSteps" not in ws_body


def test_table_css_avoids_six_column_overflow_inside_chat_bubble():
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")

    table_block = re.search(r"\.prose table\s*\{([^}]*)\}", html)
    assert table_block is not None
    assert "min-width: 720px" not in table_block.group(1)

    th_block = re.search(r"\.prose th\s*\{([^}]*)\}", html)
    assert th_block is not None
    assert "white-space: normal" in th_block.group(1)

    td_block = re.search(r"\.prose td\s*\{([^}]*)\}", html)
    assert td_block is not None
    min_width_match = re.search(r"min-width:\s*(\d+)px", td_block.group(1))
    assert min_width_match is not None
    # 6 columns * min_width must fit inside the ~848px chat bubble interior
    assert int(min_width_match.group(1)) * 6 <= 800


def test_deep_research_prompt_grounding_and_token_budget():
    from backend.agent.tools import deep_research_llm, deep_research_prompt

    template = deep_research_prompt.template
    assert "Observed in Workspace Docs" in template
    assert "Recommended — Not in Workspace Docs" in template
    assert "Not documented in provided evidence" in template
    assert "4-5" in template
    assert "900-1,200 words" in template
    assert deep_research_llm.max_tokens == 3072
