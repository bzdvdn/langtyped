from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECIPES = (
    "typed_node",
    "compose_state",
    "agent_state",
    "LangtypedIntegration",
    "HumanInTheLoopMiddleware",
    "langtyped check",
    "ToolCatalog",
    "assistant.mcp",
)


def test_repository_agent_assets_cover_recipes() -> None:
    agents = (ROOT / "AGENTS.md").read_text()
    skill = (ROOT / "skills" / "langtyped" / "SKILL.md").read_text()
    llms = (ROOT / "llms.txt").read_text()
    claude = (ROOT / "CLAUDE.md").read_text()
    assert "AGENTS.md" in claude
    for marker in RECIPES:
        assert marker in agents
        assert marker in skill
        assert marker in llms
    assert "skills/langtyped/SKILL.md" in agents
    assert "docs/en/guide.md" in llms


def test_bilingual_docs_document_mcp_and_agent_scaffold() -> None:
    for lang in ("en", "ru"):
        guide = (ROOT / "docs" / lang / "guide.md").read_text()
        assert "## 15." in guide
        assert "## 16." in guide
        assert "assistant.mcp()" in guide
        assert "tg.mcp(" in guide
        assert "AGENTS.md" in guide
        tour = (ROOT / "docs" / lang / "tour.md").read_text()
        assert "mcp" in tour
        design = (ROOT / "docs" / lang / "design.md").read_text()
        assert "mcp/" in design
        hub = (ROOT / "docs" / lang / "README.md").read_text()
        assert "AGENTS.md" in hub
        assert "llms.txt" in hub
    manifest = (ROOT / "MANIFEST.in").read_text()
    assert "AGENTS.md" in manifest
    assert "llms.txt" in manifest
    assert "skills" in manifest
