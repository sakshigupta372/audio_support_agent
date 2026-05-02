"""
Tests for the LLM Agent and RAG knowledge base.

Covers:
- The 16-document seed knowledge base ingests correctly.
- ``_rag_search`` returns relevant documents for representative queries.
- ``_rag_search`` handles edge cases (no collection, empty query).
- ``process_query`` falls back to RAG-only mode when no LLM is configured.
- Cleanup releases resources.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.llm.agent import BaseAgent, CustomerSupportAgent


# ---------------------------------------------------------------------------
# Base contract
# ---------------------------------------------------------------------------


class TestBaseAgent:
    def test_base_agent_is_abstract(self):
        with pytest.raises(TypeError):
            BaseAgent()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# Knowledge base setup
# ---------------------------------------------------------------------------


class TestKnowledgeBaseSetup:
    @pytest.mark.asyncio
    async def test_setup_ingests_sixteen_documents(self, patch_chroma_path):
        agent = CustomerSupportAgent({})
        await agent._setup_knowledge_base()
        assert agent.collection.count() == 16

    @pytest.mark.asyncio
    async def test_setup_is_idempotent(self, patch_chroma_path):
        agent = CustomerSupportAgent({})
        await agent._setup_knowledge_base()
        first = agent.collection.count()

        # Call again on a fresh agent that points at the same on-disk DB.
        agent2 = CustomerSupportAgent({})
        await agent2._setup_knowledge_base()
        assert agent2.collection.count() == first  # no duplication

    @pytest.mark.asyncio
    async def test_seed_documents_cover_required_categories(self, patch_chroma_path):
        agent = CustomerSupportAgent({})
        docs = agent._get_customer_support_documents()
        categories = {d["category"] for d in docs}
        # The assignment guide promises coverage of these areas.
        for required in [
            "returns",
            "shipping",
            "support",
            "warranty",
            "payment",
            "account",
            "products",
        ]:
            assert required in categories, f"missing category: {required}"
        assert len(docs) == 16


# ---------------------------------------------------------------------------
# RAG search – behavior with the real knowledge base (no LLM needed)
# ---------------------------------------------------------------------------


@pytest.fixture
async def initialized_agent(patch_chroma_path):
    """A CustomerSupportAgent with knowledge base loaded but no LLM."""
    agent = CustomerSupportAgent({})  # no API key -> RAG-only mode
    await agent.initialize()
    yield agent
    await agent.cleanup()


class TestRAGSearch:
    @pytest.mark.asyncio
    async def test_search_returns_string(self, initialized_agent):
        result = await initialized_agent._rag_search("What is your return policy?")
        assert isinstance(result, str)
        assert result, "search must not return an empty string for a clear query"

    @pytest.mark.asyncio
    async def test_returns_policy_document_for_returns_query(self, initialized_agent):
        result = await initialized_agent._rag_search("How do I return a product?")
        lowered = result.lower()
        assert "return" in lowered
        # Title formatting is part of the contract checked by kb_test.py.
        assert "**" in result

    @pytest.mark.asyncio
    async def test_returns_shipping_doc_for_shipping_query(self, initialized_agent):
        result = await initialized_agent._rag_search("How long does shipping take?")
        assert "shipping" in result.lower()

    @pytest.mark.asyncio
    async def test_returns_payment_doc_for_payment_query(self, initialized_agent):
        result = await initialized_agent._rag_search("What payment methods do you accept?")
        assert "payment" in result.lower() or "credit card" in result.lower()

    @pytest.mark.asyncio
    async def test_search_includes_category_metadata(self, initialized_agent):
        result = await initialized_agent._rag_search("warranty information")
        assert "Category:" in result

    @pytest.mark.asyncio
    async def test_search_when_collection_is_missing(self):
        """If the agent was never initialized, the search must degrade
        gracefully instead of raising."""
        agent = CustomerSupportAgent({})
        # No collection attribute → graceful message.
        result = await agent._rag_search("any query")
        assert "not available" in result.lower()

    @pytest.mark.asyncio
    async def test_search_handles_query_errors(self, initialized_agent):
        broken = MagicMock()
        broken.query.side_effect = RuntimeError("db down")
        initialized_agent.collection = broken

        result = await initialized_agent._rag_search("test")
        assert result.lower().startswith("error")


# ---------------------------------------------------------------------------
# process_query – RAG-only fallback path
# ---------------------------------------------------------------------------


class TestProcessQueryRAGOnly:
    """When no LLM is configured, ``process_query`` should return
    something useful by leaning on RAG directly."""

    @pytest.mark.asyncio
    async def test_returns_rag_answer_when_no_llm(self, initialized_agent):
        # The fixture already runs in RAG-only mode (no API key in test env).
        assert initialized_agent.agent_executor is None

        reply = await initialized_agent.process_query("What is your return policy?")
        assert "Based on our knowledge base" in reply
        assert "return" in reply.lower()

    @pytest.mark.asyncio
    async def test_raises_when_not_initialized(self):
        agent = CustomerSupportAgent({})
        with pytest.raises(RuntimeError, match="not initialized"):
            await agent.process_query("hi")


# ---------------------------------------------------------------------------
# process_query – ReAct agent path (mocked LLM)
# ---------------------------------------------------------------------------


class TestProcessQueryWithLLM:
    @pytest.mark.asyncio
    async def test_uses_agent_executor_when_available(self, patch_chroma_path):
        agent = CustomerSupportAgent({})
        await agent._setup_knowledge_base()

        # Pretend an LLM was configured by attaching a fake executor.
        fake_executor = MagicMock()
        fake_executor.ainvoke = AsyncMock(return_value={"output": "Mocked reply."})
        agent.agent_executor = fake_executor
        agent.is_initialized = True

        reply = await agent.process_query("Anything")
        assert reply == "Mocked reply."
        fake_executor.ainvoke.assert_awaited_once_with({"input": "Anything"})

    @pytest.mark.asyncio
    async def test_falls_back_to_rag_when_executor_throws(self, patch_chroma_path):
        agent = CustomerSupportAgent({})
        await agent._setup_knowledge_base()

        fake_executor = MagicMock()
        fake_executor.ainvoke = AsyncMock(side_effect=RuntimeError("api down"))
        agent.agent_executor = fake_executor
        agent.is_initialized = True

        reply = await agent.process_query("How do I track my order?")
        # Should still produce a useful response from the knowledge base.
        assert reply
        assert "track" in reply.lower() or "order" in reply.lower() or "knowledge" in reply.lower()


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------


class TestCleanup:
    @pytest.mark.asyncio
    async def test_cleanup_resets_llm_and_executor(self, patch_chroma_path):
        agent = CustomerSupportAgent({})
        await agent._setup_knowledge_base()
        agent.is_initialized = True
        agent.agent_executor = MagicMock()
        agent.llm = MagicMock()

        await agent.cleanup()

        assert agent.llm is None
        assert agent.agent_executor is None
        assert agent.is_initialized is False
