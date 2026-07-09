"""
LLM Agent with RAG Tool Integration

This module defines the customer support agent that uses a Language Model
with Retrieval-Augmented Generation (RAG) capabilities.
"""

import os
import logging
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List

# LangChain 1.x moved the classic ReAct agent / Tool / memory APIs into the
# `langchain_classic` package. Fall back to the legacy `langchain.*` paths
# when running on older LangChain (<1.0) installs.
try:
    from langchain_classic.agents import create_react_agent, AgentExecutor
    from langchain_classic.tools import Tool
    from langchain_classic.memory import ConversationBufferMemory
except ImportError:  # pragma: no cover - legacy LangChain (<1.0)
    from langchain.agents import create_react_agent, AgentExecutor
    from langchain.tools import Tool
    from langchain.memory import ConversationBufferMemory

from langchain_core.prompts import PromptTemplate

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """Abstract base class for LLM agents."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.is_initialized = False
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )

    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the agent with LLM and tools."""
        pass

    @abstractmethod
    async def process_query(self, text: str, **kwargs) -> str:
        """Process a text query and return a response."""
        pass

    @abstractmethod
    async def cleanup(self) -> None:
        """Cleanup resources."""
        pass


class CustomerSupportAgent(BaseAgent):
    """
    Customer Support Agent using LangChain ReAct agent with RAG.

    Uses ChromaDB for knowledge retrieval, OpenAI (or any configured LLM)
    for response generation, and a ReAct agent loop to decide when to
    search the knowledge base.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.llm = None
        self.agent = None
        self.agent_executor = None
        self.knowledge_base = None
        self.collection = None
        self.chroma_client = None
        self._kb_lazy_load = bool(self.config.get("lazy_kb_load", False))

    async def initialize(self) -> None:
        """Initialize the LLM, knowledge base, tools, and ReAct agent."""
        try:
            # Initialize LLM
            from langchain_openai import ChatOpenAI

            api_key = self.config.get("api_key") or os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
            model = self.config.get("model", "gpt-3.5-turbo")
            temperature = self.config.get("temperature", 0.7)

            if api_key and api_key not in ("your_llm_api_key_here", "your_openai_api_key_here"):
                self.llm = ChatOpenAI(
                    model=model,
                    temperature=temperature,
                    api_key=api_key
                )
                logger.info(f"LLM initialized: {model}")
            else:
                logger.warning("No valid LLM API key found. Agent will use RAG-only fallback mode.")

            # Set up knowledge base (or defer on low-memory hosts).
            if self._kb_lazy_load:
                logger.info("KB lazy-load enabled; ChromaDB will initialize on first query.")
            else:
                await self._setup_knowledge_base()

            # Build tools and agent
            tools = await self._create_tools()
            await self._create_agent(tools)

            self.is_initialized = True
            logger.info("CustomerSupportAgent initialized successfully.")

        except Exception as e:
            logger.error(f"Agent initialization failed: {e}")
            raise

    async def _setup_knowledge_base(self) -> None:
        """
        Set up ChromaDB knowledge base and ingest predefined documents.
        Skips ingestion if the collection already has data.
        """
        try:
            import chromadb
            import hashlib

            db_path = "./data/chroma_db"
            os.makedirs(db_path, exist_ok=True)

            self.chroma_client = chromadb.PersistentClient(path=db_path)
            collection_name = "customer_support_kb"

            # Re-use existing collection if it already has documents
            try:
                self.collection = self.chroma_client.get_collection(collection_name)
                if self.collection.count() > 0:
                    logger.info(f"Knowledge base already exists with {self.collection.count()} documents.")
                    return
            except Exception:
                self.collection = self.chroma_client.create_collection(
                    name=collection_name,
                    metadata={"description": "Customer support knowledge base"}
                )

            knowledge_documents = self._get_customer_support_documents()
            logger.info(f"Ingesting {len(knowledge_documents)} documents into knowledge base...")

            documents, metadatas, ids = [], [], []
            for i, doc_data in enumerate(knowledge_documents):
                doc_id = f"doc_{i}_{hashlib.md5(doc_data['content'].encode()).hexdigest()[:8]}"
                documents.append(doc_data['content'])
                metadatas.append({
                    'category': doc_data['category'],
                    'title': doc_data['title'],
                    'doc_id': doc_id
                })
                ids.append(doc_id)

            self.collection.add(documents=documents, metadatas=metadatas, ids=ids)
            logger.info(f"Successfully ingested {len(documents)} documents into ChromaDB.")

        except Exception as e:
            logger.error(f"Error setting up knowledge base: {e}")
            raise

    def _get_customer_support_documents(self) -> List[Dict[str, str]]:
        """Predefined customer support knowledge base (do not modify)."""
        return [
            # Return Policy
            {
                "title": "Return Policy Overview",
                "category": "returns",
                "content": "We offer a 30-day return policy for all products purchased from our store. Items must be in original condition with all tags and packaging intact. Returns are processed within 5-7 business days of receiving the returned item. Refunds are issued to the original payment method."
            },
            {
                "title": "Return Process Steps",
                "category": "returns",
                "content": "To initiate a return: 1) Log into your account and go to Order History, 2) Select the order and click 'Return Items', 3) Choose the items to return and reason, 4) Print the prepaid return label, 5) Pack items securely and attach the label, 6) Drop off at any UPS location or schedule pickup."
            },
            {
                "title": "Non-Returnable Items",
                "category": "returns",
                "content": "The following items cannot be returned: personalized or customized products, perishable goods, digital downloads, gift cards, intimate apparel, and items marked as final sale. Health and safety regulations prevent returns of opened cosmetics and personal care items."
            },

            # Shipping Information
            {
                "title": "Shipping Methods and Times",
                "category": "shipping",
                "content": "We offer multiple shipping options: Standard shipping (5-7 business days, free on orders over $50), Express shipping (2-3 business days, $12.99), Next-day shipping (1 business day, $24.99). All orders placed before 2 PM EST ship the same day."
            },
            {
                "title": "International Shipping",
                "category": "shipping",
                "content": "We ship internationally to over 50 countries. International shipping takes 7-14 business days via DHL Express. Shipping costs vary by destination and are calculated at checkout. Customers are responsible for customs fees and import duties. Some restrictions apply to certain products and countries."
            },
            {
                "title": "Order Tracking",
                "category": "shipping",
                "content": "Once your order ships, you'll receive a tracking number via email. Track your package using the tracking number on our website or the carrier's website. You can also track orders by logging into your account and viewing Order History. Tracking updates may take 24 hours to appear."
            },

            # Customer Support
            {
                "title": "Contact Information",
                "category": "support",
                "content": "Customer support is available 24/7 via multiple channels: Phone: 1-800-HELP-NOW (1-800-435-7669), Email: support@company.com, Live chat on our website (available 6 AM - 12 AM EST), or submit a support ticket through your account dashboard."
            },
            {
                "title": "Response Times",
                "category": "support",
                "content": "Our support team response times: Live chat - immediate during business hours, Phone support - average wait time under 3 minutes, Email support - response within 4 hours during business days, Support tickets - response within 24 hours. Premium customers receive priority support with faster response times."
            },

            # Warranty and Technical Support
            {
                "title": "Product Warranty",
                "category": "warranty",
                "content": "All products come with a manufacturer's warranty. Electronics have 1-year warranty covering defects and malfunctions. Apparel and accessories have 90-day warranty against material defects. Warranty claims require proof of purchase and must be initiated within the warranty period."
            },
            {
                "title": "Technical Support",
                "category": "technical",
                "content": "Free technical support is available for all electronic products. Our certified technicians provide assistance with setup, troubleshooting, and software issues. Technical support is available Monday-Friday 8 AM - 8 PM EST via phone or email. We also offer remote assistance for compatible devices."
            },

            # Account and Orders
            {
                "title": "Account Management",
                "category": "account",
                "content": "Manage your account online: Update personal information and addresses, view order history and tracking, manage payment methods, set communication preferences, download invoices and receipts. Account changes may take up to 24 hours to reflect across all systems."
            },
            {
                "title": "Order Modifications",
                "category": "orders",
                "content": "Orders can be modified or canceled within 1 hour of placement if not yet processed. Contact customer service immediately to make changes. Once an order is processed and shipped, it cannot be modified. You can return unwanted items following our return policy."
            },

            # Payment and Billing
            {
                "title": "Payment Methods",
                "category": "payment",
                "content": "We accept all major credit cards (Visa, MasterCard, American Express, Discover), PayPal, Apple Pay, Google Pay, and Buy Now Pay Later options through Klarna and Afterpay. Gift cards and store credit can also be used for purchases. Payment is processed securely using 256-bit SSL encryption."
            },
            {
                "title": "Billing and Invoices",
                "category": "billing",
                "content": "Billing occurs when your order ships. You'll receive an email confirmation with invoice details. Invoices are available in your account under Order History. For business purchases, we can provide detailed invoices with tax information. Contact our billing department for any payment disputes or questions."
            },

            # Product Information
            {
                "title": "Product Availability",
                "category": "products",
                "content": "Product availability is updated in real-time on our website. If an item shows as 'In Stock', it's available for immediate shipping. 'Limited Stock' means fewer than 10 items remaining. 'Pre-order' items will ship on the specified release date. Out of stock items can be added to your wishlist for restock notifications."
            },
            {
                "title": "Size and Fit Guide",
                "category": "products",
                "content": "Each product page includes detailed size charts and fit information. For apparel, we recommend checking measurements against our size guide rather than relying on size labels from other brands. If you're between sizes, we generally recommend sizing up. Our customer service team can provide personalized fit recommendations."
            }
        ]

    def _rag_search_sync(self, query: str) -> str:
        """
        Synchronous ChromaDB search used by LangChain Tool (sync callback).
        Retrieves the top-3 most relevant documents for the given query.
        """
        if not hasattr(self, 'collection') or self.collection is None:
            return "Knowledge base not available. Please ensure the service is properly initialized."

        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=3,
                include=['documents', 'metadatas', 'distances']
            )

            docs = results.get('documents', [[]])[0]
            metas = results.get('metadatas', [[]])[0]

            if not docs:
                return "No relevant information found in the knowledge base for your query."

            formatted_results = []
            for doc, meta in zip(docs, metas):
                formatted_results.append(
                    f"**{meta['title']}** (Category: {meta['category']})\n{doc}"
                )

            return "\n\n---\n\n".join(formatted_results)

        except Exception as e:
            logger.error(f"RAG search error: {e}")
            return f"Error searching knowledge base: {str(e)}"

    async def _rag_search(self, query: str) -> str:
        """
        Async wrapper around _rag_search_sync.
        Used by kb_test.py and as the async Tool coroutine.
        """
        if self.collection is None:
            await self._setup_knowledge_base()
        return self._rag_search_sync(query)

    async def _create_tools(self) -> List[Tool]:
        """Create the list of tools available to the ReAct agent."""
        rag_tool = Tool(
            name="knowledge_search",
            description=(
                "Search the customer support knowledge base for relevant information. "
                "Use this tool to answer questions about returns, shipping, payments, "
                "warranty, account management, order tracking, and product details."
            ),
            func=self._rag_search_sync,
            coroutine=self._rag_search,
        )
        return [rag_tool]

    async def _create_agent(self, tools: List[Tool]) -> None:
        """Create the ReAct agent and executor (skipped if no LLM is configured)."""
        if not self.llm:
            self.agent = None
            self.agent_executor = None
            logger.info("No LLM configured – running in RAG-only fallback mode.")
            return

        prompt_template = """You are a helpful customer support agent for an online store. \
Your goal is to provide accurate, friendly answers to customer questions by searching \
the knowledge base.

You have access to the following tools:
{tools}

Use the following format EXACTLY:

Question: the input question you must answer
Thought: think about what information you need
Action: the action to take, must be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (repeat Thought/Action/Action Input/Observation as needed)
Thought: I now know the final answer
Final Answer: a clear, friendly, and complete answer to the customer's question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""

        prompt = PromptTemplate.from_template(prompt_template)

        self.agent = create_react_agent(self.llm, tools, prompt)
        self.agent_executor = AgentExecutor.from_agent_and_tools(
            agent=self.agent,
            tools=tools,
            verbose=True,
            handle_parsing_errors=True,
            max_iterations=5,
        )
        logger.info("ReAct agent executor created.")

    async def process_query(self, text: str, **kwargs) -> str:
        """
        Process a customer query. Uses the ReAct agent when an LLM is
        configured, otherwise falls back to direct RAG search.
        """
        if not self.is_initialized:
            raise RuntimeError("Agent not initialized. Call initialize() first.")

        try:
            if self.agent_executor:
                result = await self.agent_executor.ainvoke({"input": text})
                return result.get("output", "I'm sorry, I couldn't generate a response.")

            # No LLM configured – pure RAG-only mode.
            return self._format_rag_only_response(await self._rag_search(text))

        except Exception as e:
            # The LLM call itself failed (quota, network, rate-limit, …).
            # Surface the reason so the operator knows the response below is
            # the safety-net answer, not the agent's natural-language reply.
            reason = self._summarize_llm_error(e)
            logger.error(f"process_query failed ({reason}): {e}")
            try:
                rag_results = await self._rag_search(text)
                return self._format_rag_only_response(rag_results, reason=reason)
            except Exception:
                return "I encountered an error processing your request. Please try again or contact support."

    @staticmethod
    def _summarize_llm_error(exc: Exception) -> str:
        """Produce a short, user-safe label for an LLM-side failure."""
        text = str(exc).lower()
        if "insufficient_quota" in text or "exceeded your current quota" in text:
            return "LLM quota exhausted"
        if "rate" in text and "limit" in text:
            return "LLM rate limit"
        if "401" in text or "invalid_api_key" in text or "unauthorized" in text:
            return "LLM authentication failed"
        if "timeout" in text:
            return "LLM timeout"
        return "LLM unavailable"

    @staticmethod
    def _format_rag_only_response(rag_results: str, reason: Optional[str] = None) -> str:
        """Wrap raw RAG hits in a friendly envelope, optionally noting why
        the LLM was bypassed."""
        if rag_results.startswith("No relevant") or rag_results.startswith("Error"):
            return (
                "I'm sorry, I couldn't find relevant information for your query. "
                "Please contact our support team at support@company.com."
            )
        header = "Based on our knowledge base"
        if reason:
            header += f" ({reason} – serving knowledge-base results directly)"
        return f"{header}:\n\n{rag_results}"

    async def cleanup(self) -> None:
        """Release all agent resources."""
        self.llm = None
        self.agent = None
        self.agent_executor = None
        self.is_initialized = False
        logger.info("CustomerSupportAgent cleaned up.")
