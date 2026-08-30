"""Extract structured financial metrics from the indexed filing.

This is the same retrieval pipeline as qa.py, but with a fixed query and a
typed result instead of prose.
"""

from pydantic import BaseModel, Field


class FinancialMetrics(BaseModel):
    """One company-year of figures, in millions of USD as reported."""

    revenue: int | None = Field(None, description="Total net sales, in millions")
    cost_of_sales: int | None = Field(None, description="Total cost of sales, in millions")
    gross_margin: int | None = Field(None, description="Gross margin, in millions")
    operating_income: int | None = Field(None, description="Operating income, in millions")
    net_income: int | None = Field(None, description="Net income, in millions")
    research_and_development: int | None = Field(None, description="R&D expense, in millions")
    eps_basic: float | None = Field(None, description="Basic earnings per share, in dollars")
    eps_diluted: float | None = Field(None, description="Diluted earnings per share, in dollars")


from llm.openai_client import complete_structured
from rag.qa import build_prompt
from vectorstore.chroma_store import search

EXTRACTION_SYSTEM_PROMPT = """You extract financial metrics from annual report excerpts.

Use ONLY the context provided. Copy figures exactly as they appear - do not
calculate, sum, or convert them. The tables are stated in millions; record the
number as printed.

If a metric does not appear in the context, return null for it. Never guess.
"""

EXTRACTION_QUERY = (
    "consolidated statements of operations total net sales cost of sales "
    "gross margin operating income net income earnings per share"
)


def extract_metrics(collection, llm_client, model, company, year, n_results=10):
    """Pull one company-year of metrics out of the indexed filing."""
    results = search(
        collection,
        EXTRACTION_QUERY,
        n_results=n_results,
        where={"company": company},
    )
    prompt = build_prompt(results, "Extract the financial metrics from this filing.")
    return complete_structured(
        llm_client, model, EXTRACTION_SYSTEM_PROMPT, prompt, FinancialMetrics
    )
