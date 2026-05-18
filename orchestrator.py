"""
orchestrator.py - Procurement Orchestrator Agent.

Implements the ReAct (Reason + Act) pattern with hierarchical delegation.
The orchestrator decomposes procurement queries into subtasks, delegates
to specialist agents, and synthesises a final recommendation.

This mirrors real agentic patterns used in forward-deployed AI projects:
managing state across multiple LLM calls, handling tool failures gracefully,
and producing auditable reasoning traces.
"""

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import vertexai
from vertexai.generative_models import GenerativeModel, GenerationConfig, Tool, FunctionDeclaration

logger = logging.getLogger(__name__)


class AgentStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass
class ProcurementContext:
    """Shared state passed between agents."""
    query: str
    product: str = ""
    quantity: int = 0
    delivery_location: str = ""
    budget_ngn: Optional[float] = None
    supplier_results: list[dict] = field(default_factory=list)
    pricing_results: list[dict] = field(default_factory=list)
    compliance_results: dict = field(default_factory=dict)
    agent_traces: list[dict] = field(default_factory=list)

    def add_trace(self, agent: str, action: str, result: Any):
        self.agent_traces.append({"agent": agent, "action": action, "result": result})


@dataclass
class AgentResult:
    agent_name: str
    status: AgentStatus
    output: dict
    reasoning: str
    tool_calls: list[dict] = field(default_factory=list)


class BaseAgent:
    """Base class for all procurement agents."""

    def __init__(self, name: str, project: str, model: str = "gemini-1.5-flash"):
        self.name = name
        vertexai.init(project=project)
        self.model = GenerativeModel(
            model_name=model,
            system_instruction=self._system_prompt(),
        )
        self.config = GenerationConfig(temperature=0.1, max_output_tokens=1024)

    def _system_prompt(self) -> str:
        raise NotImplementedError

    def run(self, context: ProcurementContext) -> AgentResult:
        raise NotImplementedError

    def _call(self, prompt: str) -> str:
        response = self.model.generate_content(prompt, generation_config=self.config)
        return response.text


class SupplierResearchAgent(BaseAgent):
    """Finds and normalises supplier data for a given product."""

    def _system_prompt(self) -> str:
        return (
            "You are a pharmaceutical supplier research agent. Given a product and quantity, "
            "identify available suppliers, their product specs, availability, and delivery timelines. "
            "Always verify NAFDAC registration where applicable. "
            "Return structured JSON only."
        )

    def run(self, context: ProcurementContext) -> AgentResult:
        # In production: call real supplier APIs, scrape catalogues
        # Here: simulate with structured LLM generation
        prompt = f"""Find suppliers for:
Product: {context.product}
Quantity: {context.quantity} units
Delivery location: {context.delivery_location}

Return JSON array of suppliers with: name, unit_price_ngn, stock_available, delivery_days, nafdac_reg, contact."""

        output_text = self._call(prompt)
        try:
            suppliers = self._parse_json(output_text)
        except Exception:
            suppliers = []

        context.supplier_results = suppliers if isinstance(suppliers, list) else []
        context.add_trace(self.name, "supplier_search", f"Found {len(context.supplier_results)} suppliers")

        return AgentResult(
            agent_name=self.name,
            status=AgentStatus.DONE,
            output={"suppliers": context.supplier_results},
            reasoning=f"Identified {len(context.supplier_results)} potential suppliers",
        )

    def _parse_json(self, text: str) -> Any:
        text = text.strip()
        if "```" in text:
            text = text.split("```")[1].lstrip("json").strip()
        return json.loads(text)


class PricingAnalysisAgent(BaseAgent):
    """Analyses and compares pricing across suppliers."""

    def _system_prompt(self) -> str:
        return (
            "You are a procurement pricing analyst. Compare supplier pricing including "
            "unit costs, volume discounts, shipping, and total landed cost. "
            "Identify the best value option. Return structured JSON."
        )

    def run(self, context: ProcurementContext) -> AgentResult:
        if not context.supplier_results:
            return AgentResult(
                agent_name=self.name,
                status=AgentStatus.FAILED,
                output={},
                reasoning="No suppliers to analyse",
            )

        prompt = f"""Analyse pricing for {context.quantity} units of {context.product}.

Suppliers:
{json.dumps(context.supplier_results, indent=2)}

Budget constraint: {context.budget_ngn or 'none'} NGN

Return JSON with: ranked_suppliers (by value), total_cost_ngn per supplier, savings_vs_highest_cost, recommendation."""

        output_text = self._call(prompt)
        try:
            analysis = json.loads(output_text.strip().split("```")[1].lstrip("json")) if "```" in output_text else json.loads(output_text)
        except Exception:
            analysis = {"raw": output_text}

        context.pricing_results = analysis
        context.add_trace(self.name, "pricing_analysis", "Pricing ranked")

        return AgentResult(
            agent_name=self.name,
            status=AgentStatus.DONE,
            output=analysis,
            reasoning="Pricing analysis complete",
        )


class ComplianceAgent(BaseAgent):
    """Validates suppliers against regulatory requirements."""

    def _system_prompt(self) -> str:
        return (
            "You are a pharmaceutical compliance agent. Validate suppliers against "
            "NAFDAC, ISO, and other relevant certifications. Flag any compliance risks. "
            "Return structured JSON."
        )

    def run(self, context: ProcurementContext) -> AgentResult:
        supplier_names = [s.get("name", "") for s in context.supplier_results]

        prompt = f"""Check compliance for these pharmaceutical suppliers: {supplier_names}

For each supplier assess:
- NAFDAC registration status
- Good Manufacturing Practice (GMP) certification
- Any known regulatory issues

Return JSON: {{supplier_name: {{nafdac: bool, gmp: bool, risk_level: low|medium|high, notes: str}}}}"""

        output_text = self._call(prompt)
        compliance = {"raw": output_text}
        context.compliance_results = compliance
        context.add_trace(self.name, "compliance_check", f"Checked {len(supplier_names)} suppliers")

        return AgentResult(
            agent_name=self.name,
            status=AgentStatus.DONE,
            output=compliance,
            reasoning=f"Compliance checked for {len(supplier_names)} suppliers",
        )


class DecisionSynthesisAgent(BaseAgent):
    """Synthesises all agent outputs into a final procurement recommendation."""

    def _system_prompt(self) -> str:
        return (
            "You are a senior procurement decision maker. Given supplier research, pricing analysis, "
            "and compliance data, produce a clear, justified procurement recommendation. "
            "Be specific about trade-offs. Return structured JSON."
        )

    def run(self, context: ProcurementContext) -> AgentResult:
        prompt = f"""Make a procurement recommendation for:
Query: {context.query}

Supplier research: {json.dumps(context.supplier_results[:3], indent=2)}
Pricing analysis: {json.dumps(context.pricing_results, indent=2)}
Compliance: {json.dumps(context.compliance_results, indent=2)}

Return JSON:
{{
  "recommended_supplier": str,
  "unit_price_ngn": float,
  "total_cost_ngn": float,
  "delivery_days": int,
  "confidence": float,
  "key_reasons": [str],
  "risks": [str],
  "alternatives": [{{name, total_cost_ngn, reason_not_top}}]
}}"""

        output_text = self._call(prompt)
        try:
            recommendation = json.loads(output_text.strip().split("```")[1].lstrip("json")) if "```" in output_text else json.loads(output_text)
        except Exception:
            recommendation = {"raw_recommendation": output_text}

        return AgentResult(
            agent_name=self.name,
            status=AgentStatus.DONE,
            output=recommendation,
            reasoning="Final recommendation synthesised",
        )


class ProcurementOrchestrator:
    """
    Orchestrator: coordinates all specialist agents using ReAct pattern.

    Flow:
    1. Parse query → extract product, quantity, location
    2. Run SupplierResearch + ComplianceCheck in parallel (conceptually)
    3. Run PricingAnalysis on results
    4. Run DecisionSynthesis for final recommendation
    5. Return full trace + recommendation
    """

    def __init__(self, project: str):
        self.project = project
        self.supplier_agent = SupplierResearchAgent("supplier_research", project)
        self.pricing_agent = PricingAnalysisAgent("pricing_analysis", project)
        self.compliance_agent = ComplianceAgent("compliance_check", project)
        self.synthesis_agent = DecisionSynthesisAgent("decision_synthesis", project)

    def run(self, query: str) -> dict:
        logger.info(f"Orchestrating procurement query: {query}")
        context = self._parse_query(query)

        # Step 1: Research
        logger.info("Step 1: Supplier research")
        self.supplier_agent.run(context)

        # Step 2: Compliance (parallel with pricing in production)
        logger.info("Step 2: Compliance check")
        self.compliance_agent.run(context)

        # Step 3: Pricing
        logger.info("Step 3: Pricing analysis")
        self.pricing_agent.run(context)

        # Step 4: Synthesis
        logger.info("Step 4: Decision synthesis")
        recommendation = self.synthesis_agent.run(context)

        return {
            "recommendation": recommendation.output,
            "agent_traces": context.agent_traces,
            "query": query,
        }

    def _parse_query(self, query: str) -> ProcurementContext:
        # In production: use NER / structured extraction
        return ProcurementContext(
            query=query,
            product=query,  # Simplified; real version extracts entities
            quantity=1000,
            delivery_location="Lagos, Nigeria",
        )


if __name__ == "__main__":
    import os
    orchestrator = ProcurementOrchestrator(project=os.environ["GCP_PROJECT"])
    result = orchestrator.run("Find best supplier for Amoxicillin 500mg, 10000 units, Lagos delivery")
    print(json.dumps(result, indent=2))
