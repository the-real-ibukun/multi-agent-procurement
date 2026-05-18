# Multi-Agent Procurement Intelligence System

A multi-agent AI system for pharmaceutical and enterprise procurement, built using Google's Agent Development Kit (ADK). Demonstrates production patterns for agentic workflows deployed in customer environments.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Orchestrator Agent                           │
│              (ReAct pattern + hierarchical delegation)           │
└──────┬──────────────┬───────────────┬──────────────┬────────────┘
       │              │               │              │
  ┌────▼────┐  ┌──────▼──────┐ ┌─────▼─────┐ ┌─────▼─────┐
  │Supplier │  │  Pricing    │ │Compliance │ │ Decision  │
  │Research │  │  Analysis   │ │  Check    │ │ Synthesis │
  │  Agent  │  │    Agent    │ │   Agent   │ │   Agent   │
  └────┬────┘  └──────┬──────┘ └─────┬─────┘ └─────┬─────┘
       │              │               │              │
  ┌────▼──────────────▼───────────────▼──────────────▼────┐
  │              Tool Layer                                │
  │  supplier_api │ pricing_db │ compliance_registry │ llm │
  └───────────────────────────────────────────────────────┘
```

## Agent Roles

| Agent | Responsibility |
|---|---|
| **Orchestrator** | Breaks down procurement queries, delegates subtasks, synthesises final recommendation |
| **Supplier Research** | Queries supplier APIs, scrapes catalogues, normalises product data |
| **Pricing Analysis** | Compares unit costs, volume discounts, currency adjustments |
| **Compliance Check** | Validates suppliers against regulatory registries (NAFDAC, FDA, CE) |
| **Decision Synthesis** | Ranks options, generates structured recommendation with rationale |

## Key Patterns Demonstrated

- **ReAct (Reason + Act)**: Agents reason before each tool call
- **Self-reflection**: Agents check own outputs for consistency before returning
- **Hierarchical delegation**: Orchestrator breaks complex tasks into subtasks
- **State management**: Shared procurement context across agent turns
- **Human-in-the-loop**: Configurable approval gates for high-value orders

## Quick Start

```bash
pip install -r requirements.txt
export GOOGLE_ADK_API_KEY=...
export GCP_PROJECT=...
python main.py --query "Find best supplier for Amoxicillin 500mg, 10000 units, Lagos delivery"
```

## Example Output

```json
{
  "recommendation": {
    "supplier": "HealthBridge Pharma Ltd",
    "unit_price_ngn": 185.00,
    "total_cost_ngn": 1850000,
    "delivery_days": 5,
    "compliance_status": "NAFDAC certified ✅",
    "confidence": 0.91,
    "alternatives": [...]
  },
  "reasoning": "HealthBridge offers 12% lower unit cost than next best option...",
  "agent_trace": [...]
}
```

## Tech Stack

- Google ADK (Agent Development Kit)
- Gemini 1.5 Pro (orchestration reasoning)
- Gemini 1.5 Flash (specialist agents)
- Python 3.11+, FastAPI
- LangGraph (state machine for complex flows)
