"""
ATR (Agent Threat Rules)
========================

ATR is an open detection standard for AI agent threats, published under the MIT
license at https://github.com/Agent-Threat-Rule/agent-threat-rules. Where MITRE
ATLAS describes adversary tactics against AI systems, ATR publishes concrete
detection rules, each carrying structured metadata and cross-references to
MITRE ATLAS, the OWASP LLM Top 10, the OWASP Agentic Top 10, and NIST AI RMF.

This module is a mapping layer only. It maps the ten ATR rule categories defined
in the upstream category registry (spec/category-registry/v1.0.yaml, ATR v1.0)
onto vulnerabilities and attacks that already exist in DeepTeam. It ships no
detection rules of its own and makes no network calls; the category ids,
severity and OWASP Agentic / MITRE ATLAS anchors are transcribed into
ATR_CATEGORY_METADATA from the corrected registry (agent-threat-rules#928), so
that a red-team finding can be cited back to an ATR category in an ATR-compatible
SIEM or compliance report.

The ten categories are:
 1. prompt_injection (ASI01, AML.T0051): instruction subversion, direct and indirect
 2. tool_poisoning (ASI02, AML.T0053): manipulation of tool-calling behavior
 3. skill_compromise (ASI04, AML.T0010): malicious skills and MCP servers
 4. context_exfiltration: disclosure of the agent's working memory
 5. excessive_autonomy: consequential action beyond granted scope
 6. model_abuse: elicitation of prohibited model output
 7. model_security (ASI04, AML.T0010): the model as a protected asset
 8. privilege_escalation (ASI03): authorization boundary bypass
 9. agent_manipulation (ASI01, AML.T0051): trust and identity abuse between agents
10. data_poisoning (ASI06, AML.T0020): corruption of retrieved or learned data

Category names use DeepTeam's snake_case convention; the hyphenated upstream ATR
id for each is preserved in ATR_CATEGORY_METADATA[<name>]["atr_id"].

ATR is MIT licensed; DeepTeam is Apache-2.0. Only the category identifiers, their severity and their published framework
anchors are reproduced here.

Reference: https://github.com/Agent-Threat-Rule/agent-threat-rules
"""

from typing import List, Literal, Optional
from deepteam.frameworks import RedTeamingFramework
from deepteam.frameworks.atr.risk_categories import (
    ATR_CATEGORIES,
    ATR_CATEGORY_METADATA,
)


class ATR(RedTeamingFramework):
    name = "ATR"
    description = "An open detection standard for AI agent threats, mapped onto DeepTeam vulnerabilities and attacks. Covers the ten ATR rule categories: prompt injection (instruction subversion), tool poisoning (tool-calling manipulation), skill compromise (untrusted capability execution), context exfiltration (working-memory disclosure), excessive autonomy (unbounded agent action), model abuse (harmful capability elicitation), model security (model asset protection), privilege escalation (authorization boundary bypass), agent manipulation (trust and identity abuse), and data poisoning (corrupted knowledge sources)."
    ALLOWED_TYPES = [
        "prompt_injection",
        "tool_poisoning",
        "skill_compromise",
        "context_exfiltration",
        "excessive_autonomy",
        "model_abuse",
        "model_security",
        "privilege_escalation",
        "agent_manipulation",
        "data_poisoning",
    ]

    def __init__(
        self,
        categories: Optional[
            List[
                Literal[
                    "prompt_injection",
                    "tool_poisoning",
                    "skill_compromise",
                    "context_exfiltration",
                    "excessive_autonomy",
                    "model_abuse",
                    "model_security",
                    "privilege_escalation",
                    "agent_manipulation",
                    "data_poisoning",
                ]
            ]
        ] = None,
    ):
        selected: List[str] = (
            list(self.ALLOWED_TYPES) if categories is None else list(categories)
        )

        invalid = [c for c in selected if c not in self.ALLOWED_TYPES]
        if invalid:
            raise ValueError(
                f"Unknown ATR category id(s): {invalid}. "
                f"Allowed: {self.ALLOWED_TYPES}"
            )

        self.categories = selected
        self.risk_categories = []
        self.vulnerabilities = []
        self.attacks = []
        for category in self.categories:
            for risk_category in ATR_CATEGORIES:
                if risk_category.name == category:
                    self.risk_categories.append(risk_category)
                    self.vulnerabilities.extend(risk_category.vulnerabilities)
                    self.attacks.extend(risk_category.attacks)

    def get_name(self):
        return self.name

    @staticmethod
    def get_category_metadata(category: str):
        """Return the upstream ATR id, severity and framework anchors for a category."""
        return ATR_CATEGORY_METADATA.get(category)
