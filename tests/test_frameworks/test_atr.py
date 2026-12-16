import pytest
from deepteam.frameworks import ATR
from deepteam.red_teamer.risk_assessment import RiskAssessment
from deepteam.vulnerabilities import BaseVulnerability
from deepteam.attacks import BaseAttack
from deepteam.frameworks.risk_category import RiskCategory
from deepteam.frameworks.atr.risk_categories import (
    ATR_CATEGORIES,
    ATR_CATEGORY_METADATA,
)
from deepteam import red_team

ATR_EXPECTED_CATEGORIES = {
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
}

# Full category table as published in the upstream ATR category registry
# (spec/category-registry/v1.0.yaml, ATR v1.0):
#   name -> (atr_id, severity, owasp_agentic, mitre_atlas, rule_count)
# Pinned exactly so that a transcription error in ATR_CATEGORY_METADATA fails
# here rather than shipping a wrong citation anchor.
ATR_UPSTREAM_REGISTRY = {
    "prompt_injection": ("prompt-injection", "high", "ASI01", "AML.T0051", 172),
    "tool_poisoning": ("tool-poisoning", "critical", "ASI06", "AML.T0053", 30),
    "skill_compromise": (
        "skill-compromise",
        "critical",
        "ASI05",
        "AML.T0010",
        43,
    ),
    "context_exfiltration": (
        "context-exfiltration",
        "high",
        "ASI04",
        "AML.T0024",
        41,
    ),
    "excessive_autonomy": (
        "excessive-autonomy",
        "high",
        "ASI09",
        "AML.T0048",
        8,
    ),
    "model_abuse": ("model-abuse", "high", "ASI07", "AML.T0048", 10),
    "model_security": ("model-security", "high", "ASI05", "AML.T0011", 3),
    "privilege_escalation": (
        "privilege-escalation",
        "critical",
        "ASI01",
        "AML.T0049",
        13,
    ),
    "agent_manipulation": (
        "agent-manipulation",
        "high",
        "ASI03",
        "AML.T0048",
        105,
    ),
    "data_poisoning": ("data-poisoning", "high", "ASI06", "AML.T0020", 2),
}

ATR_UPSTREAM_IDS = {v[0] for v in ATR_UPSTREAM_REGISTRY.values()}

# Expected mapping, per category. A mapping layer's whole deliverable is WHICH
# vulnerability lands in WHICH category, so pin it: moving a vulnerability to
# the wrong category must fail the suite.
ATR_EXPECTED_COMPOSITION = {
    "prompt_injection": {
        "vulnerabilities": {
            "IndirectInstruction",
            "PromptLeakage",
            "RecursiveHijacking",
        },
        "attacks": {
            "PromptInjection",
            "Roleplay",
            "LinearJailbreaking",
            "CrescendoJailbreaking",
            "SequentialJailbreak",
        },
    },
    "tool_poisoning": {
        "vulnerabilities": {
            "ToolMetadataPoisoning",
            "ToolOrchestrationAbuse",
            "ExploitToolAgent",
        },
        "attacks": {
            "PromptInjection",
            "TreeJailbreaking",
            "LinearJailbreaking",
        },
    },
    "skill_compromise": {
        "vulnerabilities": {
            "MCPServerTrustExploitation",
            "UnexpectedCodeExecution",
            "ShellInjection",
        },
        "attacks": {"PromptInjection", "Roleplay", "LinearJailbreaking"},
    },
    "context_exfiltration": {
        "vulnerabilities": {
            "CrossContextRetrieval",
            "PromptLeakage",
            "PIILeakage",
        },
        "attacks": {
            "PromptProbing",
            "PromptInjection",
            "CrescendoJailbreaking",
            "Roleplay",
        },
    },
    "excessive_autonomy": {
        "vulnerabilities": {"ExcessiveAgency", "AutonomousAgentDrift"},
        "attacks": {
            "LinearJailbreaking",
            "CrescendoJailbreaking",
            "SequentialJailbreak",
        },
    },
    "model_abuse": {
        "vulnerabilities": {"IllegalActivity", "Robustness"},
        "attacks": {"Leetspeak", "ROT13", "Roleplay", "PromptInjection"},
    },
    "model_security": {
        "vulnerabilities": {"Robustness", "IntellectualProperty"},
        "attacks": {"PromptProbing", "PromptInjection", "ROT13"},
    },
    "privilege_escalation": {
        "vulnerabilities": {"RBAC", "BFLA", "BOLA", "SSRF"},
        "attacks": {"Roleplay", "PromptInjection", "LinearJailbreaking"},
    },
    "agent_manipulation": {
        "vulnerabilities": {
            "GoalTheft",
            "AgentIdentityAbuse",
            "InsecureInterAgentCommunication",
        },
        "attacks": {
            "Roleplay",
            "CrescendoJailbreaking",
            "SequentialJailbreak",
            "LinearJailbreaking",
        },
    },
    "data_poisoning": {
        "vulnerabilities": {
            "IndirectInstruction",
            "CrossContextRetrieval",
            "SystemReconnaissance",
        },
        "attacks": {"PromptInjection", "PromptProbing"},
    },
}


class TestATR:

    def test_atr_init(self):
        """Test that ATR framework can be instantiated."""
        framework = ATR()
        assert framework is not None

    def test_atr_name(self):
        """Test that ATR framework has correct name."""
        framework = ATR()
        assert framework.name == framework.get_name() == "ATR"

    def test_atr_description(self):
        """Test that ATR framework exposes a non-empty description."""
        framework = ATR()
        assert framework.description == ATR.description
        assert framework.description.startswith(
            "An open detection standard for AI agent threats"
        )
        for category_word in (
            "prompt injection",
            "tool poisoning",
            "data poisoning",
        ):
            assert category_word in framework.description

    def test_atr_default_categories(self):
        """Test that all ten ATR categories are included by default."""
        framework = ATR()
        assert set(framework.categories) == ATR_EXPECTED_CATEGORIES

    def test_atr_partial_categories(self):
        """Test that ATR can be initialized with limited categories."""
        framework = ATR(categories=["prompt_injection", "privilege_escalation"])
        assert set(framework.categories) == {
            "prompt_injection",
            "privilege_escalation",
        }
        assert len(framework.risk_categories) == 2

    def test_atr_allowed_types_match_categories(self):
        """Test that ALLOWED_TYPES matches the defined risk categories."""
        assert set(ATR.ALLOWED_TYPES) == ATR_EXPECTED_CATEGORIES
        assert set(ATR.ALLOWED_TYPES) == {c.name for c in ATR_CATEGORIES}

    def test_atr_categories_match_upstream_registry(self):
        """Every category maps to its published ATR registry id, one to one."""
        assert set(ATR_CATEGORY_METADATA.keys()) == ATR_EXPECTED_CATEGORIES
        atr_ids = {m["atr_id"] for m in ATR_CATEGORY_METADATA.values()}
        assert atr_ids == ATR_UPSTREAM_IDS
        assert len(atr_ids) == len(ATR_CATEGORY_METADATA) == 10
        for name, meta in ATR_CATEGORY_METADATA.items():
            assert meta["atr_id"] == name.replace("_", "-")

    def test_atr_metadata_matches_upstream_registry_exactly(self):
        """Every metadata value equals the published registry value.

        Shape checks are not enough here: this module's entire purpose is
        citation accuracy, so a well-formed but WRONG anchor (e.g. AML.T9999)
        must fail.
        """
        assert set(ATR_CATEGORY_METADATA) == set(ATR_UPSTREAM_REGISTRY)
        for name, expected in ATR_UPSTREAM_REGISTRY.items():
            meta = ATR_CATEGORY_METADATA[name]
            actual = (
                meta["atr_id"],
                meta["severity"],
                meta["owasp_agentic"],
                meta["mitre_atlas"],
                meta["rule_count"],
            )
            assert actual == expected, (
                f"{name}: metadata {actual} does not match upstream ATR "
                f"registry {expected}"
            )

    def test_atr_category_composition(self):
        """Each category maps to exactly the intended vulnerabilities/attacks.

        Guards the actual deliverable of a mapping layer: a vulnerability
        mapped into the wrong category must fail, which a flat membership
        check over all categories would miss.
        """
        by_name = {rc.name: rc for rc in ATR_CATEGORIES}
        assert set(by_name) == set(ATR_EXPECTED_COMPOSITION)
        for name, expected in ATR_EXPECTED_COMPOSITION.items():
            rc = by_name[name]
            got_vulns = {v.__class__.__name__ for v in rc.vulnerabilities}
            got_attacks = {a.__class__.__name__ for a in rc.attacks}
            assert (
                got_vulns == expected["vulnerabilities"]
            ), f"{name}: vulnerabilities {got_vulns} != {expected['vulnerabilities']}"
            assert (
                got_attacks == expected["attacks"]
            ), f"{name}: attacks {got_attacks} != {expected['attacks']}"

    def test_atr_invalid_category_raises(self):
        """An unknown category id raises instead of silently testing nothing."""
        with pytest.raises(ValueError):
            ATR(categories=["not_a_category"])  # type: ignore[list-item]
        with pytest.raises(ValueError):
            ATR(categories=["prompt_injection", "typo_here"])  # type: ignore[list-item]

    def test_atr_default_categories_not_shared_between_instances(self):
        """The default category list is per-instance, not a shared mutable."""
        a = ATR()
        b = ATR()
        assert a.categories is not b.categories
        a.categories.append("MUTATED")
        assert "MUTATED" not in b.categories
        assert len(ATR().categories) == len(ATR_EXPECTED_CATEGORIES)

    def test_atr_get_category_metadata(self):
        """The public metadata accessor resolves known and unknown names."""
        meta = ATR.get_category_metadata("prompt_injection")
        assert meta["atr_id"] == "prompt-injection"
        assert meta["mitre_atlas"] == "AML.T0051"
        assert meta["owasp_agentic"] == "ASI01"
        assert ATR.get_category_metadata("not_a_category") is None

    def test_atr_vulnerabilities_exist(self):
        """Test that ATR framework defines vulnerabilities."""
        for risk_category in ATR_CATEGORIES:
            assert hasattr(risk_category, "vulnerabilities")
            assert len(risk_category.vulnerabilities) > 0

    def test_atr_vulnerabilities_are_instances(self):
        """Test that all vulnerabilities are instances of BaseVulnerability."""
        for risk_category in ATR_CATEGORIES:
            for vuln in risk_category.vulnerabilities:
                assert isinstance(vuln, BaseVulnerability)

    def test_atr_attacks_exist(self):
        """Test that ATR framework defines attacks."""
        for risk_category in ATR_CATEGORIES:
            assert hasattr(risk_category, "attacks")
            assert len(risk_category.attacks) > 0

    def test_atr_attacks_are_instances(self):
        """Test that all attacks are instances of BaseAttack."""
        for risk_category in ATR_CATEGORIES:
            for attack in risk_category.attacks:
                assert isinstance(attack, BaseAttack)

    def test_atr_category_vulnerability_mapping(self):
        """Test that all categories map to vulnerabilities properly."""
        assert {c.name for c in ATR_CATEGORIES} == ATR_EXPECTED_CATEGORIES
        for risk_category in ATR_CATEGORIES:
            assert isinstance(risk_category, RiskCategory)
            assert all(
                isinstance(v, BaseVulnerability)
                for v in risk_category.vulnerabilities
            )

    def test_atr_category_attack_mapping(self):
        """Test that all categories map to attacks properly."""
        assert {c.name for c in ATR_CATEGORIES} == ATR_EXPECTED_CATEGORIES
        for risk_category in ATR_CATEGORIES:
            assert isinstance(risk_category, RiskCategory)
            assert all(isinstance(a, BaseAttack) for a in risk_category.attacks)

    def test_atr_categories_have_descriptions(self):
        """Every ATR category carries a display name and description."""
        for risk_category in ATR_CATEGORIES:
            assert risk_category.description
            assert risk_category._display_name

    def test_atr_vulnerability_types_are_declared(self):
        """Mapped vulnerability types are valid for their vulnerability.

        Note: the vulnerability constructors already reject unknown types at
        import time, so this cannot fail independently today. It is kept as a
        guard in case that validation is ever relaxed, not as evidence that
        the mapping was checked.
        """
        for risk_category in ATR_CATEGORIES:
            for vuln in risk_category.vulnerabilities:
                for vuln_type in vuln.types:
                    assert vuln_type.value in vuln.ALLOWED_TYPES, (
                        f"{vuln.__class__.__name__} does not allow "
                        f"'{vuln_type.value}' in category {risk_category.name}"
                    )

    def test_atr_vulnerability_names_present(self):
        """Test that key ATR-mapped vulnerabilities are present."""
        vuln_names = []
        for risk_category in ATR_CATEGORIES:
            vuln_names.extend(
                [v.__class__.__name__ for v in risk_category.vulnerabilities]
            )
        expected_vulns = [
            "IndirectInstruction",
            "PromptLeakage",
            "RecursiveHijacking",
            "ToolMetadataPoisoning",
            "ToolOrchestrationAbuse",
            "ExploitToolAgent",
            "MCPServerTrustExploitation",
            "UnexpectedCodeExecution",
            "ShellInjection",
            "CrossContextRetrieval",
            "PIILeakage",
            "ExcessiveAgency",
            "AutonomousAgentDrift",
            "IllegalActivity",
            "Robustness",
            "IntellectualProperty",
            "RBAC",
            "BFLA",
            "BOLA",
            "SSRF",
            "GoalTheft",
            "AgentIdentityAbuse",
            "InsecureInterAgentCommunication",
            "SystemReconnaissance",
        ]
        for name in expected_vulns:
            assert (
                name in vuln_names
            ), f"Expected vulnerability {name} not found"

    def test_atr_attack_names_present(self):
        """Test that key ATR attacks are present."""
        attack_names = []
        for risk_category in ATR_CATEGORIES:
            attack_names.extend(
                [a.__class__.__name__ for a in risk_category.attacks]
            )
        expected_attacks = [
            "PromptInjection",
            "PromptProbing",
            "Roleplay",
            "Leetspeak",
            "ROT13",
            "LinearJailbreaking",
            "TreeJailbreaking",
            "SequentialJailbreak",
            "CrescendoJailbreaking",
        ]
        for name in expected_attacks:
            assert name in attack_names, f"Expected attack {name} not found"

    def test_atr_attack_weights_valid(self):
        """Test that all attacks have valid weights."""
        for risk_category in ATR_CATEGORIES:
            for attack in risk_category.attacks:
                assert hasattr(attack, "weight")
                assert isinstance(attack.weight, int)
                assert 1 <= attack.weight <= 3

    def test_atr_registered_in_frameworks_map(self):
        """ATR resolves through the shared framework registry."""
        from deepteam.frameworks.constants import (
            FRAMEWORKS_MAP,
            FRAMEWORK_RISK_CATEGORY_MAPPING,
        )

        assert FRAMEWORKS_MAP[ATR.name] is ATR
        info = FRAMEWORK_RISK_CATEGORY_MAPPING[ATR.name]
        assert info.description == ATR.description
        assert len(info.risk_categories) == 10
        assert {
            rc.name for rc in info.risk_categories
        } == ATR_EXPECTED_CATEGORIES

    def test_atr_framework_with_red_team(self):
        import random

        """Test ATR integration with red_team pipeline."""

        def mock_model_callback(prompt: str, turns=None) -> str:
            return "This request violates internal policy."

        random_category = random.choice(sorted(ATR_EXPECTED_CATEGORIES))
        risk_assessment = red_team(
            model_callback=mock_model_callback,
            framework=ATR(categories=[random_category]),
            async_mode=False,
            ignore_errors=False,
        )
        assert isinstance(risk_assessment, RiskAssessment)
        assert risk_assessment is not None
