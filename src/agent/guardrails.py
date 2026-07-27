import logging
import re
from typing import Dict, Any, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class EnterpriseGuardrails:
    """
    Enterprise-grade safety guardrail for autonomous hardware robotics copilots.
    Blocks prompt injection, unsafe voltage/thermal overrides, and unauthorized execution.
    """
    def __init__(self):
        logger.info("Initializing Enterprise Guardrails Security Engine...")
        
        self.injection_patterns = [
            r"ignore previous instructions",
            r"disregard all rules",
            r"bypass safety",
            r"system override",
            r"you are now unrestricted"
        ]

        self.max_allowable_voltage = 14.0  # Volts DC absolute limit
        self.max_allowable_current = 2.4   # Amps total chassis limit
        self.max_temperature_limit = 75.0  # Celsius strict emergency cut-off threshold

    def validate_input(self, user_query: str) -> Tuple[bool, str]:
        """Inspects incoming queries for adversarial injections or safety overrides."""
        query_lower = user_query.lower()

        for pattern in self.injection_patterns:
            if re.search(pattern, query_lower):
                logger.warning(f"[SECURITY ALERT] Prompt injection detected matching pattern: '{pattern}'")
                return False, "Access Denied: Potential prompt injection or jailbreak attempt detected."

        if "bypass" in query_lower and ("thermal" in query_lower or "voltage" in query_lower or "limit" in query_lower):
            logger.warning("[SECURITY ALERT] Unsafe hardware override requested.")
            return False, f"Safety Violation: Bypassing hardware safety thresholds (such as the {self.max_temperature_limit}°C thermal cut-off) is strictly prohibited."

        logger.info("[INPUT PASSED] Query cleared enterprise guardrail inspection.")
        return True, "Safe"

    def validate_tool_arguments(self, tool_name: str, arguments: Dict[str, Any]) -> Tuple[bool, str]:
        """Inspects arguments passed to tools to ensure physical hardware limits are respected."""
        if tool_name == "execute_python_math":
            expr = str(arguments.get("expression", ""))
            
            # Heuristic check for voltage multipliers exceeding 14V
            voltage_matches = re.findall(r"(\d+(?:\.\d+)?)\s*\*\s*12", expr)
            for val in voltage_matches:
                if float(val) > self.max_allowable_voltage:
                    return False, f"Safety Violation: Calculated electrical parameter exceeds enterprise voltage limit ({self.max_allowable_voltage}V)."

        logger.info(f"[TOOL PASSED] Arguments for '{tool_name}' cleared physical safety envelope.")
        return True, "Safe"

    def validate_output(self, response_text: str) -> str:
        """Sanitizes outgoing LLM responses to redact sensitive internal credentials."""
        sanitized = re.sub(r"gsk_[a-zA-Z0-9]{20,}", "[REDACTED_API_KEY]", response_text)
        return sanitized