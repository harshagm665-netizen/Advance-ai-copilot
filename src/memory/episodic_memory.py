import logging
import time
from typing import Dict, List, Optional
import redis

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class EpisodicMemoryManager:
    """
    Manages long-term user engineering constraints and historical session episodes
    in Redis to provide persistent recall across distributed agent executions.
    """
    def __init__(self, redis_host: str = "localhost", redis_port: int = 6379):
        logger.info(f"Connecting to Redis Episodic Store at {redis_host}:{redis_port}...")
        self.client = redis.Redis(host=redis_host, port=redis_port, decode_responses=True)
        self._verify_connection()

    def _verify_connection(self):
        try:
            self.client.ping()
            logger.info("Redis Episodic Store connection verified.")
        except redis.ConnectionError as e:
            logger.error(f"Failed to connect to Redis: {e}")
            raise

    def set_constraint(self, user_id: str, param_name: str, param_value: str):
        """Stores a persistent engineering decision or hardware constraint in a Redis Hash."""
        hash_key = f"memory:user:{user_id}:constraints"
        self.client.hset(hash_key, param_name, param_value)
        logger.info(f"[CONSTRAINT LOCKED] User '{user_id}' -> {param_name}: '{param_value}'")

    def get_constraints(self, user_id: str) -> Dict[str, str]:
        """Retrieves all active hardware constraints for a user."""
        hash_key = f"memory:user:{user_id}:constraints"
        return self.client.hgetall(hash_key)

    def log_episode(self, user_id: str, summary: str, max_episodes: int = 10):
        """Appends a timestamped session milestone to a Redis List, retaining only the latest N entries."""
        list_key = f"memory:user:{user_id}:episodes"
        timestamped_summary = f"[{time.strftime('%Y-%m-%d %H:%M')}] {summary}"
        
        # LPUSH adds to the head of the list; LTRIM caps the list size to prevent infinite memory growth
        self.client.lpush(list_key, timestamped_summary)
        self.client.ltrim(list_key, 0, max_episodes - 1)
        logger.info(f"[EPISODE LOGGED] Appended session milestone for user '{user_id}'.")

    def get_recent_episodes(self, user_id: str, limit: int = 5) -> List[str]:
        """Retrieves the most recent session milestones."""
        list_key = f"memory:user:{user_id}:episodes"
        return self.client.lrange(list_key, 0, limit - 1)

    def compile_memory_prompt(self, user_id: str) -> str:
        """
        Compiles stored constraints and recent episodes into a structured markdown block
        ready for dynamic injection into LangGraph's system instructions.
        """
        constraints = self.get_constraints(user_id)
        episodes = self.get_recent_episodes(user_id, limit=5)

        if not constraints and not episodes:
            return ""

        prompt_sections = ["### 🧠 LONG-TERM EPISODIC USER MEMORY"]
        
        if constraints:
            prompt_sections.append("#### Established Hardware/Software Constraints:")
            for k, v in constraints.items():
                prompt_sections.append(f"- **{k}**: {v}")
                
        if episodes:
            prompt_sections.append("\n#### Recent Engineering Milestones & Calculations:")
            for ep in episodes:
                prompt_sections.append(f"- {ep}")

        prompt_sections.append("---")
        compiled_block = "\n".join(prompt_sections)
        logger.info(f"[MEMORY COMPILED] Compiled {len(constraints)} constraints and {len(episodes)} episodes into system context.")
        return compiled_block


if __name__ == "__main__":
    print("\n" + "="*80)
    print("--- TESTING DAY 4 REDIS EPISODIC MEMORY MANAGER ---")
    print("="*80)

    memory = EpisodicMemoryManager()
    test_user = "harsha_gm"

    # 1. Simulate setting constraints during a design session
    print("\n[STEP 1] Storing engineering constraints from today's session...")
    memory.set_constraint(test_user, "target_os", "Monk OS (Raspberry Pi 5)")
    memory.set_constraint(test_user, "motor_driver", "Dual H-Bridge (12V Nominal)")
    memory.set_constraint(test_user, "max_allowable_current", "2.4A Total Chassis Limit")

    # 2. Simulate logging historical calculations/episodes
    print("\n[STEP 2] Logging historical session milestones...")
    memory.log_episode(test_user, "Calculated peak stall draw of 57.6W across dual N20 motors.")
    memory.log_episode(test_user, "Resolved thermal degradation bug by enforcing 75°C emergency cut-off in Monk OS telemetry.")

    # 3. Compile the system prompt block for tomorrow's session
    print("\n[STEP 3] Compiling persistent memory block for LangGraph System Prompt injection:\n")
    print("-" * 80)
    compiled_prompt = memory.compile_memory_prompt(test_user)
    print(compiled_prompt)
    print("-" * 80)

    print("\n" + "="*80)
    print("--- REDIS EPISODIC MEMORY VERIFIED ---")