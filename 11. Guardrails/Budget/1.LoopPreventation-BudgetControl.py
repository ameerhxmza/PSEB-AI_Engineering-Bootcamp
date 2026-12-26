# This example demonstrates Budget Control and Loop Prevention in AI Agents.

# In simple words, it prevents an AI agent from:
# - Running too many steps.
# - Calling tools too many times.
# - Consuming too many tokens.
# - Running for too long.
# - Repeating the same tool call endlessly.
# - Getting stuck between two nodes.
# Let's simplify it for beginners.



import time
import json


# 1. Custom exception
class BudgetExceeded(Exception):
    pass


# 2. Budget class
class Budget:

    def __init__(self):

        # Maximum allowed limits
        self.max_steps = 10
        self.max_tool_calls = 5
        self.max_tokens = 5000
        self.max_seconds = 30

        # Current usage
        self.steps = 0
        self.tool_calls = 0
        self.tokens = 0

        # Track execution time
        self.start_time = time.time()

        # Track repeated tool calls
        self.calls = {}

        # Track node execution order
        self.route = []


    # 3. Check execution budget
    def charge(self, kind, amount=1):

        if kind == "steps":
            self.steps += amount
            used = self.steps
            limit = self.max_steps

        elif kind == "tool_calls":
            self.tool_calls += amount
            used = self.tool_calls
            limit = self.max_tool_calls

        elif kind == "tokens":
            self.tokens += amount
            used = self.tokens
            limit = self.max_tokens

        else:
            raise ValueError("Unknown budget type")

        if used > limit:
            raise BudgetExceeded(f"{kind} limit exceeded!")

        # Check execution time
        if time.time() - self.start_time > self.max_seconds:
            raise BudgetExceeded("Time limit exceeded!")


    # 4. Prevent repeated tool calls
    def check_repeat(self, tool, args):

        key = (tool, json.dumps(args, sort_keys=True))

        self.calls[key] = self.calls.get(key, 0) + 1

        if self.calls[key] > 2:
            raise BudgetExceeded("Repeated tool call detected!")


    # 5. Prevent ping-pong between nodes
    def check_ping_pong(self, node):

        self.route.append(node)

        if len(self.route) >= 4:

            last_four = self.route[-4:]

            if (last_four[0] == last_four[2] and
                last_four[1] == last_four[3] and
                last_four[0] != last_four[1]):

                raise BudgetExceeded("Ping-pong loop detected!")


# 6. Test different scenarios

def repeat_loop(b):
    for i in range(5):
        b.check_repeat("search", {"q": "gold"})


def ping_pong(b):
    for node in ["writer", "reviewer", "writer", "reviewer"]:
        b.check_ping_pong(node)


def token_spend(b):
    for i in range(4):
        b.charge("tokens", 1800)


def well_behaved(b):
    b.charge("steps")
    b.check_repeat("calc", {"e": "1+1"})


# 7. Run tests

scenarios = {
    "repeat loop": repeat_loop,
    "ping-pong": ping_pong,
    "token spend": token_spend,
    "well-behaved": well_behaved
}


for name in scenarios:

    try:
        scenarios[name](Budget())
        print(name, "-> Success")

    except BudgetExceeded:
        print(name, "-> STOPPED")