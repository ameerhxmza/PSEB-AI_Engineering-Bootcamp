# This code demonstrates how to stop an infinite loop in LangGraph using a budget guard.


from typing import TypedDict, Annotated
import operator

from langgraph.graph import StateGraph, START, END


# State
class State(TypedDict):
    route: Annotated[list, operator.add]
    stop_reason: str


# Budget
class BudgetExceeded(Exception):
    pass


class Budget:

    def __init__(self):
        self.steps = 0
        self.max_steps = 6

    def check(self):
        self.steps += 1

        if self.steps > self.max_steps:
            raise BudgetExceeded("Too many steps!")


budget = Budget()


# Nodes
def writer(state):
    print("Writer is writing")
    return {"route": ["writer"]}


def reviewer(state):
    print("Reviewer is reviewing")
    return {"route": ["reviewer"]}


# Check whether to continue or stop
def check_loop(state):

    try:
        budget.check()

    except BudgetExceeded:
        return "stop"

    return "reviewer" if state["route"][-1] == "writer" else "writer"


# Stop node
def stop(state):
    return {"stop_reason": "Maximum steps reached"}


# Build graph
graph = StateGraph(State)

graph.add_node("writer", writer)
graph.add_node("reviewer", reviewer)
graph.add_node("stop", stop)

graph.add_edge(START, "writer")

graph.add_conditional_edges("writer", check_loop)
graph.add_conditional_edges("reviewer", check_loop)

graph.add_edge("stop", END)

app = graph.compile()

# Run
result = app.invoke(
    {"route": [], "stop_reason": ""},
    {"recursion_limit": 50}
)

print(result)