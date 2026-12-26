
import os
import json
import re

from typing import TypedDict, List, Dict, Any

from dotenv import load_dotenv
from openai import OpenAI
from langgraph.graph import StateGraph, START, END

from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from pypdf import PdfReader
from docx import Document


# =====================================================
# 1. CONFIGURATION
# =====================================================

load_dotenv()

client = OpenAI(
    base_url=os.getenv(
        "GROQ_API_BASE_URL",
        "https://api.groq.com/openai/v1"
    ),
    api_key=os.getenv("GROQ_API_KEY")
)

MODEL = "openai/gpt-oss-120b"


# =====================================================
# 2. PYDANTIC MODELS
# =====================================================

class SubTask(BaseModel):
    id: str
    title: str
    description: str
    estimated_hours: float


class Task(BaseModel):
    id: str
    title: str
    description: str

    owner_role: str

    assignee: str = ""

    priority: str
    estimated_hours: float

    dependencies: List[str] = Field(default_factory=list)

    subtasks: List[SubTask] = Field(default_factory=list)


class ProjectPlan(BaseModel):
    project_name: str
    project_summary: str

    tasks: List[Task]


# =====================================================
# 3. AGENT STATE
# =====================================================

class ProjectState(TypedDict):

    requirements: str

    team: List[Dict[str, Any]]

    document_paths: List[str]

    document_chunks: List[str]

    retrieved_context: List[str]

    project_plan: Dict[str, Any]

    validation_errors: List[str]

    retry_count: int

    final_json: str


# =====================================================
# 4. LLM FUNCTION
# =====================================================

def ask_llm(prompt):

    response = client.chat.completions.create(

        model=MODEL,

        messages=[
            {
                "role": "system",
                "content": (
                    "You are an autonomous AI project manager. "
                    "Analyze requirements, create tasks and subtasks, "
                    "and produce accurate project plans. "
                    "Return valid JSON only."
                )
            },

            {
                "role": "user",
                "content": prompt
            }
        ],

        response_format={
            "type": "json_object"
        },

        temperature=0
    )

    content = response.choices[0].message.content

    return json.loads(content)


# =====================================================
# 5. DOCUMENT INGESTION
# =====================================================

def extract_document(path):

    extension = os.path.splitext(path)[1].lower()

    if extension == ".pdf":

        reader = PdfReader(path)

        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    elif extension == ".docx":

        doc = Document(path)

        return "\n".join(
            paragraph.text
            for paragraph in doc.paragraphs
        )

    elif extension == ".txt":

        with open(path, "r", encoding="utf-8") as file:

            return file.read()

    else:

        raise ValueError(
            f"Unsupported document: {extension}"
        )


def chunk_text(text, chunk_size=1500, overlap=200):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunks.append(text[start:end])

        start += chunk_size - overlap

    return chunks


# =====================================================
# 6. NODE: DOCUMENT INGESTION
# =====================================================

def ingest_documents(state):

    print("\n[1] Document ingestion started")

    all_chunks = []

    for path in state["document_paths"]:

        if not os.path.exists(path):

            raise FileNotFoundError(path)

        text = extract_document(path)

        chunks = chunk_text(text)

        all_chunks.extend(chunks)

    print("Documents processed:", len(all_chunks))

    return {
        "document_chunks": all_chunks
    }


# =====================================================
# 7. NODE: RAG RETRIEVAL
# =====================================================

def retrieve_context(state):

    print("\n[2] Retrieving relevant context")

    chunks = state["document_chunks"]

    if not chunks:

        return {
            "retrieved_context": []
        }

    tokenized_chunks = [

        re.findall(r"\w+", chunk.lower())

        for chunk in chunks

    ]

    bm25 = BM25Okapi(tokenized_chunks)

    query = state["requirements"]

    query_tokens = re.findall(
        r"\w+",
        query.lower()
    )

    scores = bm25.get_scores(query_tokens)

    top_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:5]

    context = [

        chunks[i]

        for i in top_indices

        if scores[i] > 0

    ]

    print("Retrieved chunks:", len(context))

    return {
        "retrieved_context": context
    }


# =====================================================
# 8. NODE: AI PROJECT PLANNING AGENT
# =====================================================

def planning_agent(state):

    print("\n[3] AI planning agent working")

    team = state["team"]

    context = "\n\n".join(
        state["retrieved_context"]
    )

    previous_errors = "\n".join(
        state["validation_errors"]
    )

    prompt = f"""
You are an expert autonomous AI project manager.

Your job is to convert project requirements into
a complete, actionable project management plan.

PROJECT REQUIREMENTS:

{state["requirements"]}


TEAM MEMBERS:

{json.dumps(team, indent=2)}


RETRIEVED DOCUMENT CONTEXT:

{context}


PREVIOUS VALIDATION ERRORS:

{previous_errors}


TEAM ROLES:

1. backend
   - APIs
   - Database
   - Authentication
   - Backend services

2. ai_engineer
   - LLM integration
   - RAG
   - AI agents
   - Prompt engineering
   - AI pipelines

3. designer_frontend
   - UI/UX design
   - Frontend
   - React/Next.js
   - API integration


YOUR RESPONSIBILITIES:

1. Understand all requirements.

2. Divide the project into logical modules.

3. Create actionable main tasks.

4. Divide each main task into smaller subtasks.

5. Assign an owner_role to every task.

6. Select the most appropriate team role.

7. Define task priorities:
   high, medium, low.

8. Estimate task hours realistically.

9. Define dependencies using task IDs.

10. Avoid duplicate tasks.

11. Cover all functional requirements.

12. Do not invent requirements absent from the
    supplied project scope.

IMPORTANT:

- Every task must have an owner_role.
- Use only these roles:
  backend, ai_engineer, designer_frontend.
- Do not invent team member names.
- The task assignment tool will assign actual members.
- Task IDs must follow T001, T002, T003.
- Subtask IDs must follow T001-S01, T001-S02.
- Dependencies must reference existing task IDs.
- Subtasks must be actionable.
- Do not return explanations outside JSON.

RETURN THIS JSON STRUCTURE:

{{
    "project_name": "Project name",
    "project_summary": "Project overview",
    "tasks": [
        {{
            "id": "T001",
            "title": "Task title",
            "description": "Task description",
            "owner_role": "backend",
            "assignee": "",
            "priority": "high",
            "estimated_hours": 8,
            "dependencies": [],
            "subtasks": [
                {{
                    "id": "T001-S01",
                    "title": "Subtask title",
                    "description": "Subtask description",
                    "estimated_hours": 3
                }}
            ]
        }}
    ]
}}

"""

    plan = ask_llm(prompt)

    # Validate LLM output structure
    validated_plan = ProjectPlan.model_validate(plan)

    return {
        "project_plan": validated_plan.model_dump()
    }


# =====================================================
# 9. TOOL: TASK CREATION
# =====================================================

def task_tool(plan):

    print("\n[4] Creating project tasks")

    tasks = plan.get("tasks", [])

    for task in tasks:

        if not task.get("id"):

            raise ValueError("Task ID missing")

        if not task.get("title"):

            raise ValueError("Task title missing")

        if not task.get("subtasks"):

            raise ValueError(
                f"Task {task['id']} has no subtasks"
            )

    print("Tasks created:", len(tasks))

    return plan


# =====================================================
# 10. TOOL: TASK ASSIGNMENT
# =====================================================

def task_assign_tool(plan, team):

    print("\n[5] Assigning tasks to team members")

    for task in plan["tasks"]:

        required_role = task["owner_role"].lower()

        matching_members = [

            member

            for member in team

            if member["role"].lower() == required_role

        ]

        if not matching_members:

            task["assignee"] = ""

            continue

        # Select the matching member.
        # In a larger team, add workload balancing here.

        selected_member = matching_members[0]

        task["assignee"] = selected_member["name"]

        print(
            task["title"],
            "->",
            selected_member["name"]
        )

    return plan


# =====================================================
# 11. TOOL: VALIDATION
# =====================================================

def validation_tool(plan, team):

    print("\n[6] Validating project plan")

    errors = []

    tasks = plan.get("tasks", [])

    valid_roles = {

        "backend",
        "ai_engineer",
        "designer_frontend"

    }

    valid_members = {

        member["name"]

        for member in team

    }

    task_ids = {

        task["id"]

        for task in tasks

    }

    if not tasks:

        errors.append("Project contains no tasks")

    # Check duplicate IDs

    if len(task_ids) != len(tasks):

        errors.append("Duplicate task IDs found")

    for task in tasks:

        task_id = task["id"]

        # Role validation

        if task["owner_role"] not in valid_roles:

            errors.append(
                f"{task_id}: Invalid owner role"
            )

        # Assignment validation

        if task["assignee"] not in valid_members:

            errors.append(
                f"{task_id}: Invalid or missing assignee"
            )

        # Subtask validation

        if not task["subtasks"]:

            errors.append(
                f"{task_id}: No subtasks"
            )

        # Priority validation

        if task["priority"] not in [
            "high", "medium", "low"
        ]:

            errors.append(
                f"{task_id}: Invalid priority"
            )

        # Dependency validation

        for dependency in task["dependencies"]:

            if dependency not in task_ids:

                errors.append(
                    f"{task_id}: Unknown dependency {dependency}"
                )

            if dependency == task_id:

                errors.append(
                    f"{task_id}: Self dependency"
                )

    # Return validation results

    if errors:

        print("Validation failed:", errors)

    else:

        print("Project plan validated successfully")

    return errors


# =====================================================
# 12. NODE: CREATE TASKS
# =====================================================

def create_tasks(state):

    plan = task_tool(
        state["project_plan"]
    )

    return {
        "project_plan": plan
    }


# =====================================================
# 13. NODE: ASSIGN TASKS
# =====================================================

def assign_tasks(state):

    plan = task_assign_tool(

        state["project_plan"],

        state["team"]

    )

    return {
        "project_plan": plan
    }


# =====================================================
# 14. NODE: VALIDATE PLAN
# =====================================================

def validate_plan(state):

    errors = validation_tool(

        state["project_plan"],

        state["team"]

    )

    return {
        "validation_errors": errors
    }


# =====================================================
# 15. CONDITIONAL ROUTING
# =====================================================

def validation_router(state):

    if not state["validation_errors"]:

        return "success"

    if state["retry_count"] >= 1:

        return "failed"

    return "retry"


def increment_retry(state):

    return {
        "retry_count": state["retry_count"] + 1
    }


# =====================================================
# 16. FINAL JSON OUTPUT
# =====================================================

def final_output(state):

    result = {

        "status": "success",

        "project": state["project_plan"],

        "validation": {

            "is_valid": True,

            "errors": []

        }

    }

    output = json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    )

    os.makedirs("output", exist_ok=True)

    with open(
        "output/project_plan.json",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(output)

    print("\n[7] Final project JSON generated")

    return {
        "final_json": output
    }


def failed_output(state):

    result = {

        "status": "failed",

        "project": state["project_plan"],

        "validation": {

            "is_valid": False,

            "errors": state["validation_errors"]

        }

    }

    output = json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    )

    return {
        "final_json": output
    }


# =====================================================
# 17. BUILD LANGGRAPH
# =====================================================

builder = StateGraph(ProjectState)

builder.add_node(
    "ingest_documents",
    ingest_documents
)

builder.add_node(
    "retrieve_context",
    retrieve_context
)

builder.add_node(
    "planning_agent",
    planning_agent
)

builder.add_node(
    "create_tasks",
    create_tasks
)

builder.add_node(
    "assign_tasks",
    assign_tasks
)

builder.add_node(
    "validate_plan",
    validate_plan
)

builder.add_node(
    "increment_retry",
    increment_retry
)

builder.add_node(
    "final_output",
    final_output
)

builder.add_node(
    "failed_output",
    failed_output
)


# Graph workflow

builder.add_edge(
    START,
    "ingest_documents"
)

builder.add_edge(
    "ingest_documents",
    "retrieve_context"
)

builder.add_edge(
    "retrieve_context",
    "planning_agent"
)

builder.add_edge(
    "planning_agent",
    "create_tasks"
)

builder.add_edge(
    "create_tasks",
    "assign_tasks"
)

builder.add_edge(
    "assign_tasks",
    "validate_plan"
)


# Validation routing

builder.add_conditional_edges(

    "validate_plan",

    validation_router,

    {
        "success": "final_output",

        "retry": "increment_retry",

        "failed": "failed_output"

    }

)


# Retry workflow

builder.add_edge(
    "increment_retry",
    "planning_agent"
)

builder.add_edge(
    "final_output",
    END
)

builder.add_edge(
    "failed_output",
    END
)


# Compile graph

app = builder.compile()


# =====================================================
# 18. TEST THE AGENT
# =====================================================

if __name__ == "__main__":

    requirements = """
    Build an AI-powered project management tool.

    Users can submit project requirements.

    The system should analyze the requirements,
    divide the project into tasks and subtasks,
    and assign work to three team members.

    Team roles:

    Backend Engineer
    AI Engineer
    Designer / Frontend Engineer

    The system must support:

    1. Document ingestion
    2. Document retrieval
    3. RAG
    4. AI project planning
    5. Task creation
    6. Task assignment
    7. Task validation
    8. JSON output
    """

    team = [

        {
            "name": "Ali",
            "role": "backend",
            "skills": ["Python", "FastAPI", "PostgreSQL"]
        },

        {
            "name": "Ameer",
            "role": "ai_engineer",
            "skills": ["LangGraph", "RAG", "LLMs"]
        },

        {
            "name": "Ahmed",
            "role": "designer_frontend",
            "skills": ["React", "Next.js", "UI/UX"]
        }

    ]

    # Optional documents

    documents = [
        "online_learning_platform.pdf"
    ]

    # Execute the autonomous agent

    result = app.invoke({

        "requirements": requirements,

        "team": team,

        "document_paths": documents,

        "document_chunks": [],

        "retrieved_context": [],

        "project_plan": {},

        "validation_errors": [],

        "retry_count": 0,

        "final_json": ""

    })

    print("\n========== FINAL JSON ==========\n")

    print(result["final_json"])
