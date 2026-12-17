# Student Course Registration API

A clean, modular **RESTful CRUD API** built with **FastAPI** and **Pydantic v2** for managing student records and course registrations. Designed with a clear separation of concerns—separating routing, schema validation, and data storage—to demonstrate production-style backend architecture in Python.

> **Note:** Student data is stored in an in-memory data store (`app/data/store.py`) and resets whenever the server restarts.

---

## Tech Stack

- **Framework:** [FastAPI](https://fastapi.tiangolo.com/) (`>=0.110`)
- **ASGI Server:** [Uvicorn](https://www.uvicorn.org/) (`>=0.29`)
- **Data Validation:** [Pydantic v2](https://docs.pydantic.dev/) (`>=2.6`) with `email-validator` (`>=2.1`)
- **Language:** Python 3.12+

---

## Key Engineering Highlights

- **Modular Architecture:** Cleanly decoupled into `routes/`, `schemas/`, and `data/` packages for maintainability and easy migration to a persistent database (e.g., PostgreSQL / SQLAlchemy).
- **Strict Input Validation:** Leverages Pydantic `Field` constraints (`min_length`, `ge=1, le=12` for semesters) and `EmailStr` for automatic email format verification.
- **Full & Partial Updates:** Supports both `PUT` (full resource replacement via `StudentUpdate`) and `PATCH` (partial field updates via `StudentPatch`).
- **Predictable HTTP Semantics:** Returns appropriate status codes (`201 Created` on registration, `400 Bad Request` on duplicate student IDs or emails, `404 Not Found` for missing records, and `422 Unprocessable Entity` on validation errors).
- **Interactive API Docs:** Auto-generated OpenAPI / Swagger UI (`/docs`) and ReDoc (`/redoc`) out of the box.

---

## Project Structure

```text
Assignment-4/
├── app/
│   ├── main.py                 # FastAPI app initialization & router registration
│   ├── routes/
│   │   └── students.py         # Student CRUD, filtering, and count endpoints
│   ├── schemas/
│   │   └── student_schema.py   # Pydantic models (StudentIn, StudentUpdate, StudentPatch, Student)
│   └── data/
│       └── store.py            # In-memory student data store
├── .gitignore
├── requirements.txt
└── README.md
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check & API status |
| `GET` | `/students/` | List all students (supports `?department=...` and `?semester=...` filters) |
| `GET` | `/students/count` | Get total count of registered students |
| `GET` | `/students/{student_id}` | Retrieve a single student by ID |
| `POST` | `/students/` | Register a new student (`201 Created`) |
| `PUT` | `/students/{student_id}` | Fully update an existing student record |
| `PATCH` | `/students/{student_id}` | Partially update an existing student (e.g. semester only) |
| `DELETE` | `/students/{student_id}` | Remove a student record |

### Example Request (`POST /students/`)

```json
{
  "student_id": "STU-101",
  "full_name": "Ameer Hamza",
  "email": "ameer@example.com",
  "department": "Computer Science",
  "semester": 4
}
```

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/ameerhxmza/Student-Course-Registration-API.git
cd Student-Course-Registration-API
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the development server

```bash
uvicorn app.main:app --reload
```

Once running, open the interactive Swagger UI at **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)** to test all endpoints directly from your browser.
