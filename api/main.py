"""
api/main.py - the HTTP API behind the investigation console.

    uvicorn api.main:app --port 8000 --reload

Endpoints (all under /api):
    GET  /health                     service + graph + case-file status
    GET  /cases                      the queue: 20 cases with verdict, probability, SAR and approval status
    GET  /cases/{id}                 full case file + detector findings + LLM tool choices + citations
    GET  /cases/{id}/graph           cytoscape elements for the neighbourhood (card, txns, devices, ring cards)
    GET  /cases/{id}/ring            every use of the ring device in the window, for the time slider
    GET  /cases/{id}/burst           the card's 48 h transactions for the burst chart
    GET  /cases/{id}/similar         the closed cases the investigation cited, with their own record
    GET  /memory                     investigations and the closed cases they cite, linked by pattern
    GET  /cases/{id}/approval        current approval state
    POST /cases/{id}/approval        record an analyst decision on one L1/L2 action (writes to the graph)
    GET  /runs                       cases with a recorded run that can be replayed
    GET  /cases/{id}/stream          Server-Sent Events: runs the LangGraph workflow and streams every step
                                     (?mode=replay&speed=2 replays a recorded run, no tokens spent)

Decisions are never recomputed here: they come from cases/*.json and the graph.
"""
import json
import queue
import threading

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from api.backend import Backend

app = FastAPI(title="Sentinel — TigerGraph fraud investigation console", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])

_backend: Backend | None = None


def get_backend() -> Backend:
    global _backend
    if _backend is None:
        _backend = Backend()
    return _backend


def set_backend(backend: Backend):
    """Used by the tests to inject a backend with a fake graph."""
    global _backend
    _backend = backend


class ApprovalIn(BaseModel):
    action: str
    decision: str
    approver: str = "analyst"
    note: str = ""


@app.get("/api/health")
def health():
    b = get_backend()
    return {"status": "ok", "cases": len(b.cases), "graph": b.tools is not None,
            "findings": bool(b.findings), "name": "Sentinel"}


@app.get("/api/cases")
def cases():
    return get_backend().case_list()


@app.get("/api/cases/{case_id}")
def case_detail(case_id: str):
    data = get_backend().case_detail(case_id)
    if data is None:
        raise HTTPException(404, f"unknown case {case_id}")
    return data


@app.get("/api/cases/{case_id}/graph")
def case_graph(case_id: str):
    data = get_backend().neighbourhood(case_id)
    if data is None:
        raise HTTPException(404, f"unknown case {case_id}")
    return data


@app.get("/api/cases/{case_id}/ring")
def case_ring(case_id: str):
    return get_backend().ring_timeline(case_id)


@app.get("/api/cases/{case_id}/burst")
def case_burst(case_id: str):
    data = get_backend().burst_timeline(case_id)
    if data is None:
        raise HTTPException(404, f"unknown case {case_id}")
    return data


@app.get("/api/cases/{case_id}/similar")
def case_similar(case_id: str):
    data = get_backend().similar(case_id)
    if data is None:
        raise HTTPException(404, f"unknown case {case_id}")
    return data


@app.get("/api/memory")
def memory():
    return get_backend().memory()


@app.get("/api/cases/{case_id}/approval")
def approval(case_id: str):
    b = get_backend()
    if case_id not in b.cases:
        raise HTTPException(404, f"unknown case {case_id}")
    return b.approval_state(case_id)


@app.post("/api/cases/{case_id}/approval")
def record_approval(case_id: str, body: ApprovalIn):
    try:
        return get_backend().record_approval(case_id, body.action, body.decision, body.approver, body.note)
    except KeyError:
        raise HTTPException(404, f"unknown case {case_id}")
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/runs")
def runs():
    """Which cases have a recorded run that the live screen can replay for free."""
    return get_backend().recorded_runs()


@app.get("/api/cases/{case_id}/stream")
def stream(case_id: str, mode: str = "live", speed: float = 1.0):
    """Runs the investigation in a worker thread and streams each event as SSE.

    mode=replay streams a previously recorded run instead, which costs no LLM tokens and no graph calls.
    """
    b = get_backend()
    if case_id not in b.cases:
        raise HTTPException(404, f"unknown case {case_id}")
    if mode not in ("live", "replay"):
        raise HTTPException(400, "mode must be live or replay")
    events: queue.Queue = queue.Queue()

    def worker():
        try:
            if mode == "replay":
                b.replay_investigation(case_id, events.put, speed=speed)
            else:
                b.run_investigation(case_id, events.put)
        except Exception as e:                       # the UI must always see an end
            events.put({"type": "error", "message": str(e)[:400]})
        finally:
            events.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def generator():
        while True:
            event = events.get()
            if event is None:
                yield "event: end\ndata: {}\n\n"
                return
            yield f"data: {json.dumps(event, default=str)}\n\n"

    return StreamingResponse(generator(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
