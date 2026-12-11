"""Shared test tools. Every answer here is invented and is not a result."""

import json

from refund_lab.model import Response, ServiceError, Usage

USAGE = Usage(input_tokens=1000, cached_tokens=400, photo_tokens=0, output_tokens=100,
              thinking_tokens=50)
FACTS = {"main_item": "food", "visible_count": 5, "anything_hidden": False, "label_text": None,
         "packaging_condition": None, "food_outside_packaging": None, "inside_view": None,
         "evidence_sufficient": True}


def answer(decision="reject", refund=0, status="stated", conflict=False):
    return json.dumps({
        "deciding_fact": "the fact", "fact_status": status, "evidence_conflicts": conflict,
        "decision": decision, "refund_inr": refund, "reason": "because", "reply": "Hello",
    })


def step_of(request):
    task = request.messages[-1].text
    if "Fill in this record" in task:
        return "facts"
    if "Describe the attached photo" in task:
        return "summary"
    if "Do not give a decision yet" in task:
        return "reply"
    if "attached again" in request.messages[0].text:
        return "second_look"
    return "decide"


class ScriptedModel:
    """Answers each step from a script. An exception in the script is raised."""

    def __init__(self, **script):
        self.script = {"summary": "a summary", "facts": json.dumps(FACTS), "reply": "One moment.",
                       "decide": answer(), "second_look": answer(), **script}
        self.requests = []

    def send(self, request, attempt):
        self.requests.append(request)
        reply = self.script[step_of(request)]
        if isinstance(reply, list):
            reply = reply.pop(0) if len(reply) > 1 else reply[0]
        if isinstance(reply, BaseException):
            raise reply
        if isinstance(reply, Response):
            return reply
        return Response(text=reply, usage=USAGE, model_version="scripted")

    def steps(self):
        return [step_of(r) for r in self.requests]


def busy():
    return ServiceError("busy", may_be_charged=False)


def timeout():
    return ServiceError("timed out", may_be_charged=True)
