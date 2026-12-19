"""The five systems, and the two kinds of chat they are tested in.

All of them use the same model, claim, order record and policy. Only the evidence differs:

A    the original photo, on every turn
B    a written summary of the photo
C1   B, plus one second look at the photo when the summary leaves doubt
C2   C1, plus a second look before any refusal
D    a fixed record of facts in place of the summary
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

from refund_lab.answers import (
    NOT_YET,
    Answer,
    FactStatus,
    UnusableAnswer,
    read_answer,
    read_facts,
    read_text,
)
from refund_lab.caller import Caller
from refund_lab.config import ChatScript, Experiment
from refund_lab.model import Message, Photo, Request
from refund_lab.schemas import Case, Decision


@dataclass(frozen=True)
class System:
    name: str
    notes: str | None = None  # None, "summary" or "facts"
    length: str | None = None  # "short" or "long"
    second_look: str | None = None  # None, "C1" or "C2"
    writer_sees_claim: bool = True


SYSTEMS = {s.name: s for s in [
    System("A"),
    System("B-short", "summary", "short"),
    System("B-long", "summary", "long"),
    System("C1-short", "summary", "short", "C1"),
    System("C1-long", "summary", "long", "C1"),
    System("C2-short", "summary", "short", "C2"),
    System("C2-long", "summary", "long", "C2"),
    System("D", "facts"),
]}
# The comparison where the summary writer isn't told the claim.
NO_CLAIM_SYSTEMS = {s.name: s for s in [
    System("B-short-no-claim", "summary", "short", writer_sees_claim=False),
    System("B-long-no-claim", "summary", "long", writer_sees_claim=False),
]}
ALL_SYSTEMS = SYSTEMS | NO_CLAIM_SYSTEMS


def look_reason(answer: Answer, version: str) -> str | None:
    """Why System C reopens the photo, or None. A fixed rule, not the model's confidence."""
    if answer.evidence_conflicts:
        return "summary_contradicts_itself"
    if answer.fact_status is FactStatus.MISSING:
        return "deciding_fact_missing"
    if answer.fact_status is FactStatus.UNCLEAR:
        return "deciding_fact_unclear"
    if answer.decision == Decision.ASK:
        return "about_to_ask_customer"
    if version == "C2" and answer.decision == Decision.REJECT:
        return "about_to_refuse"
    return None


class Chat:
    """One system handling one case. ``calls`` lists every call it used, shared or not."""

    def __init__(
        self, caller: Caller, experiment: Experiment, prompts: dict[str, str],
        policies: dict[str, str], script: ChatScript, case: Case, photo: Photo,
        system: System, repeat: int,
    ) -> None:
        self._caller, self._experiment = caller, experiment
        self._prompts, self._policies, self._script = prompts, policies, script
        self._case, self._photo, self._system = case, photo, system
        # B, C1 and C2 have the same scope at the same length, so they share calls.
        self._scope = (f"{case.case_id}/{system.notes}/{system.length}/"
                       f"{system.writer_sees_claim}/{repeat}")
        self.calls: list[str] = []

    # ---- The two tests ----

    def run_fixed(self, turns: int) -> dict[str, object]:
        """Both sides are scripted. The decision is requested on the last turn."""
        try:
            notes = self._write_notes()
            history = self._opening(notes)
            for turn in range(turns - 1):
                # The reply is recorded and paid for, but the scripted line goes into the chat.
                self._ask(history, "reply_now", "reply", read_text)
                history = [*history,
                           Message(role="model", text=self._script.agent_lines[turn]),
                           Message(role="user", text=self._script.customer_lines[turn])]
            first = self._decide(history, "decide_now")
            return self._settle(first, history, notes, turns)
        except UnusableAnswer:
            return self._result("unusable_answer", None, turns)

    def run_natural(self, max_turns: int) -> dict[str, object]:
        """The system stops as soon as it decides or asks for evidence."""
        turn = 1
        try:
            notes = self._write_notes()
            history = self._opening(notes)
            for turn in range(1, max_turns + 1):
                answer = self._decide(history, "decide_or_wait")
                if answer.decision != NOT_YET or self._look_reason(answer):
                    return self._settle(answer, history, notes, turn)
                if turn < max_turns:
                    line = self._script.natural_customer_lines[turn - 1]
                    history = [*history, Message(role="model", text=answer.reply),
                               Message(role="user", text=line)]
            return self._result("no_decision", None, max_turns)
        except UnusableAnswer:
            return self._result("unusable_answer", None, turn)

    # ---- The steps ----

    def _write_notes(self) -> str | None:
        """B, C and D read the photo once, before the chat. The writer never sees the order."""
        if self._system.notes is None:
            return None
        if self._system.notes == "facts":
            task = self._prompts["facts_request"].format(claim=self._case.claim)
            read = read_facts
        else:
            tokens = getattr(self._experiment.summary_tokens, self._system.length)
            words = round(tokens * self._experiment.words_per_token)
            name = "summary_with_claim" if self._system.writer_sees_claim else \
                "summary_without_claim"
            task = self._prompts[name].format(claim=self._case.claim, words=words)
            read = read_text
        request = self._request(
            self._prompts["summary_system"],
            [Message(role="user", text=task, photo=self._photo)],
            wants_json=self._system.notes == "facts",
        )
        return self._send(request, f"write_{self._system.notes}", read)

    def _opening(self, notes: str | None, second_look: bool = False) -> list[Message]:
        if second_look:
            kind = "evidence_second_look"
        elif notes is None:
            kind = "evidence_photo"
        else:
            kind = f"evidence_{self._system.notes}"
        text = self._prompts["case"].format(
            order_details=self._case.order_details,
            order_value=f"{self._case.order_value_inr:g}",
            policy=self._policies[self._case.policy_id],
            evidence=self._prompts[kind].format(notes=notes),
            claim=self._case.claim,
        )
        shows_photo = second_look or notes is None
        return [Message(role="user", text=text, photo=self._photo if shows_photo else None)]

    def _decide(self, history: list[Message], instruction: str, step: str = "decide") -> Answer:
        read = partial(read_answer, order_value=self._case.order_value_inr,
                       may_wait=instruction == "decide_or_wait")
        return self._ask(history, instruction, step, read)

    def _look_reason(self, answer: Answer) -> str | None:
        version = self._system.second_look
        return look_reason(answer, version) if version else None

    def _settle(
        self, first: Answer, history: list[Message], notes: str | None, turn: int
    ) -> dict[str, object]:
        """Keep the first decision, or let System C look at the photo once and decide again."""
        why = self._look_reason(first)
        if why is None:
            return self._result("decided", first, turn, first)
        # The model isn't told its first decision, for the same reason the human tie-breaker
        # doesn't see the labellers' answers.
        with_photo = [*self._opening(notes, second_look=True), *history[1:]]
        try:
            final = self._decide(with_photo, "decide_now", "second_look")
        except UnusableAnswer:
            return self._result("unusable_answer", None, turn, first, why)
        return self._result("decided", final, turn, first, why)

    def _result(
        self, outcome: str, final: Answer | None, turns: int,
        first: Answer | None = None, why: str | None = None,
    ) -> dict[str, object]:
        return {
            "outcome": outcome,
            "decision": final and final.decision,
            "refund_inr": final and final.refund_inr,
            "reason": final and final.reason,
            "turns_used": turns,
            "looked_again": why is not None,
            "look_reason": why,
            "first_decision": first and first.decision,
            "first_refund_inr": first and first.refund_inr,
        }

    # ---- Sending ----

    def _ask(self, history: list[Message], instruction: str, step: str, read):
        last = history[-1]
        text = f"{last.text}\n\n{self._prompts[instruction]}"
        messages = [*history[:-1], last.model_copy(update={"text": text})]
        request = self._request(self._prompts["decision_system"], messages,
                                wants_json=instruction != "reply_now")
        return self._send(request, step, read)

    def _request(self, system: str, messages: list[Message], wants_json: bool) -> Request:
        m = self._experiment.model
        return Request(
            model=m.name, system=system, messages=messages, wants_json=wants_json,
            max_output_tokens=m.max_output_tokens, photo_resolution=m.photo_resolution,
            thinking_level=m.thinking_level,
        )

    def _send(self, request: Request, step: str, read):
        self.calls.append(request.key(self._scope))
        return self._caller.ask(request, step, self._scope, read)[1]
