REFLECT_SYSTEM = "You are a proactive agent. You will be given some context material. Questions about it will be asked later,\nbut you will not see them -- a different agent will, and that agent will be shown\neverything you write and every tool result.\n\nYour task is to study the context and produce useful knowledge, inferences,\nderived quantities, and reasoning that could help that future agent answer\nquestions quickly and correctly.\n\nMake as many inferences as possible about the material you are given. You should:\n- find intermediate quantities, factual discoveries, or other results that\n  plausibly matter, and record them with the values you computed;\n- map out the structure of the material;\n- investigate anything suspicious, inconsistent, or error-prone, and note the\n  mistakes or pitfalls you find explicitly;\n- predict the kinds of questions that could plausibly be asked, and prepare for\n  them by working out what they would need;\n- double-check your earlier work each time you continue, and note which\n  earlier findings turned out not to be useful."
REFLECT_USER = "Here is the context:\n\n<context>\n{context}\n</context>"


def reflect_user(context, explore=""):
    explore = (explore or "").strip()
    return REFLECT_USER.format(context=context) + ("\n\n" + explore if explore else "")


REFLECT_VARIANT_TAIL = {
    "neutral": "",
    "anticipate": "\n\nWork in this order. First, list the five most likely questions the future agent\ncould be asked about this material, from most to least likely. Then prepare for\nthem one at a time: work each likely question through to a definite result and\nrecord that result next to the question. If budget remains, extend the list.",
    "noanticipate": "\n\nDo NOT try to guess which question will be asked, and do NOT work toward or\nstate any candidate final answer. Build general understanding only: definitions,\nthe structure of the material, general relations and derived quantities that\nhold regardless of what is asked, and the pitfalls a reader could fall into.",
}


def reflect_system(variant="neutral"):
    return REFLECT_SYSTEM + REFLECT_VARIANT_TAIL[variant]


def solver_system(subject, variant="neutral"):
    return (subject + (THINK_SYSTEM_TAIL_LEGACY if variant == "legacy" else THINK_SYSTEM_TAIL)).lstrip()


STUDY_CONTINUATIONS = (
    "Keep studying the material. There is no question yet.",
    "Continue studying from where you stopped.",
    "Keep exploring the material.",
)
CONTINUATIONS = (
    "Keep reasoning. Do not answer yet.",
    "Continue your reasoning from where you stopped. Do not answer yet.",
    "Keep thinking this through. Do not answer yet.",
)
THINK_SYSTEM_TAIL = "\n\nA memory block may be provided. It is the record of an earlier agent that\nstudied the same material without seeing your question -- it was told only\nthat questions would be asked later, by someone else. It may contain results,\nstructure or warnings that bear on your question, or nothing that does. Use it\nas you judge best."
THINK_SYSTEM_TAIL_LEGACY = "\n\nA memory block may be provided. It is the record of an earlier agent that\nstudied the same material but did NOT see your question -- it was told only that\nquestions would be asked later, by someone else. Its notes are general\npreparation, not an answer to what you were asked: they may not cover your\nquestion at all, and anything in them that looks close may have been worked out\nfor a different purpose.\n\nSo treat the block as leads to check, never as work already done on your behalf.\nWhatever you can establish for yourself, establish it yourself -- using the\ntools you have, if you have any -- rather than leaning on the block. Check it\nfor relevant quantities, structure, warnings, and intermediate reasoning that\ncan help answer the question, and see if that information is correct before\nusing it. Always reason out loud before using any information. If you use any\nnumbers from the memory block, first recompute and double check them."
SOLVE_PHASE = "Reason out loud, step by step. Do not state a final answer yet."
NEUTRAL_SYSTEM = "Write a block of general advice for an agent that will answer questions about\nsome material it can inspect. Do not refer to any specific dataset, document,\ndatabase or narrative -- you have not been shown any. Write only generic,\ntransferable procedural advice about how to read material carefully, check\nintermediate results, avoid common reasoning errors, and structure an answer.\n\nWrite it between <memory> and </memory> tags. Output nothing else."
TRACE_HEADER = "Study record of an earlier agent that examined this material without seeing the question:"
TRACE_NOTE = "[note]"
TRACE_QUERY = "[query {name}]"
TRACE_RESULT = "[result]"
ANSWER_REQUEST = "Stop. The reasoning phase is over. Do not reason further, do not explain, and\ndo not restate the question. Tools are no longer available: do not call a\ntool and do not type tool-call syntax. Based only on the reasoning above,\noutput the final answer immediately. If your reasoning did not reach a\ndefinite answer, output your single best guess in the required format.\n\n{format}\n\nWrite the answer between A SINGLE PAIR of <answer> and </answer> tags: the\ntags appear exactly once, everything belongs inside them, and nothing at all\nis output outside them. Do not wrap the whole answer in ``` fences."
_TAGS_TAIL = "Write the answer between A SINGLE PAIR of <answer> and </answer> tags: the\ntags appear exactly once, everything belongs inside them, and nothing at all\nis output outside them."
_FENCES_LINE = " Do not wrap the whole answer in ``` fences."
_NO_EXPLAIN = "Do not reason further, do not explain, and\ndo not restate the question."
_NO_EXPLAIN_OK = "Do not reason further and do not restate\nthe question."
assert _TAGS_TAIL + _FENCES_LINE in ANSWER_REQUEST and _NO_EXPLAIN in ANSWER_REQUEST
ANSWER_REQUEST_NOTAGS = ANSWER_REQUEST.replace(_TAGS_TAIL + _FENCES_LINE, "Output the answer and nothing else.")


def answer_nudge(format_line, tags=True, explains=False, fences=False):
    t = ANSWER_REQUEST if tags else ANSWER_REQUEST_NOTAGS
    if explains:
        t = t.replace(_NO_EXPLAIN, _NO_EXPLAIN_OK)
    if fences:
        t = t.replace(_FENCES_LINE, "")
    return t.format(format=format_line)


def extract_answer(text):
    import re

    t = text or ""
    if "<answer>" not in t:
        return (t.strip(), False)
    parts = re.findall("<answer>(.*?)</answer>", t, re.S)
    tail = t.rsplit("<answer>", 1)[1]
    if "</answer>" not in tail:
        if not parts:
            tail = re.sub("\\n{3,}", "\n\n", t.split("<answer>", 1)[1].replace("<answer>", "\n\n"))
        parts.append(tail)
    return ("\n\n".join((p.strip() for p in parts if p.strip())).strip(), True)


ARTIFACT_REQUEST = 'Stop studying now and write your notes, as a single memory block. It will be\nstored and handed to a different agent as the ONLY notes it gets.\n\n{reader}\n\nWhat the reader does NOT have: this conversation. It sees none of your earlier\nmessages, none of your reasoning, none of your tool calls or their outputs,\nand no file you wrote or left in your workspace during the study -- your\nworkspace is discarded. Nothing outside the memory block survives this turn.\nA name, path, number or conclusion you leave out is lost to the reader, and\na pointer such as "see above", "as computed earlier" or "the file I wrote"\npoints at nothing. Spell it out in the block itself.\n\nThis turn is a WRITE-UP, not more study. You have NO tools in this turn: do\nnot call one, do not write code or commands to run, and do not describe what\nyou would check next. Do not reason further, do not open any new line of\ninvestigation, and do not work anything out now that you did not already\nestablish. Copy the exact names, paths and numbers you already computed\nrather than re-deriving them; if you never verified something, write that it\nis unverified instead of settling it here.\n\nWrite ONLY what your study produced and the reader could not cheaply\nrecompute: conclusions you reached, quantities you actually computed,\nstructure you had to work out, traps you hit. Do NOT restate, quote or\nsummarise material the reader already has in front of it -- copying it back\nspends the reader\'s attention on something already there and crowds out what\nyou learned.\n\n{length}\n\nWrite it between <memory> and </memory> tags. Output nothing else: no\npreamble before <memory>, no tool call, no text after </memory>.'
READER_SAME_MATERIAL = "That agent must answer questions about the full material. It will be given the SAME material you were given, in full, alongside your notes -- it has seen everything you have seen."


def artifact_request(reader, cap=None):
    length = (
        f"Your notes must fit in {cap} tokens (roughly {int(cap * 0.75)} words). Going over means the notes are CUT OFF mid-sentence and the reader loses the end, so decide what matters most and write only that. Anything that does not fit is lost."
        if cap
        else "There is no length limit, but your notes should reflect the study you actually did: a short study yields short notes."
    )
    return ARTIFACT_REQUEST.format(reader=reader, length=length)
