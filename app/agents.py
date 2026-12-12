# ============================================================
# AGENTS — a society of agents that coordinate by messages (no central router)
#
# Message bus (Bus): every agent registers with the bus and subscribes to topics.
# A message is addressed either to one agent or broadcast ('*') to the
# subscribers of a topic. All messages of one answer are kept in the Episode
# log (blackboard), stored with the answer.
#
# Flow for one learner answer
#  1. Task allocation by contract net (FIPA): the learner interface broadcasts a
#     call for proposals (cfp) on topic 'assessment'. Each assessing agent
#     declares its own competence for the exercise (propose) or declines
#     (refuse). The most competent agent is awarded the task (accept-proposal).
#  2. FormAgent (correction exercises) asks the MeaningAgent for an off-task
#     check and, when unsure, REQUESTS a second opinion from the JudgeAgent:
#       agreement -> verdict committed ; disagreement -> verdict UNCERTAIN ;
#       judge refuses -> the form agent decides alone.
#  3. The awarded agent broadcasts its verdict on topic 'verdict'. The agents
#     subscribed to it act on their own: Teacher writes feedback, Reporter
#     queues uncertain verdicts for the human teacher, Planner updates the
#     level with committed verdicts only.
#
# Coordination modes (env COORDINATION):
#   'escalate'  (default) ask the judge only when the form verdict is partial
#   'consensus' ask the judge for every correction answer
#   'off'       no judge
# ============================================================
import json, os, re, time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Optional

from evaluator_v2 import (FormAgent as _FormCore, MeaningAgent as _MeaningCore, EvalResult,
                          STRICT_CATEGORIES, LABEL_SCORE, cefr_of)

COORDINATION = os.environ.get('COORDINATION', 'escalate')
LABELS = ('fully_corrected', 'partially_corrected', 'uncorrected')

# ------------------------------------------------------------------ messages and bus
@dataclass
class Message:
    sender: str
    receiver: str              # agent name, or '*' for a broadcast on a topic
    performative: str          # cfp | propose | refuse | accept-proposal | reject-proposal | request | inform
    content: dict
    t: float = field(default_factory=time.time)

class Episode:
    """Blackboard of one answer: the exercise, the answer, the context given by the
    interface, the results written by the agents and all messages."""
    def __init__(self, exercise, answer, source, ctx=None):
        self.exercise, self.answer, self.source = exercise, answer, source
        self.ctx = ctx or {}
        self.results = {}
        self.log: List[Message] = []
    def send(self, sender, receiver, performative, **content):
        m = Message(sender, receiver, performative, content); self.log.append(m); return m
    def trace(self):
        return [{'from': m.sender, 'to': m.receiver, 'act': m.performative,
                 **{k: v for k, v in m.content.items() if k not in ('result',)}} for m in self.log]

class Bus:
    """Delivers messages. Agents are found by name or by topic subscription;
    the sender never needs to know which agents exist."""
    def __init__(self):
        self.agents, self.subs = {}, defaultdict(list)
    def register(self, agent):
        agent.bus = self
        self.agents[agent.name] = agent
        for t in getattr(agent, 'topics', ()):
            self.subs[t].append(agent)
        return agent
    def has(self, name):
        return name in self.agents
    def post(self, ep, sender, receiver, performative, **content):
        """Logs a reply (or a one-way message) and returns it; not delivered further."""
        return ep.send(sender, receiver, performative, **content)
    def ask(self, ep, sender, receiver, performative, **content):
        """Point-to-point message that expects a reply; None if no such agent."""
        m = ep.send(sender, receiver, performative, **content)
        a = self.agents.get(receiver)
        return a.on_message(ep, m) if a is not None else None
    def broadcast(self, ep, sender, topic, performative, **content):
        """Broadcast on a topic; returns the replies of the subscribers."""
        m = ep.send(sender, '*', performative, topic=topic, **content)
        replies = []
        for a in list(self.subs[topic]):
            if a.name != sender:
                r = a.on_message(ep, m)
                if r is not None: replies.append(r)
        return replies

# ------------------------------------------------------------------ judge agent
JUDGE_PROMPT = """You are an English teacher grading correction exercises.
For EACH item, the learner had to correct the erroneous sentence (SOURCE); REFERENCE is the expected correction.
Judge each ANSWER independently with exactly one label:
- "fully_corrected": every error of the source is fixed (minor punctuation/capitalisation ignored)
- "partially_corrected": some but not all errors are fixed
- "uncorrected": no error is fixed, or the answer is unrelated
ANNOTATION GUIDELINE (the same written guideline was given to the human annotators)
For each item you see the sentence with errors given to the learner (SOURCE), the expected correction (REFERENCE) and the learner's answer (ANSWER). Choose exactly one label:
- "fully_corrected": all the errors targeted by the exercise are corrected.
- "partially_corrected": some of the targeted errors are corrected, but not all; or the learner attempted the right correction with a typo.
- "uncorrected": none of the targeted errors is corrected, or the answer is unrelated to the exercise.
Rules:
- The targeted errors are those that distinguish the SOURCE from the REFERENCE.
- Ignore punctuation, capitalisation and spacing.
- A correct answer phrased differently from the REFERENCE counts as corrected.
- Judge each answer on its own.
- In case of doubt, choose the closest label.

Items:
- id 1 | type: {category} | SOURCE: {source} | REFERENCE: {reference} | ANSWER: {answer}
Reply in JSON only: a list with one object per item, in the same order:
[{{"id": 1, "label": "...", "reason": "<one short sentence>"}}]"""

class JudgeAgent:
    """LLM judge (prompt P1 of the paper). Backends, chosen by env JUDGE_BACKEND:
       'hf'     : Hugging Face Inference API (env HF_TOKEN, model env JUDGE_MODEL,
                  default Qwen/Qwen2.5-14B-Instruct), greedy decoding
       'local'  : the model runs inside the Space on ZeroGPU (judge_local.py)
       'gemini' : the Gemini client already used by the Teacher
       'none'   : always refuses."""
    name = 'judge'
    topics = ()
    def __init__(self, gemini_client=None):
        self.backend = os.environ.get('JUDGE_BACKEND', 'hf' if os.environ.get('HF_TOKEN') else
                                      ('gemini' if gemini_client else 'none'))
        self.model = os.environ.get('JUDGE_MODEL', 'Qwen/Qwen2.5-14B-Instruct' if self.backend == 'hf'
                                    else 'gemini-3.6-flash')
        self.gemini = gemini_client
        self._hf = None
        self._local = None
        if self.backend == 'local':
            try:
                import judge_local            # loads the model at start-up (ZeroGPU)
                self._local = judge_local
                self.model = judge_local.MODEL_ID
            except Exception as e:
                print(f"[JudgeAgent] local model could not be loaded -> {type(e).__name__}: {str(e)[:300]}", flush=True)
                self.backend = 'gemini' if gemini_client else 'none'
        print(f"[JudgeAgent] backend={self.backend} model={self.model}", flush=True)

    def _ask_hf(self, prompt):
        if self._hf is None:
            from huggingface_hub import InferenceClient
            self._hf = InferenceClient(token=os.environ.get('HF_TOKEN'), timeout=60)
        out = self._hf.chat_completion(messages=[{'role': 'user', 'content': prompt}], model=self.model,
                                       max_tokens=200, temperature=0.0)
        return out.choices[0].message.content

    def _ask_gemini(self, prompt):
        from google.genai import types
        return self.gemini.models.generate_content(model=os.environ.get('JUDGE_GEMINI_MODEL', 'gemini-3.6-flash'),
                                                  contents=prompt,
                                                  config=types.GenerateContentConfig(temperature=0)).text

    def _ask(self, prompt):
        """Returns (text, backend actually used). Falls back to Gemini when the
        local/HF backend fails and a Gemini client exists."""
        errors = []
        if self.backend == 'local':
            try:
                return self._local.generate(prompt), f'local:{self._local.MODEL_ID}'
            except Exception as e:
                errors.append(f'local: {type(e).__name__}: {str(e)[:200]}')
                print(f"[JudgeAgent] local backend failed -> {errors[-1]}", flush=True)
                import traceback                          # full diagnostic for ZeroGPU errors
                print("[JudgeAgent] DIAG args=", repr(getattr(e, 'args', None))[:1500], flush=True)
                for k in ('__cause__', '__context__'):
                    sub = getattr(e, k, None)
                    if sub is not None:
                        print(f"[JudgeAgent] DIAG {k}= {type(sub).__name__}: {str(sub)[:1500]}", flush=True)
                print("[JudgeAgent] DIAG traceback:\n" + traceback.format_exc()[-3000:], flush=True)
        if self.backend == 'hf':
            try:
                return self._ask_hf(prompt), f'hf:{self.model}'
            except Exception as e:
                errors.append(f'hf:{self.model}: {type(e).__name__}: {str(e)[:200]}')
                print(f"[JudgeAgent] HF backend failed -> {errors[-1]}", flush=True)
        if self.backend in ('local', 'hf', 'gemini') and self.gemini is not None:
            try:
                return self._ask_gemini(prompt), 'gemini:' + os.environ.get('JUDGE_GEMINI_MODEL', 'gemini-3.6-flash')
            except Exception as e:
                errors.append(f'gemini: {type(e).__name__}: {str(e)[:200]}')
                print(f"[JudgeAgent] Gemini backend failed -> {errors[-1]}", flush=True)
        raise RuntimeError(' | '.join(errors) or 'no judge backend')

    def on_message(self, ep, req):
        if req.performative != 'request': return None
        c = req.content
        try:
            txt, used = self._ask(JUDGE_PROMPT.format(category=c['category'], source=c['source'],
                                                      reference=c['reference'], answer=c['answer']))
            js = json.loads(re.search(r'\[.*\]', txt, re.S).group(0))[0]
            label = str(js['label']).strip().lower()
            if label not in LABELS: raise ValueError(f'invalid label {label}')
            print(f"[JudgeAgent] {used} -> {label}", flush=True)
            return self.bus.post(ep, self.name, req.sender, 'inform', label=label, backend=used,
                                 reason=str(js.get('reason', ''))[:200])
        except Exception as e:
            print(f"[JudgeAgent] refuse: {str(e)[:300]}", flush=True)
            return self.bus.post(ep, self.name, req.sender, 'refuse', reason=f'judge unavailable: {str(e)[:200]}')

# ------------------------------------------------------------------ meaning agent
class MeaningAgent:
    """Assesses meaning (translation, writing). Generalist: it bids on every
    exercise with a lower competence than a specialist, so it takes over when no
    specialist is present. Also answers similarity requests (off-task check)."""
    name = 'meaning'
    topics = ('assessment',)
    COMPETENCE = 0.5
    def __init__(self, head_path):
        self.core = _MeaningCore(head_path)
    def on_message(self, ep, m):
        c = m.content
        if m.performative == 'cfp':
            return self.bus.post(ep, self.name, m.sender, 'propose', competence=self.COMPETENCE)
        if m.performative == 'request' and c.get('task') == 'similarity':
            return self.bus.post(ep, self.name, m.sender, 'inform',
                                 similarity=self.core.similarity(c['reference'], c['answer']))
        if m.performative == 'accept-proposal':
            res = self.core.evaluate(ep.answer, c['reference'])
            res.details['status'] = 'committed' if res.label != 'incomplete' else 'not_scored'
            return publish_verdict(self, ep, res)
        return None

# ------------------------------------------------------------------ form agent
class FormAgent:
    """Specialist of correction exercises. Owns the decision to ask for help
    and to declare a verdict uncertain."""
    name = 'form'
    topics = ('assessment',)
    OFF_TASK = 0.30
    def __init__(self, mode=COORDINATION):
        self.core, self.mode = _FormCore(), mode

    def on_message(self, ep, m):
        if m.performative == 'cfp':
            if m.content['category'] in STRICT_CATEGORIES:
                return self.bus.post(ep, self.name, m.sender, 'propose', competence=1.0)
            return self.bus.post(ep, self.name, m.sender, 'refuse', reason='not a correction exercise')
        if m.performative == 'accept-proposal':
            return publish_verdict(self, ep, self.assess(ep, m.content))
        return None

    def assess(self, ep, c):
        res = self.core.evaluate(ep.answer, c['reference'], ep.source)
        res.details['status'] = 'committed'
        if res.label == 'incomplete':
            res.details['status'] = 'not_scored'
            return res
        # 1. off-task check, delegated to the meaning agent (if present)
        rep = self.bus.ask(ep, self.name, 'meaning', 'request', task='similarity',
                           reference=c['reference'], answer=ep.answer)
        sim = rep.content['similarity'] if rep is not None else 1.0
        res.raw_score = sim
        if sim < self.OFF_TASK and res.label != 'fully_corrected':
            res.label, res.score, res.score_pct, res.cefr = 'off_task', 0.0, 0.0, 'A1'
            res.feedback = "Réponse sans rapport avec la phrase de l'exercice."
            res.xai_explanation = f"Sens très éloigné de la phrase attendue ({sim*100:.0f}%)."
            return res
        # 2. second opinion when unsure
        ask = self.bus.has('judge') and (self.mode == 'consensus' or
                                         (self.mode == 'escalate' and res.label == 'partially_corrected'))
        if ask:
            rep = self.bus.ask(ep, self.name, 'judge', 'request', category=c['category'],
                               source=ep.source or '', reference=c['reference'], answer=ep.answer)
            if rep is not None and rep.performative == 'inform':
                res.details['judge_label'] = rep.content['label']
                if rep.content['label'] != res.label:
                    res.details['status'] = 'uncertain'
                    res.xai_explanation += (" Avis divergent de l'agent juge : verdict incertain, "
                                            "transmis à l'enseignant ; il ne modifie pas votre niveau.")
            else:
                res.details['judge_label'] = None      # judge refused: the form agent decides alone
                res.details['judge_refused'] = True
        return res

def publish_verdict(agent, ep, res):
    """The awarded agent broadcasts its verdict; subscribers act on it."""
    ep.results['verdict'] = res
    status = res.details.get('status', 'committed')
    agent.bus.broadcast(ep, agent.name, 'verdict', 'inform', result=res, label=res.label,
                        score=round(float(res.score), 3), status=status)
    return agent.bus.post(ep, agent.name, 'learner', 'inform', result=res, label=res.label, status=status)

# ------------------------------------------------------------------ agents acting on verdicts
class TeacherAgent:
    """Writes feedback for every scored verdict (wraps the Gemini teacher)."""
    name = 'teacher'
    topics = ('verdict',)
    def __init__(self, teacher):
        self.teacher = teacher
    def on_message(self, ep, m):
        if m.performative != 'inform' or m.content['status'] == 'not_scored' or self.teacher is None:
            return None
        res = m.content['result']
        ep.results['feedback'] = self.teacher.get_feedback(ep.ctx['exercise'], ep.answer, res.score,
                                                           res.xai_explanation)
        return self.bus.post(ep, self.name, 'learner', 'inform', feedback='written')

class ReporterLiveAgent:
    """Queues uncertain verdicts for review by the human teacher."""
    name = 'reporter'
    topics = ('verdict',)
    def on_message(self, ep, m):
        if m.performative == 'inform' and m.content['status'] == 'uncertain':
            ep.results['queued_for_review'] = True
            return self.bus.post(ep, self.name, 'human_teacher', 'inform', review='queued', label=m.content['label'])
        return None

class PlannerAgent:
    """Records every scored answer; only committed verdicts update the level."""
    name = 'planner'
    topics = ('verdict',)
    def __init__(self, profiler):
        self.profiler = profiler
    def on_message(self, ep, m):
        if m.performative != 'inform' or m.content['status'] == 'not_scored' or self.profiler is None:
            return None
        res, status = m.content['result'], m.content['status']
        x = ep.ctx
        ep.results['profile'] = self.profiler.update(
            x['name'], res.score, x['exercise_type'], x['cefr'], ep.answer, count=(status == 'committed'),
            label=res.label, agent=res.agent, raw_semantic_score=res.raw_score,
            remaining_errors=res.details.get('remaining'), status=status,
            judge_label=res.details.get('judge_label'), agent_trace=ep.trace(), **x.get('meta', {}))
        return self.bus.post(ep, self.name, 'learner', 'inform', counted=(status == 'committed'),
                             level=ep.results['profile'].current_cefr)

# ------------------------------------------------------------------ learner interface (initiator)
class LearnerInterface:
    """Initiator of the contract net for each answer. It does not know which
    agents exist: it broadcasts a call for proposals and awards the task to the
    most competent bidder."""
    name = 'learner'
    topics = ()
    def on_message(self, ep, m):
        return None
    def submit(self, ep, category, reference):
        bids = self.bus.broadcast(ep, self.name, 'assessment', 'cfp', category=category)
        offers = [b for b in bids if b.performative == 'propose']
        if not offers:
            raise RuntimeError('no agent can assess this exercise')
        best = max(offers, key=lambda b: b.content['competence'])
        for b in offers:
            if b is not best:
                self.bus.post(ep, self.name, b.sender, 'reject-proposal')
        return self.bus.ask(ep, self.name, best.sender, 'accept-proposal',
                            category=category, reference=reference)

# ------------------------------------------------------------------ society
class Society:
    """Creates the bus and registers the agents. The interface only submits answers."""
    def __init__(self, head_path, gemini_client=None, mode=COORDINATION, teacher=None, profiler=None):
        self.bus = Bus()
        self.mode = mode
        self.learner = self.bus.register(LearnerInterface())
        self.meaning = self.bus.register(MeaningAgent(head_path))
        self.form = self.bus.register(FormAgent(mode))
        if mode != 'off':
            self.bus.register(JudgeAgent(gemini_client))
        self.bus.register(TeacherAgent(teacher))
        self.bus.register(ReporterLiveAgent())
        self.bus.register(PlannerAgent(profiler))     # last: its record holds the full trace
        print(f"[Society] agents={list(self.bus.agents)} coordination mode = {mode}", flush=True)

    def submit(self, exercise_type, reference, answer, source, ctx=None):
        ep = Episode(exercise_type, answer, source, ctx)
        self.learner.submit(ep, exercise_type, reference)
        res: EvalResult = ep.results['verdict']
        status = res.details.get('status', 'committed') if res.label != 'incomplete' else 'not_scored'
        return res, status, ep

    def assess(self, exercise_type, reference, answer, source):
        """Assessment only (no teacher, planner or reporter action): used offline."""
        res, status, ep = self.submit(exercise_type, reference, answer, source)
        return res, status, ep.trace()
