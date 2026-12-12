# Replays the agent protocol of app/agents.py on the 74 annotated correction answers.
# The agents communicate through the same message bus and contract net as in the app.
# The judge agent returns the labels that Qwen2.5-14B-Instruct (prompt P1) gave in MGS-16,
# so the run is deterministic and needs no GPU. The off-task guard never fires on these
# answers (lowest calibrated similarity 0.33) and is therefore bypassed (similarity 1.0).
# Inputs (not public, available on request): ext_merged.csv, llm_judge_open_output.csv
# Usage: python agent_protocol_replay.py <ext_merged.csv> <llm_judge_open_output.csv>
import sys, os, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app"))
from agents import Bus, Episode, FormAgent, LearnerInterface
d = pd.read_csv(sys.argv[1])
q = pd.read_csv(sys.argv[2]); q = q[q.prompt == "P1_with_guideline"].set_index("id").llm_label
LAB = {"uncorrected": 0, "partially_corrected": 1, "fully_corrected": 2}

class StoredJudge:                     # judge agent replaying stored Qwen2.5-14B (P1) labels
    name, topics = "judge", ()
    def on_message(self, ep, m):
        return self.bus.post(ep, self.name, m.sender, "inform", label=q[ep.item], reason="stored")
class NoGuardMeaning:                  # meaning agent: similarity only, never bids
    name, topics = "meaning", ()
    def on_message(self, ep, m):
        return self.bus.post(ep, self.name, m.sender, "inform", similarity=1.0)

def society(mode):
    bus = Bus()
    learner = bus.register(LearnerInterface()); bus.register(NoGuardMeaning()); bus.register(FormAgent(mode))
    if mode != "off": bus.register(StoredJudge())
    return learner

for mode in ["off", "escalate", "consensus"]:
    learner = society(mode); rows = []
    for _, r in d.iterrows():
        ep = Episode(r["category"], r["answer"], r["source"]); ep.item = r["id"]
        learner.submit(ep, r["category"], r["reference"])
        res = ep.results["verdict"]
        rows.append((r["split"], int(r["cons"]), LAB[res.label], res.details["status"], len(ep.log)))
    O = pd.DataFrame(rows, columns=["split", "cons", "pred", "status", "messages"])
    for sp in ["dev", "test"]:
        o = O[O.split == sp]; c = o[o.status == "committed"]
        print(f"{mode:9s} {sp:4s} decided={len(c)/len(o):.3f} accuracy_on_decided={(c.pred == c.cons).mean():.3f} "
              f"errors={(c.pred != c.cons).sum()} messages/answer={o.messages.mean():.1f}")
