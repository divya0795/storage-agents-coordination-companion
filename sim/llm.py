"""Local language-model backend (MLX), greedy decoding, with token accounting.

Every call is single-turn: a system message and one user message holding all telemetry. The
model never calls read tools; the simulator puts the state in the prompt and returns outcomes in
the next prompt ("Outcome of your previous actions") or, under leases, in one retry turn.
"""
from __future__ import annotations

import time


class MLXChat:
    def __init__(self, path: str, max_tokens: int = 256):
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler
        self._gen = generate
        self.model, self.tok = load(path)
        self.sampler = make_sampler(temp=0.0)
        self.max_tokens = max_tokens

    def chat(self, system: str, user: str) -> dict:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        n_in = len(self.tok.encode(prompt))
        t0 = time.time()
        text = self._gen(self.model, self.tok, prompt=prompt, max_tokens=self.max_tokens, sampler=self.sampler)
        dt = time.time() - t0
        n_out = len(self.tok.encode(text))
        return dict(prompt=user, system=system, text=text, prompt_tokens=n_in, completion_tokens=n_out,
                    seconds=round(dt, 3))


class EchoChat:
    """Test double: returns the first candidate of each list (no model). For plumbing tests only."""

    def chat(self, system: str, user: str) -> dict:
        import re
        acts = []
        if "repair agent" in system:
            for m in re.finditer(r"^pg (\d+): \d/3", user, re.M):
                acts.append(int(m.group(1)))
        elif "tiering agent" in system:
            m = re.search(r"Promotion candidates.*?\npg (\d+)", user, re.S)
            if m:
                acts.append({"op": "promote", "pg": int(m.group(1))})
        elif "rebalancing agent" in system:
            m = re.search(r"^pg (\d+) d(\d+) .*?-> d(\d+)", user, re.M)
            if m:
                acts.append({"op": "move", "pg": int(m.group(1)), "src": int(m.group(2)), "dst": int(m.group(3))})
        if acts and isinstance(acts[0], int):
            acts = [{"op": "rebuild", "pgs": acts, "priority": "high"}]
        if "supervisor" in system:
            n = len(re.findall(r"^\d+\. \[", user, re.M))
            text = '{"approve":[%s]}' % ",".join(str(i) for i in range(1, n + 1))
        else:
            import json
            text = json.dumps({"actions": acts})
        return dict(prompt=user, system=system, text=text, prompt_tokens=len(user) // 4,
                    completion_tokens=len(text) // 4, seconds=0.0)
