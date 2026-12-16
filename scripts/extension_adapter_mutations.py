"""Mutation check for the extension adapters (decision log 10.83). Same machinery as scripts/mutation_suite.py: each
mutant introduces one consequential error into a copy of the tree and the full test suite is run on the copy. The
recorded results of the original suite (analysis/verification/mutation_results.json) are not touched.
Usage: PYTHONPATH=src python3 scripts/extension_adapter_mutations.py
Output: analysis/verification/extension_adapter_mutations.json
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mutation_suite as ms  # noqa: E402

G = "src/m2m/adapters/gemini_provider.py"
C = "src/m2m/adapters/openai_compatible_provider.py"
MUTANTS = {
    "gemini_sends_temperature": (G, '        gc = {"maxOutputTokens": max_tokens, "thinkingConfig": dict(self.thinking)}',
                                 '        gc = {"maxOutputTokens": max_tokens, "thinkingConfig": dict(self.thinking), "temperature": 1.0}',
                                 "a sampling parameter is sent, against the call protocol"),
    "gemini_thinking_not_sent": (G, '        gc = {"maxOutputTokens": max_tokens, "thinkingConfig": dict(self.thinking)}',
                                 '        gc = {"maxOutputTokens": max_tokens}',
                                 "the model's default thinking applies instead of the recorded setting"),
    "gemini_schema_not_sent": (G, '            gc["responseJsonSchema"] = schema', '            pass',
                               "the reply schema is not enforced by the provider"),
    "gemini_thoughts_in_reply": (G, 'for p in parts if not p.get("thought"))', 'for p in parts)',
                                 "hidden reasoning text is passed to the validator as the reply"),
    "gemini_thoughts_not_billed": (G, '        reas = int(u.get("thoughtsTokenCount", 0) or 0)', '        reas = 0',
                                   "thought tokens are neither measured nor billed"),
    "gemini_quota_not_stopped": (G, '                raise QuotaStop(f"HTTP {status}: {text[:500]}")',
                                 '                raise GeminiHTTPError(status, text)',
                                 "an exhausted quota does not stop the world cleanly"),
    "gemini_key_in_url": (G, '        url = ENDPOINT.format(model=self.model)\n',
                          '        url = ENDPOINT.format(model=self.model) + "?key=" + self._key\n',
                          "the API key is placed in the URL"),
    "compat_schema_not_strict": (C, '"strict": True', '"strict": False', "the host may not enforce the schema"),
    "compat_extra_body_dropped": (C, '            kw["extra_body"] = dict(self.extra_body)', '            pass',
                                  "the recorded host switch (for example thinking off) is not sent"),
    "compat_identity_no_quantization": (C, 'quantization=self.quantization, serving=self.serving)', 'serving=self.serving)',
                                        "the served precision is missing from the run fingerprint"),
    "compat_reasoning_unmeasured": (C, '"reasoning_chars": len(reasoning_text)', '"reasoning_chars": 0',
                                    "returned reasoning text goes unrecorded"),
    "compat_quota_not_stopped": (C, '                raise QuotaStop(str(ex)) from ex\n', '                pass\n',
                                 "an exhausted balance does not stop the world cleanly"),
}
ms.MUTANTS = MUTANTS      # at import, so that spawned worker processes see the extension mutants

if __name__ == "__main__":
    with Pool(6) as pool:
        res = pool.map(ms.run, list(MUTANTS))
    out = {n: {"status": s, "first_failure": d, "file": MUTANTS[n][0], "error_introduced": MUTANTS[n][3]} for n, s, d in res}
    (ms.ROOT / "analysis" / "verification").mkdir(parents=True, exist_ok=True)
    (ms.ROOT / "analysis" / "verification" / "extension_adapter_mutations.json").write_text(json.dumps(out, indent=1))
    for n, s, d in res:
        print(f"{s:22s} {n:36s} {d[:100]}")
