"""Build the input packet for GPT's independent recomputation from raw logs (decision log 10.53).

Purpose: let a second implementation recompute G per world, and psi_SR and psi_A, from the original consultation
events, without any value produced by the production analysis. This script therefore imports nothing from the
m2m package or the analysis scripts. It uses only the standard library, reads each original event log as bytes,
verifies the file's SHA-256 against the frozen final data manifest, and copies selected lines byte for byte.

Selection: every core evaluation world, both families, both tally formats. A core world is a completed analysis
world (not a prefix) whose world_manifest config has cell in {W1, W2, W4, W5}, reply_format "assessment" and
tally_format "session" or "phase". The plain-reply validation arm (W4@plain) is excluded.

Lines copied verbatim, in original order: world_manifest (config, seed, cell), tape (focal identity, among other
tape fields), every choice event, and world_complete. No line is parsed and re-serialized. Nothing computed from
the events is written.

Usage: python3 scripts/extract_recomputation_packet.py MANIFEST_JSON RUNS_EVALUATION_DIR OUT_DIR
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

KEEP = {"world_manifest", "tape", "choice", "world_complete"}
CORE = {"W1", "W2", "W4", "W5"}


def main(manifest_path, runs_dir, out_dir):
    man = json.loads(Path(manifest_path).read_text())
    runs, out = Path(runs_dir), Path(out_dir)
    (out / "extract").mkdir(parents=True, exist_ok=True)
    handles, index, bad = {}, [], []
    for rel, sha in sorted(man["event_logs"].items()):
        fam = rel.split("/")[0]
        if Path(rel).parent.name.startswith("prefix-"):
            continue
        raw = (runs / rel).read_bytes()
        got = hashlib.sha256(raw).hexdigest()
        if got != sha:
            bad.append(rel)
            continue
        lines = raw.split(b"\n")
        first = json.loads(lines[0])
        cfg = first["payload"]["config"]
        if first["type"] != "world_manifest" or cfg["cell"] not in CORE or cfg.get("reply_format") != "assessment":
            continue
        fmt = cfg.get("tally_format", "session")
        key = f"{fam}__{fmt}__{cfg['cell']}"
        if key not in handles:
            handles[key] = open(out / "extract" / f"{key}.jsonl", "wb")
        fh = handles[key]
        n = 0
        kept_types = {}
        for ln in lines:
            if not ln.strip():
                continue
            # type is read from the parsed line only to select it; the bytes written are the original line
            t = json.loads(ln)["type"]
            if t in KEEP:
                fh.write(ln + b"\n")
                n += 1
                kept_types[t] = kept_types.get(t, 0) + 1
        index.append({"family": fam, "world_id": first["world_id"], "seed": first["payload"]["seed"],
                      "cell": cfg["cell"], "tally_format": fmt, "extract_file": f"extract/{key}.jsonl",
                      "lines": n, "choice_lines": kept_types.get("choice", 0),
                      "source_log": rel, "source_sha256": sha, "source_bytes": len(raw), "source_verified": True})
    for fh in handles.values():
        fh.close()
    if bad:
        raise SystemExit(f"hash mismatch against the frozen manifest: {bad[:5]} ({len(bad)} files); no packet")
    with open(out / "world_index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(index[0]))
        w.writeheader()
        w.writerows(index)
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "PACKET-MANIFEST.json")
    pm = {"description": "SHA-256 of every packet file. Source logs verified against final_data_manifest.json "
                         "before extraction.",
          "final_data_manifest_sha256": hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
          "n_worlds": len(index),
          "files": {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    (out / "PACKET-MANIFEST.json").write_text(json.dumps(pm, indent=1))
    print("worlds", len(index), "files", len(files))


if __name__ == "__main__":
    main(*sys.argv[1:4])
