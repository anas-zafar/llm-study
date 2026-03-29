import json, glob, os

raw_dir = "../results/raw_responses"
files = sorted(glob.glob(os.path.join(raw_dir, "**", "*.jsonl"), recursive=True))

total_success = 0
total_errors = 0

for f in files:
    with open(f, "r", encoding="utf-8-sig") as fh:
        lines = [json.loads(l) for l in fh if l.strip()]

    errors = [l for l in lines if l["model_response"].startswith("ERROR:")]
    successes = [l for l in lines if not l["model_response"].startswith("ERROR:")]
    unique_ids = set(l["question_id"] for l in lines)
    run = os.path.basename(f)

    print(f"{run}")
    print(f"  Total lines: {len(lines)} | Unique QIDs: {len(unique_ids)} | Success: {len(successes)} | Errors: {len(errors)}")
    if errors:
        error_qids = sorted(set(l["question_id"] for l in errors))
        print(f"  Error QIDs: {error_qids}")
    print()

    total_success += len(successes)
    total_errors += len(errors)

print(f"OVERALL: {total_success} successful responses, {total_errors} errors across all files")
