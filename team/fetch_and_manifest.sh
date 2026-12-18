#!/usr/bin/env bash
# Download the OOF/test logits of the Modal 5-fold jobs (no weights) and write team/work/sent_manifest.json.
# Run from sentiment/ (bash ../team/fetch_and_manifest.sh <job> ...). Test logits in the manifest = soup (1 checkpoint, deployable), not the 5-fold average.
set -e
export PYTHONIOENCODING=utf-8 MSYS_NO_PATHCONV=1
M=${MODAL:-modal}            # modal CLI
A=../team/work/arena/sentiment
for d in "$@"; do
  mkdir -p "$A/$d/soup"
  for f in oof_logits.npy oof_mask.npy test_logits_foldavg.npy; do
    $M volume get --force headlines-vol "/sentiment/outputs/$d/$f" "$A/$d/$f"
  done
  for f in test_logits.npy meta.json; do
    $M volume get --force headlines-vol "/sentiment/outputs/$d/soup/$f" "$A/$d/soup/$f"
  done
done
${PYTHON:-python} - <<'EOF'
import json, glob, os
A = "../team/work/arena/sentiment"; out = []
for d in sorted(glob.glob(f"{A}/*/soup/meta.json")):
    m = json.load(open(d, encoding="utf-8"))
    sub = os.path.basename(os.path.dirname(os.path.dirname(d)))
    out.append({"name": f"{sub} [{m['id']}]", "subdir": sub, "params": m["param_count"],
                "val_logits": f"work/arena/sentiment/{sub}/oof_logits.npy",
                "test_logits": f"work/arena/sentiment/{sub}/soup/test_logits.npy", "val_ids": None})
for tag, name in [("tfidf", "TF-IDF + LogReg C=10"), ("svm", "TF-IDF + LinearSVC C=3")]:
    m = json.load(open(f"{A}/{tag}_meta.json"))
    out.append({"name": name, "subdir": tag, "params": m["params"], "val_logits": f"work/arena/sentiment/{tag}_oof.npy",
                "test_logits": f"work/arena/sentiment/{tag}_test.npy", "val_ids": None})
json.dump(out, open("../team/work/sent_manifest.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
for e in out: print(f"{e['name']:45s} {e['params']:>12,}")
EOF
