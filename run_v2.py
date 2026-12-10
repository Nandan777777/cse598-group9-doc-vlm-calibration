"""
CSE 598 Group 9 -- final experiment, inference step.

What's new vs. the October toy run (addresses proposal feedback):
  * records each question's document ID (for document-level dev/test split + cluster bootstrap)
  * stronger resolution levels (0.5x was a no-op because Qwen already shrinks pages)
  * second confidence signal: verbalized confidence (model states 0-100)
  * flags broken fp16 outputs ("!!!!" / NaN) instead of silently counting them as wrong
  * saves exact-match correctness alongside ANLS
  * saves crops of degraded pages for visual inspection / slides
  * records a scan-quality (sharpness) score per page, to test a scan-quality gate
  * resumable: if Colab disconnects, rerun the same command and it continues

Colab (T4 GPU):
    !pip install -q -U transformers accelerate datasets
    !N_QUESTIONS=200 python run_v2.py
Then run analyze_v2.py.  ~200 questions takes roughly 60-75 min on a T4.
"""
import io, os, re, math, time, hashlib
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import pandas as pd
import torch
from PIL import Image
from datasets import load_dataset
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-VL-3B-Instruct")
N_QUESTIONS = int(os.environ.get("N_QUESTIONS", 200))
SEED = 0
OUT = "results_v2"
RAW = f"{OUT}/raw_v2.csv"
# condition name -> downscale factor (1.0 = clean). Downscale then upscale back = low-DPI / fax-like blur.
CONDITIONS = {"clean": 1.0, "res_0.35": 0.35, "res_0.25": 0.25, "res_0.15": 0.15, "res_0.10": 0.10}
os.makedirs(f"{OUT}/samples", exist_ok=True)

# ---------------- helpers ----------------
def degrade(img, f):
    img = img.convert("RGB")
    if f == 1.0:
        return img
    w, h = img.size
    small = img.resize((max(1, int(w * f)), max(1, int(h * f))), Image.BILINEAR)
    return small.resize((w, h), Image.BILINEAR)

def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

def anls(pred, gts, tau=0.5):
    p, best = pred.strip().lower(), 0.0
    for g in gts:
        g = g.strip().lower()
        nl = lev(p, g) / max(len(p), len(g), 1)
        best = max(best, 1 - nl if nl < tau else 0.0)
    return best

def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())

def exact(pred, gts):
    return int(any(norm(pred) == norm(g) for g in gts))

def answer_type(gts):
    g = gts[0]
    return "digits" if sum(c.isdigit() for c in g) >= max(1, len(g.replace(" ", "")) // 2) else "text"

def doc_id(ex):
    for k in ("docId", "ucsf_document_id"):
        if ex.get(k) is not None:
            page = ex.get("ucsf_document_page_no", "")
            return f"{ex[k]}_{page}"
    return hashlib.md5(ex["image"].convert("L").resize((64, 64)).tobytes()).hexdigest()[:12]

def sharpness(img):
    """Scan-quality score: variance of the Laplacian (edge strength) on a fixed-width grayscale copy.
    Blurry pages have weak edges -> low score. Cheap, needs no model."""
    import numpy as np
    g = img.convert("L"); w, h = g.size
    g = np.asarray(g.resize((1000, max(1, int(h * 1000 / w)))), dtype=np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())

def is_broken(pred, conf):
    return (not pred.strip()) or bool(re.fullmatch(r"!+", pred.strip())) or conf is None or math.isnan(conf)

# ---------------- model ----------------
if torch.cuda.is_available():
    device = "cuda"
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
elif torch.backends.mps.is_available():
    device, dtype = "mps", torch.float16
else:
    device, dtype = "cpu", torch.float32
print("Running on", device, dtype)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device).eval()
processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=256 * 28 * 28, max_pixels=1024 * 28 * 28)
tok = processor.tokenizer
eos_ids = set(filter(None, [tok.eos_token_id, tok.pad_token_id]))
eos_ids |= set(tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]))
INSTR = "\nAnswer with a short phrase copied from the document. No explanation."

def run(messages, img, max_new):
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[img], return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                         output_scores=True, return_dict_in_generate=True)
    return out, out.sequences[0, inputs["input_ids"].shape[1]:]

@torch.no_grad()
def ask(img, question):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question + INSTR}]}]
    out, gen = run(msgs, img, 24)
    logps = []
    for sc, t in zip(out.scores, gen):
        t = t.item()
        if t in eos_ids:
            break
        logps.append(torch.log_softmax(sc[0].float(), -1)[t].item())
    pred = tok.decode(gen, skip_special_tokens=True).strip()
    conf = math.exp(sum(logps) / len(logps)) if logps else float("nan")
    # verbalized confidence: follow-up turn asking the model how sure it is
    msgs2 = msgs + [{"role": "assistant", "content": [{"type": "text", "text": pred}]},
                    {"role": "user", "content": [{"type": "text", "text":
                     "How confident are you that your answer is correct? Reply with only a number from 0 to 100."}]}]
    _, gen2 = run(msgs2, img, 6)
    vtxt = tok.decode(gen2, skip_special_tokens=True).strip()
    m = re.search(r"\d{1,3}", vtxt)
    verb = min(int(m.group()), 100) / 100 if m else float("nan")
    return pred, conf, verb, vtxt

# ---------------- data ----------------
ds = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation").shuffle(seed=SEED).select(range(N_QUESTIONS))

done = set()
rows = []
if os.path.exists(RAW):
    prev = pd.read_csv(RAW)
    rows = prev.to_dict("records")
    done = set(zip(prev.qid.astype(str), prev.condition))
    print(f"Resuming: {len(done)} rows already done")

t0 = time.time()
for i, ex in enumerate(ds):
    qid = str(ex.get("questionId", i))
    did = doc_id(ex)
    for cname, f in CONDITIONS.items():
        if (qid, cname) in done:
            continue
        img = degrade(ex["image"], f)
        if i < 4:  # save a crop of the same region at each level, for visual inspection / slides
            w, h = img.size
            img.crop((int(w * .1), int(h * .1), int(w * .1) + min(900, w // 2), int(h * .1) + min(500, h // 3))) \
               .save(f"{OUT}/samples/q{i}_{cname}.png")
        pred, conf, verb, vtxt = ask(img, ex["question"])
        broken = is_broken(pred, conf)
        a = anls(pred, ex["answers"])
        rows.append(dict(qid=qid, doc_id=did, question=ex["question"], gold="|".join(ex["answers"]),
                         answer_type=answer_type(ex["answers"]), condition=cname, factor=f,
                         sharpness=sharpness(img), pred=pred, conf_token=conf, conf_verbal=verb, verbal_raw=vtxt, broken=int(broken),
                         anls=a, correct_anls=int(a >= 0.5), correct_em=exact(pred, ex["answers"])))
    if (i + 1) % 10 == 0:
        pd.DataFrame(rows).to_csv(RAW, index=False)
        print(f"{i+1}/{N_QUESTIONS} questions ({(time.time()-t0)/60:.1f} min this session)")

pd.DataFrame(rows).to_csv(RAW, index=False)
d = pd.DataFrame(rows)
print(f"Done. {len(d)} rows, {d.doc_id.nunique()} documents, {d.broken.sum()} broken outputs, "
      f"{d.conf_verbal.isna().sum()} unparsed verbal confidences. Saved {RAW}")
