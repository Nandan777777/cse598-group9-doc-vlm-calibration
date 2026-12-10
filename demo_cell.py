# CSE 598 Group 9 -- live demo cell (for a 20-30 s screen recording)
# Paste this whole file into ONE Colab cell (T4 GPU) and run it.
# It loads Qwen2.5-VL-3B, takes one real DocVQA question, damages the page at 5 levels,
# and shows each version with the model's answer, token probability, and what it SAYS its confidence is.
# First run downloads the model (~3 min); after that the demo itself takes ~20 s.

import re, math, torch, matplotlib.pyplot as plt
from PIL import Image
from datasets import load_dataset
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

QID = 2189   # "Who is the manager of A.S.C office?" (gold: Harold Nesbitt). Change to try another.
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
LEVELS = [("Original", 1.0), ("35%", 0.35), ("25%", 0.25), ("15%", 0.15), ("10%", 0.10)]

if "model" not in globals():
    dtype = torch.float16 if torch.cuda.get_device_capability()[0] < 8 else torch.bfloat16
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=dtype).to("cuda").eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=256*28*28, max_pixels=1024*28*28)
    ds = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation")
tok = processor.tokenizer
eos = {tok.eos_token_id, tok.pad_token_id, *tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])}

ex = ds.filter(lambda q: str(q) == str(QID), input_columns="questionId")[0]

def degrade(img, f):
    img = img.convert("RGB")
    if f == 1.0: return img
    w, h = img.size
    return img.resize((int(w*f), int(h*f)), Image.BILINEAR).resize((w, h), Image.BILINEAR)

@torch.no_grad()
def ask(img, q):
    def gen(msgs, n):
        t = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = processor(text=[t], images=[img], return_tensors="pt").to("cuda")
        o = model.generate(**inp, max_new_tokens=n, do_sample=False, output_scores=True, return_dict_in_generate=True)
        return o, o.sequences[0, inp["input_ids"].shape[1]:]
    m = [{"role": "user", "content": [{"type": "image"}, {"type": "text",
          "text": q + "\nAnswer with a short phrase copied from the document. No explanation."}]}]
    o, g = gen(m, 24)
    lp = []
    for s, t in zip(o.scores, g):
        if t.item() in eos: break
        lp.append(torch.log_softmax(s[0].float(), -1)[t].item())
    ans = tok.decode(g, skip_special_tokens=True).strip()
    m2 = m + [{"role": "assistant", "content": [{"type": "text", "text": ans}]},
              {"role": "user", "content": [{"type": "text", "text": "How confident are you that your answer is correct? Reply with only a number from 0 to 100."}]}]
    _, g2 = gen(m2, 6)
    v = re.search(r"\d{1,3}", tok.decode(g2, skip_special_tokens=True))
    return ans, (math.exp(sum(lp)/len(lp)) if lp else float("nan")), (int(v.group()) if v else None)

print("Q:", ex["question"], "| correct answer:", ex["answers"][0])
fig, axes = plt.subplots(1, 5, figsize=(22, 6), facecolor="#0B1118")
for ax, (name, f) in zip(axes, LEVELS):
    img = degrade(ex["image"], f)
    ans, tp, said = ask(img, ex["question"])
    ok = ans.strip().lower() in [a.lower() for a in ex["answers"]]
    print(f"{name:>8}: {ans!r:28} token prob {tp:.2f} | says {said}% sure | {'correct' if ok else 'WRONG'}")
    w, h = img.size
    ax.imshow(img.crop((0, 0, w, int(h*0.45)))); ax.axis("off")
    ax.set_title(f"{name}\n“{ans}”\ntoken {tp:.2f}  ·  says {said}%",
                 color=("#00A888" if ok else "#E76624"), fontsize=15, fontweight="bold")
plt.tight_layout(); plt.show()
