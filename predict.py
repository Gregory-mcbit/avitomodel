import torch
from transformers import BertTokenizerFast, BertForTokenClassification

MODEL_DIR = "./spacer_model"

tokenizer = BertTokenizerFast.from_pretrained(MODEL_DIR)
model = BertForTokenClassification.from_pretrained(MODEL_DIR)
model.eval()

def restore_spaces(text: str) -> str:
    enc = tokenizer(list(text), is_split_into_words=True, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits
    pred = logits.argmax(-1).squeeze().tolist()

    out = []
    for ch, lab in zip(text, pred):
        out.append(ch)
        if lab == 1:
            out.append(" ")
    return "".join(out)


# ==== Пример ====
s = "книгавахорошемсостоянии"
print("Вход:", s)
print("Выход:", restore_spaces(s))