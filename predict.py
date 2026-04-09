import torch
from dataset import preprocess_text, encode_sentence


@torch.no_grad()
def predict_sentiment(sentence, model, word2idx, device):
    model.eval()

    sentence = preprocess_text(sentence)
    encoded = encode_sentence(sentence, word2idx)

    x = torch.tensor([encoded], dtype=torch.long).to(device)
    lengths = torch.tensor([len(encoded)], dtype=torch.long).to(device)

    logits = model(x, lengths)
    probs = torch.softmax(logits, dim=1)
    pred = torch.argmax(logits, dim=1).item()

    label_name = "positive" if pred == 1 else "negative"
    confidence = probs[0][pred].item()

    return label_name, confidence, encoded


@torch.no_grad()
def inspect_hidden_states(sentence, model, word2idx, device, print_full_state=False):
    model.eval()

    sentence = preprocess_text(sentence)
    encoded = encode_sentence(sentence, word2idx)
    tokens = sentence.split()

    x = torch.tensor([encoded], dtype=torch.long).to(device)
    lengths = torch.tensor([len(encoded)], dtype=torch.long).to(device)

    logits, output, hidden, embedded = model.forward_with_states(x, lengths)

    probs = torch.softmax(logits, dim=1)
    pred = torch.argmax(logits, dim=1).item()
    pred_name = "positive" if pred == 1 else "negative"

    print("\n" + "=" * 70)
    print("[HIDDEN STATE INSPECTION]")
    print(f"sentence : {sentence}")
    print(f"tokens   : {tokens}")
    print(f"encoded  : {encoded}")
    print(f"pred     : {pred_name}  conf: {probs[0][pred].item():.4f}")
    print(f"shapes   : embedded{tuple(embedded.shape)}  output{tuple(output.shape)}  hidden{tuple(hidden.shape)}")
    print("=" * 70)

    prev_state = None
    for t, token in enumerate(tokens):
        emb = embedded[0, t]
        state = output[0, t]

        print(f"\n[t={t}] '{token}'")
        print(f"  embedding[:8] = {emb.detach().cpu().numpy()[:8]}")
        print(f"  hidden[:8]    = {state.detach().cpu().numpy()[:8]}")
        print(
            f"  hidden stats  = "
            f"mean={state.mean().item():.4f}  "
            f"std={state.std().item():.4f}  "
            f"min={state.min().item():.4f}  "
            f"max={state.max().item():.4f}"
        )
        if prev_state is not None:
            print(f"  delta         = {torch.norm(state - prev_state).item():.4f}")
        if print_full_state:
            print(f"  full hidden   = {state.detach().cpu().numpy()}")

        prev_state = state

    print("\n[last hidden (hidden[-1, 0])]")
    print(hidden[-1, 0].detach().cpu().numpy())
    print("=" * 70)
