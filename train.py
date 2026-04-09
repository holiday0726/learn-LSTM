import torch


def compute_accuracy(logits, labels):
    preds = torch.argmax(logits, dim=1)
    return (preds == labels).float().mean().item()


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = total_acc = total_count = 0

    for _, x, lengths, y in loader:
        x, lengths, y = x.to(device), lengths.to(device), y.to(device)

        logits = model(x, lengths)
        loss = criterion(logits, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        n = x.size(0)
        total_loss += loss.item() * n
        total_acc += compute_accuracy(logits, y) * n
        total_count += n

    return total_loss / total_count, total_acc / total_count


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = total_acc = total_count = 0

    for _, x, lengths, y in loader:
        x, lengths, y = x.to(device), lengths.to(device), y.to(device)

        logits = model(x, lengths)
        loss = criterion(logits, y)

        n = x.size(0)
        total_loss += loss.item() * n
        total_acc += compute_accuracy(logits, y) * n
        total_count += n

    return total_loss / total_count, total_acc / total_count


@torch.no_grad()
def analyze_test_errors(model, loader, device):
    model.eval()

    print("\n[TEST ERROR ANALYSIS]")
    any_error = False

    for sentences, x, lengths, y in loader:
        x, lengths, y = x.to(device), lengths.to(device), y.to(device)

        logits = model(x, lengths)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1)

        for i in range(len(sentences)):
            true_label = y[i].item()
            pred_label = preds[i].item()
            if true_label != pred_label:
                any_error = True
                label_str = lambda v: "positive" if v == 1 else "negative"
                print(f"- sentence   : {sentences[i]}")
                print(f"  true label : {true_label} ({label_str(true_label)})")
                print(f"  pred label : {pred_label} ({label_str(pred_label)})")
                print(f"  confidence : {probs[i][pred_label].item():.4f}")
                print()

    if not any_error:
        print("No errors on test set.")
